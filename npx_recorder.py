"""
Recording control for Neuropixels Viewer: drives the Open Ephys GUI (v0.6+ / 1.x) through
its HTTP server (port 37497) while Open Ephys + the OneBox / Neuropix-PXI plugin handle the
hardware.

- Stream (acquisition) and recording are separate: stopping a recording keeps streaming.
- Two timers (stream / recording), folder naming (animal, condition, run number), markers
  saved into the recording, a session log (open, rename, notes).
- Probe setup: electrode selection on a full probe map with the plugin's own
  electrode->channel rules (NP1.0, NP2.0 single and four shank), sent as NP SELECT.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

import npx_viewer as nv

OE_PORT = 37497


# --------------------------------------------------------------------------
# Open Ephys HTTP client
# --------------------------------------------------------------------------
class OEError(Exception):
    pass


class OEClient:
    def __init__(self, host="127.0.0.1", port=OE_PORT, timeout=3.0):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def send(self, endpoint, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base + endpoint, data=data,
                                     method="GET" if payload is None else "PUT",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as ex:
            raise OEError(f"Open Ephys answered {ex.code} for {endpoint}: "
                          f"{ex.read().decode(errors='replace')[:200]}")
        except (urllib.error.URLError, OSError) as ex:
            raise OEError(f"Open Ephys not reachable at {self.base} ({ex})")
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            return {"info": body}

    # status / modes
    def mode(self):
        return self.send("/api/status").get("mode", "?")

    def set_mode(self, mode):
        return self.send("/api/status", {"mode": mode}, timeout=15).get("mode", "?")

    # recording settings
    def recording_info(self):
        return self.send("/api/recording")

    def set_recording(self, **kw):
        return self.send("/api/recording", {k: (str(v).lower() if isinstance(v, bool) else v)
                                            for k, v in kw.items()})

    def set_node_directory(self, node_id, path):
        return self.send(f"/api/recording/{node_id}", {"parent_directory": str(path)})

    def message(self, text):
        return self.send("/api/message", {"text": text})

    # processors
    def processors(self):
        return self.send("/api/processors").get("processors", [])

    def processor(self, processor_id):
        return self.send(f"/api/processors/{processor_id}")

    def set_stream_parameter(self, processor_id, stream_index, name, value):
        return self.send(f"/api/processors/{processor_id}/streams/{stream_index}/parameters/"
                         f"{name}", {"value": value})

    def set_channel_mask(self, probe_name, channels):
        """Record Node(s) and ZMQ Interface(s): use only these channels of the probe stream
        (channels=None: all). Returns a list of 'processor/stream: result' lines."""
        out = []
        for p in self.processors():
            name = str(p.get("name", ""))
            if "record node" not in name.lower() and "zmq" not in name.lower():
                continue
            try:
                info = self.processor(p["id"])
            except OEError as ex:
                out.append(f"{name}: {ex}")
                continue
            for k, s in enumerate(info.get("streams", [])):
                sn = str(s.get("name", ""))
                if not (sn == probe_name or sn.startswith(probe_name + "-")):
                    continue
                n = int(s.get("channel_count", 384))
                val = list(range(n)) if channels is None else [c for c in channels if c < n]
                try:
                    self.set_stream_parameter(p["id"], k, "channels", val)
                    out.append(f"{name} {p['id']} / {sn}: {len(val)} channels")
                except OEError as ex:
                    out.append(f"{name} {p['id']} / {sn}: {ex}")
        return out

    def set_parameter(self, processor_id, name, value):
        return self.send(f"/api/processors/{processor_id}/parameters/{name}", {"value": value})

    def setup_zmq_interfaces(self, first_port=5556):
        """Give every ZMQ Interface its own stream: the probes first (ProbeA, ProbeB, ...),
        then the OneBox ADC, with data ports first_port, +2, +4 ... Open Ephys must be idle.
        Returns a list of lines describing what was set."""
        out = []
        zmqs = sorted((p["id"] for p in self.processors()
                       if "zmq" in str(p.get("name", "")).lower()))
        if not zmqs:
            return ["No ZMQ Interface in the signal chain - add one per probe (Sinks ▸ "
                    "ZMQ Interface) and try again."]
        info = {z: self.processor(z) for z in zmqs}
        names = [str(s.get("name", "")) for s in info[zmqs[0]].get("streams", [])]
        probes = sorted(n for n in names if n.lower().startswith("probe"))
        adcs = [n for n in names if "adc" in n.lower()]
        targets = probes + adcs
        if len(zmqs) < len(probes):
            out.append(f"Only {len(zmqs)} ZMQ Interface(s) for {len(probes)} probes - add "
                       "more to see every probe.")
        for i, z in enumerate(zmqs[:len(targets)]):
            streams = [str(s.get("name", "")) for s in info[z].get("streams", [])]
            want = targets[i]
            if want not in streams:
                continue
            params = {p.get("name"): p.get("value") for p in info[z].get("parameters", [])}
            cur = str(params.get("stream", ""))
            if not cur.endswith("|" + want) and cur != want:
                self.set_parameter(z, "stream", streams.index(want))
            port = first_port + 2 * i
            if str(params.get("data_port", "")) != str(port):
                self.set_parameter(z, "data_port", port)
            out.append(f"ZMQ Interface {z}: {want}, port {port}")
        return out

    def config(self, processor_id, text):
        return self.send(f"/api/processors/{processor_id}/config", {"text": text},
                         timeout=30).get("info", "")


# --------------------------------------------------------------------------
# Probe geometry + electrode -> channel maps (ported from the Open Ephys
# neuropixels-pxi plugin, Source/Probes/Geometry.cpp)
# --------------------------------------------------------------------------
_NP2_4_BLOCKS = {0: [0, 2, 4, 6, 5, 7, 1, 3], 1: [1, 3, 5, 7, 4, 6, 0, 2],
                 2: [4, 6, 0, 2, 1, 3, 5, 7], 3: [5, 7, 1, 3, 0, 2, 4, 6]}


def probe_model(type_name):
    """Electrode table for a probe type name as reported by NP INFO."""
    name = (type_name or "").lower()
    if "multishank" in name or "multi-shank" in name or "4-shank" in name or "quad" in name:
        kind, n_sh, per = "NP2_4", 4, 1280
    elif "2.0" in name or "np2" in name:
        kind, n_sh, per = "NP2_1", 1, 1280
    else:
        kind, n_sh, per = "NP1", 1, 960
    gi = np.arange(n_sh * per)
    shank = gi // per
    loc = gi % per
    if kind == "NP1":
        x = np.array([27.0, 59.0, 11.0, 43.0])[gi % 4]
        y = (gi - gi % 2) * 10.0
        chan = gi % 384
        bank = gi // 384
    else:
        x = gi % 2 * 32.0 + 27.0
        y = (loc - loc % 2) * 7.5
        bank = loc // 384
        if kind == "NP2_1":
            bi = loc % 384
            block, row = bi // 32, (bi % 32) // 2
            left = gi % 2 == 0
            mult = np.array([1, 7, 5, 3])[np.minimum(bank, 3)]
            add_l = np.zeros(len(gi), int)
            add_r = np.array([0, 4, 8, 12])[np.minimum(bank, 3)]
            r_l = (row * mult + add_l) % 16
            r_r = (row * mult + add_r) % 16
            chan = np.where(left, r_l * 2 + block * 32, r_r * 2 + block * 32 + 1)
        else:
            block = (loc % 384) // 48
            bidx = loc % 48
            chan = np.array([_NP2_4_BLOCKS[s][b] for s, b in zip(shank, block)]) * 48 + bidx
    return dict(kind=kind, n_shanks=n_sh, per_shank=per, global_index=gi, shank=shank,
                local=loc, x=x, y=y, channel=chan, bank=bank)


def stream_probe_type(st):
    """Probe type name (as NP INFO reports it) that fits a viewer stream."""
    t = getattr(st, "_probe_type", "")
    if t:
        return t
    if st.shank is not None and len(np.unique(st.shank)) > 1:
        return "Neuropixels 2.0 - Multishank"
    if (st.probe_gen or nv.probe_generation(st)) == "NP2":
        return "Neuropixels 2.0 - Single Shank"
    return "Neuropixels 1.0"


def channels_to_electrodes(st, chans, type_name):
    """Electrodes (global indices of probe_model(type_name)) of viewer channels, found from
    their shank, depth and column - independent of how a file numbers electrodes."""
    m = probe_model(type_name)
    xp = st.xpos if st.xpos is not None else np.zeros(st.nch)
    sh = st.shank if st.shank is not None else np.zeros(st.nch, int)
    out = []
    for c in chans:
        s = int(sh[c]) % m["n_shanks"]
        cand = np.where((m["shank"] == s) & np.isclose(m["y"], st.ypos[c]))[0]
        if len(cand) == 0:
            continue
        if len(cand) > 1:
            # column: rank of this x within the shank, in the stream and in the model
            ux = np.unique(np.round(xp[sh == sh[c]], 1))
            col = int(np.searchsorted(ux, round(float(xp[c]), 1)))
            mx = np.unique(m["x"][m["shank"] == s])
            want = mx[min(col, len(mx) - 1)] if len(ux) == len(mx) else None
            if want is not None:
                hit = cand[np.isclose(m["x"][cand], want)]
                cand = hit if len(hit) else cand
        out.append(int(cand[0]))
    return out


def load_picks(settings):
    try:
        return json.loads(settings.value("electrode_picks", "{}") or "{}")
    except ValueError:
        return {}


def save_picks(settings, picks):
    settings.setValue("electrode_picks", json.dumps(picks))


def resolve_selection(model, wanted):
    """Keep at most one electrode per channel; later electrodes in 'wanted' win (like
    clicking in Open Ephys). Returns the final electrode list (global indices)."""
    by_chan = {}
    for e in wanted:
        by_chan[int(model["channel"][e])] = int(e)
    return sorted(by_chan.values())


def read_imro(path):
    """Electrodes (global indices) from a SpikeGLX IMRO table (NP1.0 / NP2.0)."""
    txt = Path(path).read_text()
    ent = re.findall(r"\(([^()]*)\)", txt)
    if not ent:
        return []
    hdr = [int(v) for v in re.findall(r"-?\d+", ent[0])]
    pt = hdr[0] if hdr else 0
    out = []
    for e in ent[1:]:
        v = [int(x) for x in re.findall(r"-?\d+", e)]
        if pt in (0, 1020, 1030, 1100, 1120, 1121, 1122, 1123, 1200, 1300) and len(v) >= 2:
            out.append(v[0] + 384 * v[1])          # chan + bank*384
        elif len(v) == 5:                           # NP2.0 4-shank: chan shank bank ref elec
            out.append(v[1] * 1280 + v[4])
        elif len(v) == 4:                           # NP2.0 single shank: chan bank ref elec
            out.append(v[3])
    return out


def write_imro(path, model, electrodes, reference="EXT"):
    sel = np.array(sorted(electrodes))
    if model["kind"] == "NP2_4":
        ref = {"EXT": 0, "TIP": 1}.get(reference, 0)
        rows = sorted((int(model["channel"][e]), int(model["shank"][e]), int(model["bank"][e]),
                       ref, int(model["local"][e])) for e in sel)
        txt = f"(24,{len(rows)})" + "".join(f"({c} {s} {b} {r} {e})" for c, s, b, r, e in rows)
    elif model["kind"] == "NP2_1":
        rows = sorted((int(model["channel"][e]), int(model["bank"][e]), 0, int(e)) for e in sel)
        txt = f"(21,{len(rows)})" + "".join(f"({c} {b} {r} {e})" for c, b, r, e in rows)
    else:
        rows = sorted((int(model["channel"][e]), int(model["bank"][e])) for e in sel)
        txt = f"(0,{len(rows)})" + "".join(f"({c} {b} 0 500 250 1)" for c, b in rows)
    Path(path).write_text(txt)


# --------------------------------------------------------------------------
# Probe setup dialog
# --------------------------------------------------------------------------
class ProbeSetupDialog(QtWidgets.QDialog):
    MAP_COL = 45.0
    MAP_GAP = 80.0

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("Probe setup (electrode selection)")
        self.resize(900, 820)
        self.probes = []
        self.model = None
        self.selected = []
        v = QtWidgets.QHBoxLayout(self)

        left = QtWidgets.QVBoxLayout()
        self.pvb = nv.ProbeViewBox()
        self.plot = pg.PlotWidget(viewBox=self.pvb)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.getAxis("bottom").setStyle(showValues=False)
        self.plot.setLabel("left", "depth from tip (µm)")
        self.all_sc = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(110, 110, 110))
        self.sel_sc = pg.ScatterPlotItem(size=6, pen=None)
        self.plot.addItem(self.all_sc)
        self.plot.addItem(self.sel_sc)
        # electrodes picked in the viewer: outlined, as a guide for selecting by hand
        self.pick_sc = pg.ScatterPlotItem(size=10, pen=pg.mkPen("#FFE14D", width=1.6),
                                          brush=None)
        self.pick_sc.setZValue(5)
        self.plot.addItem(self.pick_sc)
        self.pvb.sigRect.connect(self._rect)
        self.pvb.sigPoint.connect(self._point)
        self._space = nv.SpacePan(self.pvb, self.plot)
        QtWidgets.QApplication.instance().installEventFilter(self._space)
        self.finished.connect(lambda *_: QtWidgets.QApplication.instance()
                              .removeEventFilter(self._space))
        self.pvb.setMouseEnabled(x=True, y=True)
        left.addWidget(self.plot, 1)
        self.help = QtWidgets.QLabel(
            "Drag: select a region (replaces). Ctrl/Cmd- or Shift-drag: add another region "
            "(over an already selected region: remove it). Hold Space and drag: move the view. "
            "Alt/Option-drag: one column only. Double-click: whole column. "
            "Wheel: zoom depth, right-drag: scroll. Electrodes that share a channel replace "
            "each other (as in Open Ephys).")
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: gray; font-size: 11px")
        left.addWidget(self.help)
        v.addLayout(left, 3)

        right = QtWidgets.QVBoxLayout()
        form = QtWidgets.QFormLayout()
        self.probe_combo = QtWidgets.QComboBox()
        self.probe_combo.currentIndexChanged.connect(self._probe_changed)
        self.type_combo = QtWidgets.QComboBox()
        self.type_combo.addItems(["Neuropixels 2.0 - Multishank", "Neuropixels 2.0 - Single Shank",
                                  "Neuropixels 1.0"])
        self.type_combo.currentIndexChanged.connect(lambda *_: self._set_model(
            self.type_combo.currentText(), keep=False))
        self.ref_combo = QtWidgets.QComboBox()
        self.ref_combo.addItems(["Keep as in Open Ephys", "TIP", "EXT"])
        self.ref_combo.setToolTip("Reference sent with the electrodes. 'Keep' leaves the "
                                  "reference set in Open Ephys unchanged.")
        b_refresh = QtWidgets.QPushButton("Ask Open Ephys for probes")
        b_refresh.clicked.connect(self.refresh_probes)
        form.addRow("Probe", self.probe_combo)
        form.addRow("", b_refresh)
        form.addRow("Probe type", self.type_combo)
        form.addRow("Reference", self.ref_combo)
        right.addLayout(form)

        right.addWidget(QtWidgets.QLabel("<b>Presets</b>"))
        self.preset_combo = QtWidgets.QComboBox()
        b_preset = QtWidgets.QPushButton("Apply preset")
        b_preset.clicked.connect(self._apply_preset)
        right.addWidget(self.preset_combo)
        right.addWidget(b_preset)
        depth_row = QtWidgets.QHBoxLayout()
        self.depth_spin = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=10000,
                                                   value=0, suffix=" µm")
        self.depth_spin.setToolTip("Lowest depth (from the tip) for the 'from depth' presets")
        depth_row.addWidget(QtWidgets.QLabel("from depth"))
        depth_row.addWidget(self.depth_spin)
        right.addLayout(depth_row)

        right.addWidget(QtWidgets.QLabel("<b>Layouts</b>"))
        for text, fn in [("Same as a recording…", self._from_recording),
                         ("Load IMRO / layout…", self._load_file),
                         ("Save IMRO / layout…", self._save_file),
                         ("Clear", lambda: self._set_selection([]))]:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            right.addWidget(b)
        right.addWidget(QtWidgets.QLabel("<b>Picked in the viewer</b>"))
        self.picks_list = QtWidgets.QListWidget()
        self.picks_list.setMaximumHeight(96)
        self.picks_list.setToolTip("Electrodes saved with 'Save for recording' in the viewer, "
                                   "one entry per shank. Ticked picks are outlined in yellow "
                                   "on the probe - select around them by hand.")
        self.picks_list.itemChanged.connect(lambda *_: self.show_picks())
        right.addWidget(self.picks_list)
        pr = QtWidgets.QHBoxLayout()
        lab = QtWidgets.QLabel("<span style='color:#C9A800'>◯</span> ticked picks are "
                               "outlined on the probe")
        lab.setStyleSheet("color: gray; font-size: 11px")
        b_del = QtWidgets.QPushButton("Delete")
        b_del.setToolTip("Delete the highlighted pick")
        b_del.clicked.connect(self.delete_pick)
        pr.addWidget(lab, 1)
        pr.addWidget(b_del)
        right.addLayout(pr)
        self.count = QtWidgets.QLabel("")
        self.count.setWordWrap(True)
        right.addWidget(self.count)
        self.only_sel = QtWidgets.QCheckBox("Record and show only the selected channels")
        self.only_sel.setToolTip("With fewer than 384 electrodes: the Record Node saves only "
                                 "these channels, the ZMQ Interface sends only these, and the "
                                 "viewer shows only these.\nThe probe always delivers 384 "
                                 "channels; the others are simply not used.")
        self.only_sel.setChecked(self.panel.settings.value("probe_only_selected", True,
                                                            type=bool))
        self.only_sel.toggled.connect(
            lambda on: self.panel.settings.setValue("probe_only_selected", on))
        right.addWidget(self.only_sel)
        right.addStretch(1)
        self.apply_btn = QtWidgets.QPushButton("Send to Open Ephys")
        self.apply_btn.setStyleSheet("font-weight: bold; padding: 6px")
        self.apply_btn.clicked.connect(self.send)
        right.addWidget(self.apply_btn)
        b_close = QtWidgets.QPushButton("Close")
        b_close.clicked.connect(self.accept)
        right.addWidget(b_close)
        v.addLayout(right, 1)

        self._set_model(self.panel.settings.value("probe_type", "Neuropixels 2.0 - Multishank"))
        last = self.panel.settings.value("probe_layout", "")
        if last:
            try:
                self._set_selection(json.loads(last))
            except Exception:
                pass
        QtCore.QTimer.singleShot(0, self.refresh_probes)
        self.refresh_picks()

    # ---- picks made in the viewer
    def _probe_name(self):
        i = self.probe_combo.currentIndex()
        return self.probes[i].get("name", "") if 0 <= i < len(self.probes) else ""

    def refresh_picks(self):
        self.picks_list.blockSignals(True)
        self.picks_list.clear()
        picks = load_picks(self.panel.settings)
        name = self._probe_name()
        names = [name] if name in picks else sorted(picks)     # this probe, else all
        for pn in names:
            entry = picks.get(pn, {})
            for sh, p in sorted(entry.get("shanks", {}).items(), key=lambda kv: int(kv[0])):
                it = QtWidgets.QListWidgetItem(
                    f"{pn} · shank {sh}: {len(p['electrodes'])} electrodes, "
                    f"{p.get('depth', '')} µm  ({p.get('when', '')})")
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Checked)
                it.setData(QtCore.Qt.UserRole, (pn, sh, entry.get("type", "")))
                self.picks_list.addItem(it)
        if not self.picks_list.count():
            it = QtWidgets.QListWidgetItem("(none yet - select channels in the viewer and press "
                                           "'Save for recording')")
            it.setFlags(QtCore.Qt.NoItemFlags)
            self.picks_list.addItem(it)
        self.picks_list.blockSignals(False)
        self.show_picks()

    def show_picks(self):
        """Outline the ticked picks on the probe (they are not selected)."""
        if self.model is None or not hasattr(self, "pick_sc"):
            return
        picks = load_picks(self.panel.settings)
        el = []
        for k in range(self.picks_list.count()):
            it = self.picks_list.item(k)
            d = it.data(QtCore.Qt.UserRole)
            if not d or it.checkState() != QtCore.Qt.Checked:
                continue
            pn, sh, t = d
            if t and t != self.type_combo.currentText():
                continue                       # made on another probe type
            el += picks.get(pn, {}).get("shanks", {}).get(sh, {}).get("electrodes", [])
        n = len(self.model["channel"])
        el = np.array([e for e in el if 0 <= e < n], int)
        if len(el):
            self.pick_sc.setData(self.mx[el], self.model["y"][el])
        else:
            self.pick_sc.setData([])

    def apply_picks(self):
        picks = load_picks(self.panel.settings)
        el, types = [], set()
        for k in range(self.picks_list.count()):
            it = self.picks_list.item(k)
            d = it.data(QtCore.Qt.UserRole)
            if not d or it.checkState() != QtCore.Qt.Checked:
                continue
            pn, sh, t = d
            el += picks[pn]["shanks"][sh]["electrodes"]
            types.add(t)
        if not el:
            return
        cur = self.type_combo.currentText()
        if types and cur not in types:
            t = sorted(types)[0]
            if QtWidgets.QMessageBox.question(
                    self, nv.APP_NAME, f"The picks were made on a '{t}' probe, this is set to "
                    f"'{cur}'. Switch the probe type to '{t}'?") == QtWidgets.QMessageBox.Yes:
                self._set_model(t, keep=False)
        n = len(self.model["channel"])
        self._set_selection([e for e in el if 0 <= e < n])

    def delete_pick(self):
        it = self.picks_list.currentItem()
        d = it.data(QtCore.Qt.UserRole) if it else None
        if not d:
            return
        pn, sh, _ = d
        picks = load_picks(self.panel.settings)
        picks.get(pn, {}).get("shanks", {}).pop(sh, None)
        if pn in picks and not picks[pn].get("shanks"):
            picks.pop(pn)
        save_picks(self.panel.settings, picks)
        self.refresh_picks()

    # ---- probes from Open Ephys
    def refresh_probes(self):
        self.probes = []
        self.probe_combo.blockSignals(True)
        self.probe_combo.clear()
        try:
            pid = self.panel.np_processor()
            info = self.panel.client.config(pid, "NP INFO") if pid is not None else ""
            self.probes = json.loads(info).get("probes", []) if info else []
        except Exception as ex:
            self.panel.log(f"Probe info not available: {ex}")
        for p in self.probes:
            self.probe_combo.addItem(f"{p.get('name', 'probe')}  ·  {p.get('type', '')}  ·  "
                                     f"slot {p.get('slot')} port {p.get('port')} "
                                     f"dock {p.get('dock')}  ·  SN {p.get('serial_number', '')}")
        if not self.probes:
            self.probe_combo.addItem("(no probe info - is Open Ephys running with the OneBox?)")
        self.probe_combo.blockSignals(False)
        self._probe_changed(0)
        self.refresh_picks()

    def _probe_changed(self, i):
        if 0 <= i < len(self.probes):
            t = self.probes[i].get("type", "")
            if t and t != self.type_combo.currentText():
                idx = self.type_combo.findText(t)
                if idx < 0:
                    self.type_combo.addItem(t)
                    idx = self.type_combo.count() - 1
                self.type_combo.setCurrentIndex(idx)
            # the layout last sent to this probe
            name = self.probes[i].get("name", "")
            lay = self.panel.settings.value(f"probe_layout/{name}", "") if name else ""
            if lay:
                try:
                    self._set_selection(json.loads(lay))
                except Exception:
                    pass
            ref = self.panel.settings.value(f"probe_reference_sent/{name}", "") if name else ""
            if ref and self.ref_combo.findText(ref) >= 0:
                self.ref_combo.setCurrentText(ref)
        if hasattr(self, "picks_list"):
            self.refresh_picks()

    # ---- model / drawing
    def _set_model(self, type_name, keep=True):
        old = self.selected if keep else []
        self.model = probe_model(type_name)
        self.panel.settings.setValue("probe_type", type_name)
        if self.type_combo.currentText() != type_name:
            self.type_combo.blockSignals(True)
            idx = self.type_combo.findText(type_name)
            if idx >= 0:
                self.type_combo.setCurrentIndex(idx)
            self.type_combo.blockSignals(False)
        m = self.model
        self.mx = m["shank"] * (2 * self.MAP_COL + self.MAP_GAP) + \
            (m["x"] > np.median(m["x"])).astype(float) * self.MAP_COL
        if m["kind"] == "NP1":
            self.mx = (m["global_index"] % 4 >= 2) * 0.0 + np.searchsorted(
                np.array([11.0, 27.0, 43.0, 59.0]), m["x"]) * (self.MAP_COL / 2)
        self.all_sc.setData(self.mx, m["y"])
        if hasattr(self, "picks_list"):
            self.show_picks()
        self._free_brush = pg.mkBrush(110, 110, 110)
        self._taken_brush = pg.mkBrush(105, 40, 40)
        self.preset_combo.clear()
        self.presets = self._make_presets()
        self.preset_combo.addItems(list(self.presets))
        self._set_selection([e for e in old if e < len(m["global_index"])])
        self.plot.setXRange(-40, self.mx.max() + 40, padding=0)
        self.plot.setYRange(-50, m["y"].max() + 50, padding=0)

    def _make_presets(self):
        m = self.model
        out = {}
        d0 = lambda: self.depth_spin.value()   # noqa: E731
        if m["kind"] == "NP2_4":
            out["All shanks: lowest 96 electrodes each"] = lambda: np.concatenate(
                [s * 1280 + np.arange(96) for s in range(4)])
            out["All shanks: 96 each, from depth"] = lambda: np.concatenate(
                [np.where((m["shank"] == s) & (m["y"] >= d0()))[0][:96] for s in range(4)])
            out["Shanks 0+1: 192 each, from depth"] = lambda: np.concatenate(
                [np.where((m["shank"] == s) & (m["y"] >= d0()))[0][:192] for s in (0, 1)])
            out["Shanks 2+3: 192 each, from depth"] = lambda: np.concatenate(
                [np.where((m["shank"] == s) & (m["y"] >= d0()))[0][:192] for s in (2, 3)])
            for s in range(4):
                out[f"Shank {s}: 384 from depth"] = (lambda s=s: np.where(
                    (m["shank"] == s) & (m["y"] >= d0()))[0][:384])
        else:
            out["Lowest 384 (bank A)"] = lambda: np.arange(384)
            out["384 from depth"] = lambda: np.where(m["y"] >= d0())[0][:384]
            out["Every second row, 2× span (from depth)"] = lambda: np.where(
                (m["y"] >= d0()) & ((m["global_index"] // 2) % 2 == 0))[0][:384]
        return out

    def _apply_preset(self):
        fn = self.presets.get(self.preset_combo.currentText())
        if fn is not None:
            self._set_selection(list(fn()))

    def _set_selection(self, electrodes):
        wanted = list(dict.fromkeys(int(e) for e in electrodes))
        self.selected = resolve_selection(self.model, wanted)
        replaced = len(wanted) - len(self.selected)
        m = self.model
        if self.selected:
            sel = np.array(self.selected)
            cols = [pg.mkBrush(nv.SHANK_COLORS[s % len(nv.SHANK_COLORS)]) for s in m["shank"][sel]]
            self.sel_sc.setData(self.mx[sel], m["y"][sel], brush=cols)
        else:
            self.sel_sc.setData([])
        # electrodes whose channel is already used by the selection: dark red
        used = np.zeros(m["channel"].max() + 1, bool)
        if self.selected:
            used[m["channel"][np.array(self.selected)]] = True
        taken = used[m["channel"]]
        self.all_sc.setBrush([self._taken_brush if t else self._free_brush for t in taken])
        n = len(self.selected)
        per = {}
        for s in m["shank"][self.selected] if n else []:
            per[int(s)] = per.get(int(s), 0) + 1
        span = ""
        if n:
            ys = m["y"][self.selected]
            span = f" · depth {ys.min():.0f}–{ys.max():.0f} µm"
        self.count.setText(f"<b>{n} / 384 channels</b>{span}<br>" +
                           " · ".join(f"shank {s}: {c}" for s, c in sorted(per.items())) +
                           (f"<br><span style='color:#E0A040'>{replaced} electrodes replaced "
                            "(they share a channel with ones selected later)</span>"
                            if replaced > 0 else "") +
                           ("<br><span style='color:gray'>Grey sites are still free; dark "
                            "red ones would take a channel that is in use.</span>"
                            if n else ""))
        if hasattr(self, "only_sel"):
            self.only_sel.setEnabled(0 < n < 384)
            self.only_sel.setText(f"Record and show only these {n} channels" if 0 < n < 384
                                  else "Record and show only the selected channels")

    def _rect(self, rect, mods, start=None):
        m = self.model
        inside = np.where((self.mx >= rect.left()) & (self.mx <= rect.right()) &
                          (m["y"] >= rect.top()) & (m["y"] <= rect.bottom()))[0]
        if nv._mod_column(mods) and start is not None:
            j = int(np.argmin(np.abs(self.mx - start.x())))
            inside = inside[np.isclose(self.mx[inside], self.mx[j])]
        inside = inside[np.argsort(m["y"][inside], kind="stable")]
        if nv._mod_add(mods):
            hit = set(inside.tolist())
            if hit and hit <= set(self.selected):          # Ctrl again on it: remove
                self._set_selection([e for e in self.selected if e not in hit])
            else:
                self._set_selection(self.selected + inside.tolist())
        else:
            self._set_selection(inside.tolist())

    def _point(self, pt, mods, double=False):
        m = self.model
        d = np.hypot(self.mx - pt.x(), m["y"] - pt.y())
        j = int(np.argmin(d))
        if d[j] > 30:
            return
        if double:
            col = np.where(np.isclose(self.mx, self.mx[j]))[0]
            col = col[np.argsort(m["y"][col])]
            self._set_selection(self.selected + col.tolist() if nv._mod_add(mods)
                                else col.tolist())
            return
        if j in self.selected:
            self._set_selection([e for e in self.selected if e != j])
        else:
            self._set_selection(self.selected + [j])

    # ---- layouts
    def _from_recording(self):
        paths = nv.pick_folders(self, "Recording folder whose electrode layout to copy")
        if not paths:
            return
        try:
            found = nv.find_recordings(paths[0])
            rec = found[0][1]()
            st = next(s for s in rec.streams if s.is_probe)
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, nv.APP_NAME, f"Could not read the layout:\n{ex}")
            return
        e = st.eidx
        if self.model["kind"] == "NP2_4" and st.shank is not None:
            e = st.shank * 1280 + (st.eidx % 1280)
        self._set_selection([int(x) for x in e if 0 <= x < len(self.model["global_index"])])

    def _load_file(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Electrode layout", "",
                                                      "IMRO / layout (*.imro *.json)")
        if not fn:
            return
        if fn.lower().endswith(".json"):
            d = json.loads(Path(fn).read_text())
            if d.get("type"):
                self._set_model(d["type"], keep=False)
            self._set_selection(d.get("electrodes", []))
            self.ref_combo.setCurrentText(d.get("reference", "EXT"))
        else:
            self._set_selection(read_imro(fn))

    def _save_file(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save electrode layout", "layout.imro",
            "SpikeGLX IMRO (*.imro);;Viewer layout (*.json)")
        if not fn:
            return
        if fn.lower().endswith(".json"):
            Path(fn).write_text(json.dumps(dict(type=self.type_combo.currentText(),
                                                reference=self.ref_combo.currentText(),
                                                electrodes=self.selected), indent=1))
        else:
            ref = self.ref_combo.currentText()
            write_imro(fn, self.model, self.selected, ref if ref in ("TIP", "EXT") else "TIP")

    # ---- send
    APPLY_WAIT_S = 8.0      # the plugin programs + calibrates the probe in a background thread

    def send(self):
        i = self.probe_combo.currentIndex()
        if not (0 <= i < len(self.probes)):
            QtWidgets.QMessageBox.warning(self, nv.APP_NAME,
                                          "No probe from Open Ephys - press 'Ask Open Ephys for "
                                          "probes' with Open Ephys running.")
            return
        if not self.selected or getattr(self, "_sending", False):
            return
        was_streaming = self.panel.mode in ("ACQUIRE", "RECORD")
        if self.panel.mode == "RECORD" and QtWidgets.QMessageBox.question(
                self, nv.APP_NAME, "A recording is running. Open Ephys can only change "
                "electrodes while the stream is stopped. Stop the recording and the stream, "
                "send the electrodes and start the stream again?") != QtWidgets.QMessageBox.Yes:
            return
        p = self.probes[i]
        job = dict(
            loc=f"{p.get('slot')} {p.get('port')} {p.get('dock')}",
            probe_name=p.get("name", "ProbeA"),
            pid=self.panel.np_processor(),
            electrodes=list(self.selected),
            reference=self.ref_combo.currentText(),
            last_reference=self.panel.settings.value(
                f"probe_reference_sent/{p.get('name', 'ProbeA')}", ""),
            probe_type=p.get("type", self.type_combo.currentText()),
            chans=(sorted(int(self.model["channel"][e]) for e in self.selected)
                   if self.only_sel.isChecked() and len(self.selected) < 384 else None),
            was_streaming=was_streaming,
            wait=float(self.panel.settings.value("probe_apply_wait", self.APPLY_WAIT_S)))
        self._sending = True
        self.apply_btn.setEnabled(False)
        self.apply_btn.setText("Sending…")
        if not hasattr(self, "_send_sig"):
            self._send_sig = _SendSignals()
            self._send_sig.step.connect(lambda t: self.apply_btn.setText(t))
            self._send_sig.done.connect(self._send_done)
        sig = self._send_sig
        threading.Thread(target=self._send_worker, args=(job, sig), daemon=True).start()

    def _send_worker(self, job, sig):
        """Stop -> wait until idle -> channel masks -> NP SELECT -> (NP REFERENCE) -> wait while
        the plugin programs and calibrates the probe -> restart the stream. Each step waits
        for Open Ephys; starting acquisition while the plugin is still applying settings can
        crash Open Ephys."""
        client = self.panel.client
        res = dict(job=job, masks=[], r1="", r2="", restarted=None, error=None)

        def pause(sec, text):
            t_end = time.monotonic() + sec
            while time.monotonic() < t_end:
                sig.step.emit(f"{text} {int(t_end - time.monotonic()) + 1} s…")
                time.sleep(0.25)
        try:
            if job["was_streaming"]:
                sig.step.emit("Stopping the stream…")
                client.set_mode("IDLE")
                t_end = time.monotonic() + 10.0
                while client.mode() != "IDLE" and time.monotonic() < t_end:
                    time.sleep(0.2)
                pause(1.5, "Waiting for Open Ephys")
            sig.step.emit("Setting recorded channels…")
            try:
                res["masks"] = client.set_channel_mask(job["probe_name"], job["chans"])
            except OEError as ex:
                res["masks"] = [f"channel selection not set: {ex}"]
            time.sleep(0.5)
            sig.step.emit("Sending electrodes…")
            res["r1"] = client.config(job["pid"], f"NP SELECT {job['loc']} " +
                                      " ".join(str(e + 1) for e in job["electrodes"]))
            if job["reference"] in ("TIP", "EXT") and job["reference"] != job["last_reference"]:
                pause(job["wait"], "Open Ephys applies the electrodes")
                sig.step.emit("Sending reference…")
                res["r2"] = client.config(job["pid"],
                                          f"NP REFERENCE {job['loc']} {job['reference']}")
            else:
                res["r2"] = "unchanged"
            if job["was_streaming"]:
                pause(job["wait"], "Open Ephys applies the settings - restarting the stream in")
                sig.step.emit("Starting the stream…")
                for attempt in range(2):
                    try:
                        client.set_mode("ACQUIRE")
                    except OEError:
                        pass
                    t_end = time.monotonic() + 5.0
                    while time.monotonic() < t_end:
                        try:
                            if client.mode() == "ACQUIRE":
                                res["restarted"] = True
                                break
                        except OEError:
                            pass
                        time.sleep(0.3)
                    if res["restarted"]:
                        break
                    pause(5.0, "Open Ephys is not ready yet - trying again in")
                res["restarted"] = bool(res["restarted"])
        except Exception as ex:
            res["error"] = str(ex)
        sig.done.emit(res)

    def _send_done(self, res):
        self._sending = False
        self.apply_btn.setEnabled(True)
        self.apply_btn.setText("Send to Open Ephys")
        job = res["job"]
        if res["error"]:
            QtWidgets.QMessageBox.critical(self, nv.APP_NAME, f"Sending failed:\n{res['error']}")
            return
        ok = "SUCCESS" in str(res["r1"]).upper()
        if ok:
            st = self.panel.settings
            nm = job["probe_name"]
            for suffix in ("", f"/{nm}"):               # global (last) and per probe
                st.setValue("probe_layout" + suffix, json.dumps(job["electrodes"]))
                st.setValue("probe_layout_time" + suffix, time.time())
                st.setValue("probe_active_channels" + suffix,
                            json.dumps(job["chans"]) if job["chans"] else "")
            st.setValue(f"probe_type/{nm}", job["probe_type"])
            if res["r2"] != "unchanged" and "SUCCESS" in str(res["r2"]).upper():
                st.setValue(f"probe_reference_sent/{nm}", job["reference"])
            if hasattr(self.panel.win, "live_layout_changed"):
                self.panel.win.live_layout_changed()
        for line in res["masks"]:
            self.panel.log(f"Channels: {line}")
        self.panel.log(f"Electrodes sent ({len(job['electrodes'])}): {res['r1']}; reference "
                       f"{job['reference']}: {res['r2']}")
        if not ok:
            msg = "Open Ephys did not accept the electrodes."
        elif res["restarted"] is None:
            msg = "The new electrodes are used when the stream starts."
        elif res["restarted"]:
            msg = ("The stream was restarted with the new electrodes - the live view and its "
                   "probe map switch to them now.")
        else:
            msg = ("The electrodes were applied, but the stream did not start again. Start it "
                   "with ▶ Start stream when Open Ephys is ready.")
        QtWidgets.QMessageBox.information(self, nv.APP_NAME, f"Open Ephys: {res['r1']}\n\n{msg}")


class _SendSignals(QtCore.QObject):
    step = QtCore.Signal(str)
    done = QtCore.Signal(object)


# --------------------------------------------------------------------------
# Recording control panel
# --------------------------------------------------------------------------
def fmt_time(s):
    s = int(max(0, s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


class RecorderPanel(QtWidgets.QWidget):
    polled = QtCore.Signal(object)

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.settings = win.settings
        self.client = OEClient(self.settings.value("oe_host", "127.0.0.1"))
        self.pool = ThreadPoolExecutor(1)
        self.cmd_pool = ThreadPoolExecutor(1)
        self._poll_busy = False
        self.mode = None
        self.rec_info = {}
        self.stream_clock = None
        self.rec_clock = None
        self.current = None
        self.session = []
        self._np_pid = None
        self.polled.connect(self._poll_done)

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(4)
        conn = QtWidgets.QHBoxLayout()
        self.light = QtWidgets.QLabel("●")
        self.light.setStyleSheet("color: gray; font-size: 16px")
        self.conn_label = QtWidgets.QLabel("Open Ephys: not connected")
        self.host_edit = QtWidgets.QLineEdit(self.settings.value("oe_host", "127.0.0.1"))
        self.host_edit.setMaximumWidth(95)
        self.host_edit.setToolTip("Computer running Open Ephys (127.0.0.1 = this computer)")
        self.host_edit.editingFinished.connect(self._host_changed)
        b_start_oe = QtWidgets.QToolButton(text="Start OE")
        b_start_oe.setToolTip("Launch the Open Ephys GUI (choose its program the first time)")
        b_start_oe.clicked.connect(self.launch_oe)
        conn.addWidget(self.light)
        self.conn_label.setWordWrap(True)
        conn.addWidget(self.conn_label, 1)
        conn.addWidget(self.host_edit)
        conn.addWidget(b_start_oe)
        v.addLayout(conn)

        big = "QPushButton { font-size: 12px; font-weight: bold; padding: 4px; }"
        row = QtWidgets.QHBoxLayout()
        self.stream_btn = QtWidgets.QPushButton("▶  Start stream")
        self.stream_btn.setStyleSheet(big)
        self.stream_btn.clicked.connect(self.toggle_stream)
        self.rec_btn = QtWidgets.QPushButton("●  Record")
        self.rec_btn.setStyleSheet(big + "QPushButton { color: #E0405A; }")
        self.rec_btn.clicked.connect(self.toggle_record)
        row.addWidget(self.stream_btn)
        row.addWidget(self.rec_btn)
        v.addLayout(row)
        self.auto_live = QtWidgets.QCheckBox("Show live traces while the stream runs")
        self.auto_live.setToolTip("Needs the ZMQ Interface plugin in the Open Ephys signal "
                                  "chain (◉ Live ▸ How to set up…)")
        self.auto_live.setChecked(self.settings.value("live_auto", True, type=bool))
        self.auto_live.toggled.connect(lambda on: self.settings.setValue("live_auto", on))
        v.addWidget(self.auto_live)

        timers = QtWidgets.QGridLayout()
        mono = "font-family: Consolas, Menlo, monospace; font-size: 16px; font-weight: bold;"
        self._mono = mono
        self.stream_time = QtWidgets.QLabel("00:00:00")
        self.stream_time.setStyleSheet(mono + "color: #7FD08A;")
        self.rec_time = QtWidgets.QLabel("00:00:00")
        self.rec_time.setStyleSheet(mono + "color: #E0405A;")
        timers.addWidget(QtWidgets.QLabel("Stream"), 0, 0)
        timers.addWidget(QtWidgets.QLabel("Recording"), 0, 1)
        timers.addWidget(self.stream_time, 1, 0)
        timers.addWidget(self.rec_time, 1, 1)
        self.rec_detail = QtWidgets.QLabel("")
        self.rec_detail.setStyleSheet("color: gray; font-size: 11px")
        self.rec_detail.setWordWrap(True)
        timers.addWidget(self.rec_detail, 2, 0, 1, 2)
        v.addLayout(timers)

        box = QtWidgets.QGroupBox("Next recording")
        f = QtWidgets.QFormLayout(box)
        self.parent_edit = QtWidgets.QLineEdit(self.settings.value(
            "rec_parent", str(Path.home() / "Documents" / "OpenEphysData")))
        b_par = QtWidgets.QToolButton(text="…")
        b_par.clicked.connect(self._browse_parent)
        pr = QtWidgets.QHBoxLayout()
        pr.addWidget(self.parent_edit, 1)
        pr.addWidget(b_par)
        self.animal_edit = QtWidgets.QLineEdit(self.settings.value("rec_animal", ""))
        self.animal_edit.setPlaceholderText("e.g. PV-Cx36KO_M12")
        self.cond_edit = QtWidgets.QLineEdit(self.settings.value("rec_cond", ""))
        self.cond_edit.setPlaceholderText("e.g. SC_baden")
        self.run_spin = QtWidgets.QSpinBox(minimum=1, maximum=999,
                                           value=int(self.settings.value("rec_run", 1)))
        self.auto_inc = QtWidgets.QCheckBox("+1 each time")
        self.auto_inc.setChecked(True)
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(self.run_spin)
        rr.addWidget(self.auto_inc)
        self.new_dir = QtWidgets.QCheckBox("Own folder per recording")
        self.new_dir.setChecked(self.settings.value("rec_newdir", True, type=bool))
        self.preview = QtWidgets.QLabel("")
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("color: #9AB; font-size: 11px")
        f.addRow("Save in", pr)
        f.addRow("Animal", self.animal_edit)
        f.addRow("Condition", self.cond_edit)
        f.addRow("Run", rr)
        f.addRow("", self.new_dir)
        f.addRow("Folder", self.preview)
        for w in (self.parent_edit, self.animal_edit, self.cond_edit):
            w.textChanged.connect(self._update_preview)
        self.run_spin.valueChanged.connect(self._update_preview)
        v.addWidget(box)

        mk = QtWidgets.QHBoxLayout()
        self.marker_edit = QtWidgets.QLineEdit()
        self.marker_edit.setPlaceholderText("Marker / note saved into the recording (Enter)")
        self.marker_edit.returnPressed.connect(self.send_marker)
        mk.addWidget(self.marker_edit, 1)
        b_mk = QtWidgets.QPushButton("Mark")
        b_mk.clicked.connect(self.send_marker)
        mk.addWidget(b_mk)
        v.addLayout(mk)

        b_probe = QtWidgets.QPushButton("Probe setup (electrodes, reference)…")
        b_probe.clicked.connect(self.probe_setup)
        v.addWidget(b_probe)

        lab = QtWidgets.QLabel("<b>This session</b>")
        lab.setToolTip("Double-click a recording to open it in the viewer; right-click to "
                       "rename it, add notes or show its folder")
        v.addWidget(lab)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Start", "Duration", "Folder", "Notes"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(60)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.cellDoubleClicked.connect(lambda r, c: self.open_recording(r))
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        v.addWidget(self.table, 1)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(64)
        self.log_view.setStyleSheet("font-size: 11px")
        v.addWidget(self.log_view)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(250)
        self._update_preview()
        self._update_buttons()

    # ---- helpers
    def log(self, text):
        self.log_view.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def _host_changed(self):
        host = self.host_edit.text().strip() or "127.0.0.1"
        self.settings.setValue("oe_host", host)
        self.client = OEClient(host)
        self._np_pid = None

    def _browse_parent(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save recordings in",
                                                       self.parent_edit.text())
        if d:
            self.parent_edit.setText(d)

    def folder_parts(self):
        clean = lambda s: re.sub(r"[^\w\-]+", "-", s.strip()).strip("-")   # noqa: E731
        animal, cond = clean(self.animal_edit.text()), clean(self.cond_edit.text())
        prepend = f"{animal}_" if animal else ""
        append = (f"_{cond}" if cond else "") + f"_run{self.run_spin.value():02d}"
        return prepend, append

    def _update_preview(self, *_):
        prepend, append = self.folder_parts()
        self.preview.setText(str(Path(self.parent_edit.text()) /
                                 f"{prepend}<date_time>{append}"))
        for k, w in (("rec_parent", self.parent_edit), ("rec_animal", self.animal_edit),
                     ("rec_cond", self.cond_edit)):
            self.settings.setValue(k, w.text())
        self.settings.setValue("rec_run", self.run_spin.value())
        self.settings.setValue("rec_newdir", self.new_dir.isChecked())

    def np_processor(self):
        if self._np_pid is None:
            for p in self.client.processors():
                if re.search(r"onebox|neuropix", str(p.get("name", "")), re.I):
                    self._np_pid = int(p["id"])
                    break
        return self._np_pid

    # ---- polling
    def _tick(self):
        now = time.monotonic()
        if self.stream_clock is not None:
            self.stream_time.setText(fmt_time(now - self.stream_clock))
        if self.rec_clock is not None:
            self.rec_time.setText(fmt_time(now - self.rec_clock))
        if not self._poll_busy and self.isVisible():
            self._poll_busy = True
            fut = self.pool.submit(self._poll)
            fut.add_done_callback(lambda f: self.polled.emit(
                f.result() if not f.exception() else {"error": str(f.exception())}))

    def _poll(self):
        out = {"mode": self.client.mode()}
        if out["mode"] == "RECORD" or time.monotonic() % 3 < 0.3 or not self.rec_info:
            out["rec"] = self.client.recording_info()
        return out

    def _poll_done(self, res):
        self._poll_busy = False
        if "error" in res:
            if self.mode is not None:
                self.log("Lost connection to Open Ephys")
            self.mode = None
            self.light.setStyleSheet("color: gray; font-size: 16px")
            self.conn_label.setText("Open Ephys: not connected (start it; its HTTP server must "
                                    "be on: File ▸ Enable HTTP server)")
            self._update_buttons()
            return
        if "rec" in res:
            self.rec_info = res["rec"]
        self._set_mode(res["mode"])

    def _set_mode(self, mode):
        old = self.mode
        now = time.monotonic()
        if mode != old:
            if old is None:
                self.log(f"Connected to Open Ephys ({mode})")
            if mode in ("ACQUIRE", "RECORD") and self.stream_clock is None:
                self.stream_clock = now
                if self.auto_live.isChecked() and getattr(self.win, "live", 1) is None:
                    self.win.start_live(quiet=True)
            if mode == "IDLE":
                self.stream_clock = None
            if mode == "RECORD" and self.rec_clock is None:
                self.rec_clock = now
                self.rec_time.setStyleSheet(self._mono + "color: #E0405A;")
                self._recording_started()
            if mode != "RECORD" and self.rec_clock is not None:
                self._recording_stopped(now - self.rec_clock)
                self.rec_clock = None
                self.rec_time.setStyleSheet(self._mono + "color: #777;")
        self.mode = mode
        col = {"IDLE": "#9AA", "ACQUIRE": "#7FD08A", "RECORD": "#E0405A"}.get(mode, "gray")
        self.light.setStyleSheet(f"color: {col}; font-size: 16px")
        self.conn_label.setText({"IDLE": "Open Ephys: connected, stream stopped",
                                 "ACQUIRE": "Open Ephys: streaming",
                                 "RECORD": "Open Ephys: RECORDING"}.get(mode, f"Open Ephys: {mode}"))
        if mode == "RECORD" and self.current:
            self.rec_detail.setText(f"→ {self.current.get('folder', '')}")
        self._update_buttons()

    def _update_buttons(self):
        conn = self.mode is not None
        self.stream_btn.setEnabled(conn)
        self.rec_btn.setEnabled(conn)
        streaming = self.mode in ("ACQUIRE", "RECORD")
        self.stream_btn.setText("■  Stop stream" if streaming else "▶  Start stream")
        self.rec_btn.setText("■  Stop recording" if self.mode == "RECORD" else "●  Record")
        self.rec_btn.setToolTip("Stops only the recording - the stream keeps running"
                                if self.mode == "RECORD" else
                                "Start recording (starts the stream too if needed)")

    # ---- commands (run in a worker so the window never freezes)
    def _cmd(self, fn, done=None):
        def run():
            try:
                return fn()
            except Exception as ex:
                return ex
        fut = self.cmd_pool.submit(run)
        fut.add_done_callback(lambda f: QtCore.QTimer.singleShot(
            0, lambda: self._cmd_done(f.result(), done)))

    def _cmd_done(self, res, done):
        if isinstance(res, Exception):
            self.log(f"Error: {res}")
            QtWidgets.QMessageBox.warning(self, nv.APP_NAME, str(res))
        elif done is not None:
            done(res)

    def toggle_stream(self):
        if self.mode in ("ACQUIRE", "RECORD"):
            if self.mode == "RECORD" and QtWidgets.QMessageBox.question(
                    self, nv.APP_NAME, "A recording is running. Stop the recording and the "
                    "stream?") != QtWidgets.QMessageBox.Yes:
                return
            self.stop_stream()
        else:
            self._cmd(lambda: self.client.set_mode("ACQUIRE"), lambda m: self._set_mode(m))

    def stop_stream(self):
        self._cmd(lambda: self.client.set_mode("IDLE"), lambda m: self._set_mode(m))

    def toggle_record(self):
        if self.mode == "RECORD":
            self._cmd(lambda: self.client.set_mode("ACQUIRE"), lambda m: self._set_mode(m))
            return
        prepend, append = self.folder_parts()
        base = time.strftime("%Y-%m-%d_%H-%M-%S")
        parent = Path(self.parent_edit.text())
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass   # may be a path on the Open Ephys computer

        def start():
            info = self.client.recording_info()
            for node in info.get("record_nodes", []):
                self.client.set_node_directory(node["node_id"], str(parent))
            self.client.set_recording(parent_directory=str(parent), prepend_text=prepend,
                                      base_text=base, append_text=append)
            if self.new_dir.isChecked():
                self.client.set_recording(start_new_directory=True)
            return self.client.set_mode("RECORD")
        self.current = dict(start=time.strftime("%H:%M:%S"), wall=time.time(),
                            folder=str(parent / f"{prepend}{base}{append}"), notes="")
        self._cmd(start, lambda m: self._set_mode(m))

    def send_marker(self):
        text = self.marker_edit.text().strip()
        if not text:
            return
        if self.mode not in ("ACQUIRE", "RECORD"):
            self.log("Markers can only be sent while streaming")
            return
        self._cmd(lambda: self.client.message(text),
                  lambda r: self.log(f"Marker: {text}"
                                     + ("" if self.mode == "RECORD" else " (not recording)")))
        if self.current is not None and self.mode == "RECORD":
            self.current["notes"] = (self.current.get("notes", "") + f"; {text}").strip("; ")
        self.marker_edit.clear()

    def _recording_started(self):
        if self.current is None:      # started from Open Ephys itself
            self.current = dict(start=time.strftime("%H:%M:%S"), wall=time.time(),
                                folder="", notes="")
        self.log(f"Recording started → {self.current['folder'] or '(folder set in Open Ephys)'}")

    def _recording_stopped(self, dur):
        cur = self.current or dict(start="?", folder="", notes="")
        cur["duration"] = dur
        nodes = self.rec_info.get("record_nodes", [])
        if nodes:
            d = Path(str(nodes[0].get("parent_directory", "")))
            if d.name and (d.exists() or not cur.get("folder")):
                cur["folder"] = str(d)
            cur["experiment"] = nodes[0].get("experiment_number")
            cur["recording"] = nodes[0].get("recording_number")
        self.session.append(cur)
        self.current = None
        self.rec_detail.setText(f"Last: {fmt_time(dur)} → {cur['folder']}")
        self.log(f"Recording stopped after {fmt_time(dur)} (stream keeps running)"
                 if self.mode == "ACQUIRE" else f"Recording stopped after {fmt_time(dur)}")
        if self.auto_inc.isChecked():
            self.run_spin.setValue(self.run_spin.value() + 1)
        self._write_session_log(cur)
        self._refresh_table()

    def _write_session_log(self, cur):
        try:
            folder = Path(cur["folder"])
            if folder.exists():
                with open(folder / "notes.txt", "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d')} {cur['start']}  duration "
                            f"{fmt_time(cur['duration'])}  animal={self.animal_edit.text()}  "
                            f"condition={self.cond_edit.text()}  {cur.get('notes', '')}\n")
        except OSError:
            pass

    def _refresh_table(self):
        t = self.table
        t.setRowCount(len(self.session))
        for i, r in enumerate(self.session):
            for j, val in enumerate([r.get("start", ""), fmt_time(r.get("duration", 0)),
                                     Path(r.get("folder", "")).name, r.get("notes", "")]):
                it = QtWidgets.QTableWidgetItem(val)
                if j == 2:
                    it.setToolTip(r.get("folder", ""))
                t.setItem(i, j, it)
        t.scrollToBottom()

    def _table_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        m = QtWidgets.QMenu(self)
        m.addAction("Open in the viewer", lambda: self.open_recording(row))
        m.addAction("Rename folder…", lambda: self.rename(row))
        m.addAction("Add note…", lambda: self.add_note(row))
        m.addAction("Show folder", lambda: self.show_folder(row))
        m.exec(self.table.viewport().mapToGlobal(pos))

    def open_recording(self, row):
        f = self.session[row].get("folder", "")
        if f and Path(f).exists():
            self.win.open_paths([f], add=True)
            for i in range(self.win.rec_combo.count()):
                if Path(f).name in self.win.rec_combo.itemText(i):
                    self.win.rec_combo.setCurrentIndex(i)
                    break
        else:
            QtWidgets.QMessageBox.information(self, nv.APP_NAME, f"Folder not found:\n{f}")

    def rename(self, row):
        r = self.session[row]
        f = Path(r.get("folder", ""))
        if not f.exists():
            QtWidgets.QMessageBox.information(self, nv.APP_NAME, f"Folder not found:\n{f}")
            return
        if self.mode == "RECORD" and self.current and self.current.get("folder") == str(f):
            QtWidgets.QMessageBox.information(self, nv.APP_NAME, "This recording is still "
                                              "running.")
            return
        if self.mode in ("ACQUIRE", "RECORD") and not self.new_dir.isChecked():
            QtWidgets.QMessageBox.information(
                self, nv.APP_NAME, "Open Ephys may still write the next recording into this "
                "folder. Stop the stream first (or use 'Own folder for every recording').")
            return
        new, ok = QtWidgets.QInputDialog.getText(self, "Rename recording folder", "New name:",
                                                 text=f.name)
        new = re.sub(r'[<>:"/\\|?*]+', "-", new.strip()) if ok else ""
        if not new or new == f.name:
            return
        try:
            f.rename(f.with_name(new))
        except OSError as ex:
            QtWidgets.QMessageBox.warning(self, nv.APP_NAME, f"Could not rename:\n{ex}")
            return
        r["folder"] = str(f.with_name(new))
        self.log(f"Renamed {f.name} → {new}")
        self._refresh_table()

    def add_note(self, row):
        r = self.session[row]
        text, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Note", "Note for this recording:",
                                                           r.get("notes", ""))
        if ok:
            r["notes"] = text.strip()
            try:
                if Path(r["folder"]).exists():
                    with open(Path(r["folder"]) / "notes.txt", "a", encoding="utf-8") as f:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} note: {r['notes']}\n")
            except OSError:
                pass
            self._refresh_table()

    def show_folder(self, row):
        f = self.session[row].get("folder", "")
        if f and Path(f).exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(f))

    def probe_setup(self):
        ProbeSetupDialog(self).exec()

    def launch_oe(self):
        exe = self.settings.value("oe_exe", "")
        if not exe or not Path(exe).exists():
            guess = [Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Open Ephys" /
                     "open-ephys.exe", Path("/Applications/open-ephys.app")]
            exe = next((str(g) for g in guess if g.exists()), "")
        if not exe:
            exe, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Ephys program "
                                                           "(open-ephys.exe)")
        if not exe:
            return
        self.settings.setValue("oe_exe", exe)
        try:
            if sys.platform == "darwin" and exe.endswith(".app"):
                subprocess.Popen(["open", exe])
            else:
                subprocess.Popen([exe], cwd=str(Path(exe).parent))
            self.log("Starting Open Ephys…")
        except OSError as ex:
            QtWidgets.QMessageBox.warning(self, nv.APP_NAME, f"Could not start Open Ephys:\n{ex}")

    def shutdown(self):
        self.timer.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.cmd_pool.shutdown(wait=False, cancel_futures=True)
