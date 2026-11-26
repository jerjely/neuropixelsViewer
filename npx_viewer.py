#!/usr/bin/env python3
"""
Neuropixels Viewer - a quick look at Open Ephys binary recordings.

Opens a Record Node folder, a recording folder or a structure.oebin file and
shows the traces with channels grouped and coloured by shank, ordered by depth.
Shank is derived from the electrode index saved in structure.oebin
(1280 electrodes per shank on NP2.0 probes; NP1.0 / single-shank probes all
land on shank 0).

Usage:  python npx_viewer.py [path]
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")     # never pick up another Qt binding
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import signal

pg.setConfigOptions(antialias=False, imageAxisOrder="row-major")
if __name__ == "__main__":
    sys.modules.setdefault("npx_viewer", sys.modules[__name__])

APP_NAME = "Neuropixels Viewer"
try:
    from version import APP_VERSION        # written by the release build from the git tag
except Exception:
    APP_VERSION = "dev"
APP_URL = "https://github.com/jerjely/NeuropixelsViewer"


def resource_dir():
    """Folder with the bundled files (assets/): next to the script, or inside the
    PyInstaller bundle."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def app_icon():
    for name in ("assets/icon.png", "assets/icon_256.png", "npx_viewer.ico"):
        f = resource_dir() / name
        if f.exists():
            return QtGui.QIcon(str(f))
    return QtGui.QIcon()
ELECTRODES_PER_SHANK = 1280
SHANK_PITCH_UM = 250
SHANK_GAP_ROWS = 3
SHANK_COLORS = ["#4C9BE8", "#F0A23B", "#55C48A", "#E0607E",
                "#A98BEB", "#5FD0D6", "#E8D25A", "#C98F6B"]
DEFAULT_SHANK_COLORS = list(SHANK_COLORS)
GENERIC_COLOR = "#C8CDD4"
TTL_COLORS = ["#FF5C5C", "#FFD24D", "#7CFF8A", "#5CD6FF",
              "#C77DFF", "#FF9F43", "#FFFFFF", "#FF7AD9"]
WINDOWS_S = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
FILTERS = {
    "Raw": None,
    "AP (300-6000 Hz)": (300.0, 6000.0),
    "LFP (1-300 Hz)": (1.0, 300.0),
}
LFP_TARGET_FS = 2500.0
CHUNK_CH = 32
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
CACHE_BYTES = 600e6
PROBE_LIVE_S = 12.0
LIVE_HELP = (
    "Live traces from Open Ephys\n\n"
    "1. In Open Ephys open the Plugin Installer (File ▸ Plugin Installer, Ctrl-P) and install "
    "'ZMQ Interface'.\n"
    "2. Drag 'ZMQ Interface' (Sinks) into the signal chain after the OneBox / Neuropix-PXI "
    "source (next to the Record Node is fine). In the plugin choose the probe stream "
    "(e.g. ProbeA); keep data port 5556.\n"
    "3. Optional - TTL marks from the OneBox ADC: add a second ZMQ Interface, choose the "
    "'OneBox-ADC' stream and set its data port to 5558. Then tick the ADC in "
    "◉ Live ▸ Live settings. Analog channels that swing (photodiode, triggers) are "
    "thresholded automatically; ADC channels set to digital in the OneBox panel also arrive "
    "as TTL events.\n"
    "4. Save the signal chain (File ▸ Save) so this is set up next time.\n"
    "5. Start the stream (Recording panel or Open Ephys) and press ◉ Live.\n\n"
    "Filters and reference (CAR / global demux) are switched here, like SpikeGLX. The live "
    "view uses causal filters; press Pause (Space) to scroll back through the last "
    f"{PROBE_LIVE_S:g} s with zero-phase filters.\n"
    "The probe map comes from the electrodes last sent with Probe setup or from the newest "
    "recording in the 'Save in' folder (whichever is newer); ◉ Live ▸ Probe map from a "
    "recording sets it by hand.")
N_WORKERS = max(2, min(8, (os.cpu_count() or 2) - 1))


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@dataclass
class Stream:
    name: str
    fs: float
    data: np.ndarray            # memmap (samples x channels), int16
    first_sample: int
    ch_names: list
    bit_volts: np.ndarray
    units: str
    ypos: np.ndarray = None
    eidx: np.ndarray = None
    shank: np.ndarray = None
    xpos: np.ndarray = None     # µm within the shank (probe map only)
    readout: np.ndarray = None  # probe readout channel (0-383) of each column
    probe_gen: str = ""         # "NP1" / "NP2" (ADC multiplexing for global demux)

    @property
    def nch(self):
        return self.data.shape[1]

    @property
    def n_samples(self):
        return self.data.shape[0]

    @property
    def duration(self):
        return self.n_samples / self.fs

    @property
    def is_probe(self):
        return self.ypos is not None


@dataclass
class Recording:
    path: Path
    streams: list = field(default_factory=list)
    ttl: list = field(default_factory=list)  # dicts: stream, name, line, rise, fall
    scans: list = field(default_factory=list)  # digital channels still to decode (SpikeGLX)
    fmt: str = "Open Ephys"


def find_oebins(path):
    p = Path(path)
    if p.is_file():
        return [p] if p.name == "structure.oebin" else []
    return sorted(p.rglob("structure.oebin"))


def load_recording(oebin_path):
    oebin_path = Path(oebin_path)
    rec_dir = oebin_path.parent
    meta = json.loads(oebin_path.read_text())
    rec = Recording(path=rec_dir)

    for c in meta.get("continuous", []):
        folder = rec_dir / "continuous" / c["folder_name"].strip("/\\")
        dat = folder / "continuous.dat"
        nch = int(c["num_channels"])
        if not dat.exists() or nch == 0:
            continue
        n = dat.stat().st_size // (2 * nch)
        if n == 0:
            continue
        data = np.memmap(dat, dtype="<i2", mode="r", shape=(n, nch))
        first = 0
        sn = folder / "sample_numbers.npy"
        if sn.exists():
            try:
                first = int(np.load(sn, mmap_mode="r")[0])
            except Exception:
                pass
        chans = c.get("channels", [])
        names = [ch.get("channel_name", f"CH{i}") for i, ch in enumerate(chans)]
        names += [f"CH{i}" for i in range(len(names), nch)]
        bv = np.array([float(ch.get("bit_volts", 1.0)) for ch in chans] +
                      [1.0] * (nch - len(chans)), dtype=np.float32)
        units = (chans[0].get("units", "") if chans else "").replace("uV", "µV")
        st = Stream(name=c.get("stream_name", folder.name), fs=float(c["sample_rate"]),
                    data=data, first_sample=first, ch_names=names, bit_volts=bv, units=units)

        md = [{m["name"]: m["value"][0] for m in ch.get("channel_metadata", [])}
              for ch in chans]
        if len(md) == nch and all("ypos" in m for m in md):
            st.ypos = np.array([m["ypos"] for m in md], dtype=float)
            if all("electrode_index" in m for m in md):
                st.eidx = np.array([m["electrode_index"] for m in md], dtype=int)
            else:
                st.eidx = np.arange(nch)
            if all("shank" in m for m in md):
                st.shank = np.array([m["shank"] for m in md], dtype=int)
            else:
                st.shank = st.eidx // ELECTRODES_PER_SHANK
            st.xpos = (st.eidx % 2) * 32.0
        rec.streams.append(st)

    by_name = {s.name: s for s in rec.streams}
    for ev in meta.get("events", []):
        fn = ev.get("folder_name", "")
        if "TTL" not in fn:
            continue
        d = rec_dir / "events" / fn.strip("/\\")
        try:
            states = np.load(d / "states.npy").astype(int)
            samples = np.load(d / "sample_numbers.npy").astype(np.int64)
        except Exception:
            continue
        src = by_name.get(ev.get("stream_name"))
        fs_ev = float(ev.get("sample_rate", src.fs if src else 30000.0))
        first = src.first_sample if src else (int(samples[0]) if len(samples) else 0)
        t = (samples - first) / fs_ev
        for line in sorted(set(np.abs(states[states != 0]))):
            rec.ttl.append(dict(stream=ev.get("stream_name", "?"),
                                name=ev.get("channel_name", ""), line=int(line),
                                rise=t[states == line], fall=t[states == -line]))
    return rec


# --------------------------------------------------------------------------
# SpikeGLX
# --------------------------------------------------------------------------
SGLX_TYPES = ("ap", "lf", "nidq", "obx")


def read_meta(path):
    meta = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip().lstrip("~")] = v.strip()
    return meta


def _sglx_kind(meta_path):
    name = meta_path.name.lower()
    for kind in SGLX_TYPES:
        if name.endswith(f".{kind}.meta"):
            return kind
    return None


def _ints(s):
    return [int(v) for v in re.findall(r"-?\d+", s)]


def _paren_entries(s):
    """'(a,b)(1:2:3)(...)' -> ['a,b', '1:2:3', ...]"""
    return re.findall(r"\(([^()]*)\)", s)


def _num(meta, keys, default):
    for k in keys:
        if k in meta:
            try:
                return float(meta[k])
            except ValueError:
                pass
    return default


def _np2_type(meta):
    try:
        pt = int(meta.get("imDatPrb_type", "0"))
    except ValueError:
        pt = 0
    return pt != 0 and pt not in (1100, 1110, 1120, 1121, 1122, 1123, 1200, 1300)


def _sglx_probe_stream(meta_path, meta, kind):
    """AP or LF file of one imec probe -> (Stream, sync column info)."""
    bin_path = meta_path.with_suffix(".bin")
    nsaved = int(meta["nSavedChans"])
    n = bin_path.stat().st_size // (2 * nsaved)
    allch = np.memmap(bin_path, dtype="<i2", mode="r", shape=(n, nsaved))
    ap, lf, sy = (_ints(meta.get("snsApLfSy", f"{nsaved - 1},0,1")) + [0, 0, 0])[:3]
    nneu = ap if kind == "ap" else lf
    if nneu == 0:
        nneu = nsaved - sy
    fs = _num(meta, ["imSampRate"], 30000.0 if kind == "ap" else 2500.0)

    chanmap = _paren_entries(meta.get("snsChanMap", ""))[1:]
    names = [c.split(";")[0] for c in chanmap][:nneu]
    if len(names) < nneu:
        names = [f"{kind.upper()}{i}" for i in range(nneu)]
    orig = [int(re.sub(r"\D", "", nm) or i) for i, nm in enumerate(names)]

    # gain -> µV per bit
    rng_max = _num(meta, ["imAiRangeMax"], 0.6)
    np2 = _np2_type(meta)
    maxint = _num(meta, ["imMaxInt"], 8192.0 if np2 else 512.0)
    imro = _paren_entries(meta.get("imroTbl", ""))
    imro_hdr, imro = (_ints(imro[0]) if imro else []), [_ints(e) for e in imro[1:]]
    gains = np.full(nneu, 80.0 if np2 else (500.0 if kind == "ap" else 250.0))
    if not np2 and imro and len(imro[0]) >= 5:      # NP1.0: (chan bank refid apgain lfgain ...)
        col = 3 if kind == "ap" else 4
        for i, oc in enumerate(orig):
            if oc < len(imro) and imro[oc][col] > 0:
                gains[i] = imro[oc][col]
    bv = (rng_max / maxint / gains * 1e6).astype(np.float32)

    # geometry
    shank = np.zeros(nneu, int)
    xpos = np.zeros(nneu)
    ypos = np.arange(nneu, dtype=float) * 10
    geom = _paren_entries(meta.get("snsGeomMap", ""))
    smap = _paren_entries(meta.get("snsShankMap", ""))
    if len(geom) > nneu:
        g = [_ints(e) for e in geom[1:nneu + 1]]
        shank = np.array([e[0] for e in g], int)
        xpos = np.array([e[1] for e in g], float)
        ypos = np.array([e[2] for e in g], float)
    elif len(smap) > nneu:
        g = [_ints(e) for e in smap[1:nneu + 1]]
        pitch = 15.0 if np2 else 20.0
        shank = np.array([e[0] for e in g], int)
        xpos = np.array([e[1] for e in g], float) * 32.0
        ypos = np.array([e[2] for e in g], float) * pitch
    # electrode index (for ordering ties): from the imro table when available
    eidx = np.arange(nneu)
    if imro and len(imro) >= nneu:
        try:
            ent = [imro[oc] for oc in orig]
            if len(ent[0]) == 5 and np2:          # (chan shank bank refid elec)
                eidx = np.array([e[1] * ELECTRODES_PER_SHANK + e[4] for e in ent])
            elif len(ent[0]) == 4 and np2:        # NP2.0 single shank (chan bank refid elec)
                eidx = np.array([e[3] for e in ent])
            elif not np2:                         # NP1.0: chan + bank*384
                eidx = np.array([e[0] + 384 * e[1] for e in ent])
        except (IndexError, TypeError):
            pass

    probe = meta_path.name.split(".")[-3] if meta_path.name.count(".") >= 3 else "imec"
    st = Stream(name=f"{probe}.{kind}", fs=fs, data=allch[:, :nneu], first_sample=0,
                ch_names=names, bit_volts=bv, units="µV",
                ypos=ypos, eidx=eidx, shank=shank, xpos=xpos,
                readout=np.array(orig) % 384, probe_gen="NP2" if np2 else "NP1")
    sync = None
    if sy > 0 and nsaved > nneu:
        sync = dict(stream=st.name, name=f"{probe} sync", col=allch[:, nsaved - 1], fs=fs)
    return st, sync


def _sglx_aux_stream(meta_path, meta, kind):
    """NIDQ / OneBox (obx) file -> analog Stream + digital word columns to decode."""
    bin_path = meta_path.with_suffix(".bin")
    nsaved = int(meta["nSavedChans"])
    n = bin_path.stat().st_size // (2 * nsaved)
    allch = np.memmap(bin_path, dtype="<i2", mode="r", shape=(n, nsaved))
    if kind == "nidq":
        mn, ma, xa, dw = (_ints(meta.get("snsMnMaXaDw", f"0,0,{nsaved},0")) + [0] * 4)[:4]
        n_an = mn + ma + xa
        fs = _num(meta, ["niSampRate"], 25000.0)
        rmax = _num(meta, ["niAiRangeMax"], 5.0)
        maxint = _num(meta, ["niMaxInt"], 32768.0)
        g = np.ones(n_an)
        g[:mn] = _num(meta, ["niMNGain"], 1.0)
        g[mn:mn + ma] = _num(meta, ["niMAGain"], 1.0)
    else:
        xa, dw, sy = (_ints(meta.get("snsXaDwSy", meta.get("acqXaDwSy", f"{nsaved},0,0")))
                      + [0] * 3)[:3]
        n_an = xa
        fs = _num(meta, ["obSampRate", "imSampRate"], 30000.0)
        rmax = _num(meta, ["obAiRangeMax", "imAiRangeMax"], 5.0)
        maxint = _num(meta, ["obMaxInt", "imMaxInt"], 32768.0)
        g = np.ones(n_an)
    chanmap = _paren_entries(meta.get("snsChanMap", ""))[1:]
    names = [c.split(";")[0] for c in chanmap]
    if len(names) < nsaved:
        names = [f"A{i}" for i in range(n_an)] + [f"D{i}" for i in range(nsaved - n_an)]
    label = meta_path.name.split(".")[-3] if kind == "obx" and meta_path.name.count(".") >= 3 \
        else kind
    st = None
    if n_an > 0:
        st = Stream(name=label, fs=fs, data=allch[:, :n_an], first_sample=0,
                    ch_names=names[:n_an], bit_volts=(rmax / maxint / g).astype(np.float32),
                    units="V")
    syncs = [dict(stream=label, name=names[c] if c < len(names) else f"word{c}",
                  col=allch[:, c], fs=fs) for c in range(n_an, nsaved)]
    return st, syncs


def decode_digital(col, fs, chunk=1 << 21):
    """Edges of every bit that changes in a 16-bit digital word column -> {bit: (rise, fall)}."""
    rises, falls = {}, {}
    prev = None
    for c0 in range(0, len(col), chunk):
        w = np.asarray(col[c0:c0 + chunk]).view(np.uint16)
        if len(w) == 0:
            break
        if prev is None:
            prev = w[0]
        w2 = np.concatenate([[prev], w])
        prev = w[-1]
        ch = np.nonzero(w2[1:] ^ w2[:-1])[0]
        if len(ch) == 0:
            continue
        before, after = w2[ch], w2[ch + 1]
        for bit in range(16):
            m = 1 << bit
            up = ch[((after & m) != 0) & ((before & m) == 0)]
            dn = ch[((after & m) == 0) & ((before & m) != 0)]
            if len(up):
                rises.setdefault(bit, []).append((up + c0) / fs)
            if len(dn):
                falls.setdefault(bit, []).append((dn + c0) / fs)
    out = {}
    for bit in sorted(set(rises) | set(falls)):
        out[bit] = (np.concatenate(rises.get(bit, [np.zeros(0)])),
                    np.concatenate(falls.get(bit, [np.zeros(0)])))
    return out


def load_spikeglx(meta_paths):
    meta_paths = sorted(meta_paths, key=lambda m: (SGLX_TYPES.index(_sglx_kind(m)), m.name))
    rec = Recording(path=meta_paths[0].parent, fmt="SpikeGLX")
    lf_sync_for = set()
    for mp in meta_paths:
        if _sglx_kind(mp) == "lf":
            lf_sync_for.add(mp.name.split(".")[-3] if mp.name.count(".") >= 3 else "")
    for mp in meta_paths:
        kind = _sglx_kind(mp)
        if not mp.with_suffix(".bin").exists():
            continue
        meta = read_meta(mp)
        if kind in ("ap", "lf"):
            st, sync = _sglx_probe_stream(mp, meta, kind)
            rec.streams.append(st)
            probe = st.name.split(".")[0]
            # decode the sync line from the (12x smaller) LF file when there is one
            if sync is not None and (kind == "lf" or probe not in lf_sync_for):
                rec.scans.append(sync)
        else:
            st, syncs = _sglx_aux_stream(mp, meta, kind)
            if st is not None:
                rec.streams.append(st)
            rec.scans.extend(syncs)
    return rec


def run_scan(job):
    """Decode one digital column into TTL dicts (runs in a background thread)."""
    out = []
    for bit, (rise, fall) in decode_digital(job["col"], job["fs"]).items():
        out.append(dict(stream=job["stream"], name=job["name"], line=bit, rise=rise, fall=fall))
    return out


def find_recordings(path):
    """Everything openable under path -> list of (label, loader)."""
    p = Path(path)
    root = p if p.is_dir() else p.parent
    found = []
    if p.is_file():
        oebins = [p] if p.name == "structure.oebin" else []
        metas = []
        if p.suffix.lower() in (".bin", ".meta"):
            key = p.name.split(".")[0]
            metas = [m for m in p.parent.parent.rglob(f"{key}.*.meta") if _sglx_kind(m)]
            root = p.parent.parent
    else:
        oebins = sorted(p.rglob("structure.oebin"))
        metas = [m for m in p.rglob("*.meta") if _sglx_kind(m)]
    import npx_sorting as ns
    prepared = []
    cand = [p] if p.is_dir() else [p.parent, p.parent.parent]
    if p.is_dir():
        cand += [j.parent for j in p.rglob("recording.json")]
    for d in dict.fromkeys(cand):
        if ns.is_prepared(d):
            prepared.append(d)
            found.append((f"{d.name}  [Prepared]", lambda d=d: ns.load_prepared(d)))
    ks_dirs = []
    if p.is_dir():
        ks_dirs = [s.parent for s in p.rglob("spike_times.npy") if (s.parent / "params.py").exists()]
    elif p.name in ("params.py", "spike_times.npy"):
        ks_dirs = [p.parent]
    for k in ks_dirs:
        if any(k == d or d in k.parents for d in prepared):
            continue
        found.append((f"{k.parent.name}/{k.name}  [Kilosort]",
                      lambda k=k: ns.load_kilosort_folder(k)))
    for ob in oebins:
        rel = ob.parent.relative_to(root) if ob.parent != root else Path(ob.parent.name)
        found.append((str(rel), lambda ob=ob: load_recording(ob)))
    groups = {}
    for m in metas:
        run_dir = m.parent.parent if re.search(r"_imec\d+$", m.parent.name) else m.parent
        groups.setdefault((run_dir, m.name.split(".")[0]), []).append(m)
    for (run_dir, key), ms in sorted(groups.items(), key=lambda kv: str(kv[0])):
        found.append((f"{key}  [SpikeGLX]", lambda ms=ms: load_spikeglx(ms)))
    return found


# --------------------------------------------------------------------------
# Signal processing for one display window
# --------------------------------------------------------------------------
_sos_cache = {}


def _sos(lo, hi, fs):
    key = (lo, hi, fs)
    if key not in _sos_cache:
        hi = min(hi, 0.45 * fs)
        _sos_cache[key] = signal.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return _sos_cache[key]


def proc_factor(st, mode):
    """Decimation factor before filtering (LFP is processed at ~2.5 kHz)."""
    band = FILTERS[mode]
    if band is not None and band[1] <= 500 and st.fs > 2 * LFP_TARGET_FS:
        return int(st.fs // LFP_TARGET_FS)
    return 1


def stream_offsets(st):
    """Per-channel baseline from short snippets spread over the whole file.
    Probe: median (DC offset). Analog inputs: middle of the 1-99 % range."""
    off = getattr(st, "_offsets", None)
    if off is not None:
        return off
    n = st.n_samples
    L = min(n, 3000)
    starts = np.unique(np.linspace(0, max(n - L, 0), 12).astype(int))
    snip = np.concatenate([np.asarray(st.data[s:s + L]) for s in starts]).astype(np.float32)
    if st.is_probe:
        off = np.median(snip, axis=0)
    else:
        lo, hi = np.percentile(snip, [1, 99], axis=0)
        off = (lo + hi) / 2
    st._offsets = off.astype(np.float32)
    return st._offsets


def _median_ref(raw, gch, offsets, bit_volts):
    """Per-sample median across channels gch (common median reference), in volts units.
    Works on int16 directly when all channels share one gain, which is ~2x faster."""
    n = raw.shape[0]
    ref = np.empty(n, np.float32)
    m = len(gch) // 2
    kth = [m - 1, m] if len(gch) % 2 == 0 and len(gch) > 1 else [m]
    bv = bit_volts[gch]
    same_gain = np.allclose(bv, bv[0])
    off_i = np.round(offsets[gch]).astype(np.int16)
    for t in range(0, n, 20000):
        blk = raw[t:t + 20000][:, gch]
        if same_gain:
            blk = blk - off_i
            part = np.partition(blk, kth, axis=1)[:, kth]
            ref[t:t + 20000] = part.mean(axis=1, dtype=np.float32) * bv[0]
        else:
            blk = (blk.astype(np.float32) - offsets[gch]) * bv
            ref[t:t + 20000] = np.median(blk, axis=1)
    return ref


REF_MODES = {"off": "No reference", "shank": "Median per shank (CAR)",
             "demux": "Global demux (CAR per ADC time slot)"}


def probe_generation(st):
    """NP1 (12 channels per ADC, 32 ADCs) or NP2 (16 channels per ADC, 24 ADCs)."""
    if st.probe_gen:
        return st.probe_gen
    y = np.asarray(st.ypos) if st.ypos is not None else np.zeros(1)
    multi = st.shank is not None and len(np.unique(st.shank)) > 1
    if multi or np.any(np.mod(y, 20) != 0):
        return "NP2"
    return "NP1"


def demux_groups(st):
    """ADC time slot of every channel: channels in the same slot are digitised at the same
    moment (SpikeGLX/CatGT 'global demux'). Based on the IMEC ADC multiplexing scheme."""
    g = getattr(st, "_demux", None)
    if g is not None:
        return g
    per_adc = 12 if probe_generation(st) == "NP1" else 16
    full = np.arange(384)
    adc = (full // (per_adc * 2)) * 2 + full % 2
    slot = np.zeros(384, int)
    for a in np.unique(adc):
        idx = full[adc == a]
        slot[idx] = np.arange(len(idx))
    ro = st.readout if st.readout is not None else np.arange(st.nch)
    st._demux = slot[np.asarray(ro) % 384]
    return st._demux


def reference_groups(st, car):
    """Channel groups for the median reference, or None for no reference.
    car: False/None/"off", True/"shank" (median per shank) or "demux"."""
    if not car or car == "off" or not st.is_probe:
        return None
    if car == "demux":
        return demux_groups(st)
    return st.shank if st.shank is not None else np.zeros(st.nch, int)


def process_block(st, mode, car, q, k, b0, nb):
    """Filter (+ CAR) all channels and reduce to display bins.

    One bin = k processed samples = k*q raw samples. Covers bins [b0, b0+nb).
    Returns dict with mn, mx, mean: (nbins, nch) float32, and sd: (nch,) robust noise.
    """
    fs = st.fs
    band = FILTERS[mode]
    i0 = b0 * k * q
    i1 = min(st.n_samples, (b0 + nb) * k * q)
    i1 = i0 + ((i1 - i0) // q) * q
    if i1 <= i0:
        return None
    pad = 0 if band is None else int((1.0 if band[0] < 10 else 0.015) * fs)
    pad -= pad % q
    a = max(0, i0 - pad)
    b = min(st.n_samples, i1 + pad)
    b = a + ((b - a) // q) * q
    raw = np.asarray(st.data[a:b])
    offsets = stream_offsets(st)
    groups = reference_groups(st, car)
    car = groups is not None
    fs_out = fs / q
    trim0 = (i0 - a) // q
    ntrim = (i1 - i0) // q
    nch = st.nch
    nbins = int(np.ceil(ntrim / k))
    out = {key: np.empty((nbins, nch), np.float32) for key in ("mn", "mx", "mean")}
    sd = np.empty(nch, np.float32)

    def base(cc):
        x = (raw[:, cc].astype(np.float32) - offsets[cc]) * st.bit_volts[cc]
        if q > 1:
            x = x.reshape(-1, q, len(cc)).mean(axis=1)
        return x

    def finish(x, cc):
        if band is not None:
            sos = _sos(band[0], band[1], fs_out)
            if x.shape[0] > 3 * (2 * sos.shape[0] + 1):
                x = signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
        x = x[trim0:trim0 + ntrim]
        xs = x[::max(1, x.shape[0] // 4000)]
        sd[cc] = np.median(np.abs(xs - np.median(xs, axis=0)), axis=0) / 0.6745
        full = (x.shape[0] // k) * k
        if full:
            xr = x[:full].reshape(-1, k, x.shape[1])
            nf = xr.shape[0]
            out["mn"][:nf, cc] = xr.min(axis=1)
            out["mx"][:nf, cc] = xr.max(axis=1)
            out["mean"][:nf, cc] = xr.mean(axis=1)
        if full < x.shape[0]:
            tail = x[full:]
            out["mn"][-1, cc] = tail.min(axis=0)
            out["mx"][-1, cc] = tail.max(axis=0)
            out["mean"][-1, cc] = tail.mean(axis=0)

    chunks = [np.arange(c, min(c + CHUNK_CH, nch)) for c in range(0, nch, CHUNK_CH)]
    if q > 1:
        x = np.concatenate([base(cc) for cc in chunks], axis=1)
        if car:
            for s in np.unique(groups):
                cols = np.where(groups == s)[0]
                if len(cols) > 1:
                    x[:, cols] -= np.median(x[:, cols], axis=1, keepdims=True)
        for cc in chunks:
            finish(x[:, cc], cc)
    else:
        if car:
            shanks = np.unique(groups)
            refs = np.stack([_median_ref(raw, np.where(groups == s)[0], offsets, st.bit_volts)
                             for s in shanks], axis=1)
            ref_col = np.searchsorted(shanks, groups)
        for cc in chunks:
            x = base(cc)
            if car:
                x -= refs[:, ref_col[cc]]
            finish(x, cc)
    out["sd"] = sd
    return out


def rasterize(mn, mx, offs, color_idx, palette, ylo, yhi, H):
    """Draw min/max columns of many traces into an RGBA image (fast, numpy only).

    mn, mx: (ncols, ntr) values, offs: (ntr,) vertical offset per trace,
    color_idx: (ntr,) index into palette (list of RGBA tuples).
    Image row 0 corresponds to ylo. Neighbouring columns are joined so traces
    stay continuous.
    """
    ncols = mn.shape[0]
    img = np.zeros((H, ncols, 4), np.uint8)
    if ncols == 0 or mn.shape[1] == 0 or yhi <= ylo:
        return img
    scale = H / (yhi - ylo)
    with np.errstate(invalid="ignore"):
        r0 = np.floor((mn + offs - ylo) * scale)
        r1 = np.floor((mx + offs - ylo) * scale)
        lo, hi = r0.copy(), r1.copy()
        lo[1:] = np.minimum(r0[1:], r1[:-1])
        hi[1:] = np.maximum(r1[1:], r0[:-1])
        vis = np.isfinite(lo) & np.isfinite(hi) & (hi >= 0) & (lo < H)
    np.clip(lo, 0, H - 1, out=lo, where=vis)
    np.clip(hi, 0, H - 1, out=hi, where=vis)
    colgrid = np.broadcast_to(np.arange(ncols)[:, None], lo.shape)
    for g in np.unique(color_idx):
        sel = color_idx == g
        v = vis[:, sel]
        if not v.any():
            continue
        l = lo[:, sel][v].astype(np.int64)
        h = hi[:, sel][v].astype(np.int64)
        c = colgrid[:, sel][v]
        rmin, rmax = int(l.min()), int(h.max())
        nrow = rmax - rmin + 2
        size = nrow * ncols
        d = (np.bincount((l - rmin) * ncols + c, minlength=size)
             - np.bincount((h - rmin + 1) * ncols + c, minlength=size))
        cov = np.cumsum(d[:size].reshape(nrow, ncols), axis=0)[:nrow - 1] > 0
        img[rmin:rmax + 1][cov] = palette[g]
    return img


class BlockEngine(QtCore.QObject):
    """Processes blocks on background threads and keeps an LRU cache of results."""
    ready = QtCore.Signal(object)

    def __init__(self):
        super().__init__()
        self.pool = ThreadPoolExecutor(N_WORKERS)
        self.cache = OrderedDict()
        self.pending = {}
        self.errors = {}
        self.nbytes = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            v = self.cache.get(key)
            if v is not None:
                self.cache.move_to_end(key)
            return v

    def has(self, key):
        with self.lock:
            return key in self.cache

    def request(self, key, fn):
        with self.lock:
            if key in self.cache or key in self.pending or key in self.errors:
                return
            self.pending[key] = self.pool.submit(self._run, key, fn)

    def prune(self, wanted):
        """Cancel queued work that is no longer needed."""
        with self.lock:
            for key in list(self.pending):
                if key not in wanted and self.pending[key].cancel():
                    del self.pending[key]

    def _run(self, key, fn):
        try:
            res, err = fn(), None
        except Exception as ex:
            res, err = None, ex
        with self.lock:
            self.pending.pop(key, None)
            if err is not None:
                self.errors[key] = err
            elif res is not None:
                size = sum(v.nbytes for v in res.values())
                self.cache[key] = res
                self.nbytes += size
                while self.nbytes > CACHE_BYTES and len(self.cache) > 1:
                    _, old = self.cache.popitem(last=False)
                    self.nbytes -= sum(v.nbytes for v in old.values())
        self.ready.emit(key)

    def shutdown(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------
# Analog input -> TTL edges (photodiode, trigger lines on the OneBox / NIDQ ADC)
# --------------------------------------------------------------------------
def analog_level(st, ch):
    """Low/high levels (2nd/98th percentile) of an analog channel from snippets."""
    n = st.n_samples
    L = int(min(n, 0.5 * st.fs))
    starts = np.unique(np.linspace(0, max(n - L, 0), 20).astype(int))
    v = np.concatenate([np.asarray(st.data[s:s + L, ch]) for s in starts]).astype(np.float64)
    v = v * float(st.bit_volts[ch])
    lo, hi = np.percentile(v, [2, 98])
    return float(lo), float(hi)


def analog_ttl(st, ch, thr=None, hyst=None, min_ms=1.0, invert=False, progress=None):
    """Threshold crossings of an analog channel with hysteresis.
    Returns (rise_times, fall_times, threshold) in s from the stream start; 'rise' is the
    onset (signal going above threshold, or below with invert=True)."""
    lo, hi = analog_level(st, ch)
    if thr is None:
        thr = (lo + hi) / 2
    if hyst is None:
        hyst = max(0.1 * abs(hi - lo), 1e-6)
    bv = float(st.bit_volts[ch])
    up, dn = (thr + hyst / 2) / bv, (thr - hyst / 2) / bv
    if bv < 0:
        up, dn = dn, up
    chunk = int(20 * st.fs)
    state = None
    rises, falls = [], []
    for c0 in range(0, st.n_samples, chunk):
        x = np.asarray(st.data[c0:c0 + chunk, ch]).astype(np.float64)
        s = np.full(len(x), -1, np.int8)
        s[x > up] = 1
        s[x < dn] = 0
        if state is None:
            first = s[s >= 0]
            state = int(first[0]) if len(first) else 0
        s = np.concatenate([[state], s])
        idx = np.where(s >= 0, np.arange(len(s)), 0)
        np.maximum.accumulate(idx, out=idx)
        s = s[idx]
        d = np.diff(s.astype(np.int8))
        rises.append((np.flatnonzero(d == 1) + c0) / st.fs)
        falls.append((np.flatnonzero(d == -1) + c0) / st.fs)
        state = int(s[-1])
        if progress is not None:
            progress(min(1.0, (c0 + chunk) / st.n_samples))
    r = np.concatenate(rises) if rises else np.zeros(0)
    f = np.concatenate(falls) if falls else np.zeros(0)
    if invert:
        r, f = f, r
    if min_ms > 0 and len(r):
        # drop pulses shorter than min_ms (onset -> offset)
        j = np.searchsorted(f, r)
        dur = np.where(j < len(f), f[np.minimum(j, len(f) - 1)] - r, np.inf)
        keep = dur >= min_ms / 1000.0
        bad_f = set(np.minimum(j[~keep], len(f) - 1).tolist()) if len(f) else set()
        r = r[keep]
        f = np.array([x for i, x in enumerate(f) if i not in bad_f])
    return r, f, thr


# --------------------------------------------------------------------------
# Single-channel threshold spike detection
# --------------------------------------------------------------------------
SPIKE_BAND = (300.0, 6000.0)


def shank_channels(st, ch):
    if st.shank is None:
        return np.arange(st.nch)
    return np.where(st.shank == st.shank[ch])[0]


def filtered_channel(st, ch, i0, i1, car):
    """AP-band (300-6000 Hz) signal of one channel for samples [i0, i1), in µV."""
    fs = st.fs
    i0, i1 = max(0, int(i0)), min(st.n_samples, int(i1))
    pad = int(0.02 * fs)
    a, b = max(0, i0 - pad), min(st.n_samples, i1 + pad)
    raw = np.asarray(st.data[a:b])
    off = stream_offsets(st)
    x = (raw[:, ch].astype(np.float32) - off[ch]) * st.bit_volts[ch]
    groups = reference_groups(st, car)
    if groups is not None:
        x = x - _median_ref(raw, np.where(groups == groups[ch])[0], off, st.bit_volts)
    sos = _sos(SPIKE_BAND[0], SPIKE_BAND[1], fs)
    if x.shape[0] > 3 * (2 * sos.shape[0] + 1):
        x = signal.sosfiltfilt(sos, x).astype(np.float32)
    return x[i0 - a:i1 - a]


def channel_noise(st, ch, car):
    """Robust noise s.d. (median absolute deviation) of the AP-band signal,
    estimated from short snippets spread over the whole recording (cached)."""
    cache = st.__dict__.setdefault("_noise", {})
    key = (int(ch), str(car or "off"))
    if key not in cache:
        n = st.n_samples
        L = int(min(n, 0.5 * st.fs))
        starts = np.unique(np.linspace(0, max(n - L, 0), 10).astype(int))
        xs = np.concatenate([filtered_channel(st, ch, s, s + L, car) for s in starts])
        cache[key] = float(np.median(np.abs(xs - np.median(xs))) / 0.6745) or 1.0
    return cache[key]


def find_spikes(x, fs, thr, polarity, dead, last=-(1 << 60)):
    """Threshold crossings -> peak indices. polarity 'neg', 'pos' or 'both';
    dead = dead time in samples; last = index of the previous spike (for chunked use)."""
    y = -x if polarity == "neg" else (x if polarity == "pos" else np.abs(x))
    above = y > thr
    on = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if len(on) == 0:
        return np.zeros(0, np.int64)
    w = max(1, int(0.0008 * fs))                      # peak search window after crossing
    idx = np.minimum(on[:, None] + np.arange(w), len(y) - 1)
    pk = idx[np.arange(len(on)), np.argmax(y[idx], axis=1)]
    keep = []
    for p in pk:
        if p - last >= dead:
            keep.append(p)
            last = p
    return np.array(keep, np.int64)


def detect_spikes(st, ch, t0, t1, car, k_sd, polarity, dead_ms=1.0, max_waves=300,
                  progress=None, cancelled=None):
    """Threshold spike detection on one channel between t0 and t1 (s)."""
    fs = st.fs
    sd = channel_noise(st, ch, car)
    thr = k_sd * sd
    i0 = max(0, int(t0 * fs))
    i1 = min(st.n_samples, int(t1 * fs))
    pre, post = int(0.001 * fs), int(0.002 * fs)
    dead = max(1, int(dead_ms * 1e-3 * fs))
    chunk = int(10 * fs)
    times, amps = [], []
    waves = np.zeros((0, pre + post), np.float32)
    rng = np.random.default_rng(0)
    seen, last = 0, -(1 << 60)
    for c0 in range(i0, i1, chunk):
        if cancelled is not None and cancelled():
            return None
        c1 = min(i1, c0 + chunk)
        s0, s1 = max(0, c0 - pre), min(st.n_samples, c1 + post)
        x = filtered_channel(st, ch, s0, s1, car)
        pk = find_spikes(x, fs, thr, polarity, dead, last - s0)
        g = pk + s0
        sel = (g >= c0) & (g < c1)
        pk, g = pk[sel], g[sel]
        if len(g):
            last = int(g[-1])
            times.append(g / fs)
            amps.append(x[pk])
            ok = pk[(pk >= pre) & (pk + post <= len(x))]
            if len(ok):
                new = np.stack([x[p - pre:p + post] for p in ok])
                # reservoir sample of waveforms
                for wv in new:
                    seen += 1
                    if len(waves) < max_waves:
                        waves = np.vstack([waves, wv[None]])
                    else:
                        j = rng.integers(0, seen)
                        if j < max_waves:
                            waves[j] = wv
        if progress is not None:
            progress((c1 - i0) / max(1, i1 - i0))
    times = np.concatenate(times) if times else np.zeros(0)
    amps = np.concatenate(amps) if amps else np.zeros(0, np.float32)
    return dict(ch=int(ch), t0=i0 / fs, t1=i1 / fs, times=times, amps=amps, waves=waves,
                wave_t=(np.arange(pre + post) - pre) / fs * 1000.0, sd=sd, thr=thr,
                k_sd=k_sd, polarity=polarity, car=car or "off", dead_ms=dead_ms)


# --------------------------------------------------------------------------
# Threshold spike detection on every channel (rudimentary "sorting" by channel)
# --------------------------------------------------------------------------
def _ap_chunk(st, a, b, car, pool):
    """AP-band (300-6000 Hz, zero-phase) of all channels for samples [a, b), µV."""
    raw = np.asarray(st.data[a:b])
    off = stream_offsets(st)
    x = (raw.astype(np.float32) - off) * st.bit_volts
    groups = reference_groups(st, car)
    if groups is not None:
        def ref(cols):
            blk = x[:, cols]
            m = len(cols) // 2
            kth = [m - 1, m] if len(cols) % 2 == 0 else [m]
            x[:, cols] = blk - np.partition(blk, kth, axis=1)[:, kth].mean(axis=1, keepdims=True)
        sets = [np.where(groups == g)[0] for g in np.unique(groups)]
        list(pool.map(ref, [c for c in sets if len(c) > 1]))
    sos = _sos(SPIKE_BAND[0], SPIKE_BAND[1], st.fs)
    if x.shape[0] <= 3 * (2 * sos.shape[0] + 1):
        return x
    step = max(16, -(-st.nch // N_WORKERS))
    parts = [slice(c, min(st.nch, c + step)) for c in range(0, st.nch, step)]

    sos32 = sos.astype(np.float32)

    def filt(sl):                          # channels contiguous: ~1/3 faster
        xt = np.ascontiguousarray(x[:, sl].T)
        x[:, sl] = signal.sosfiltfilt(sos32, xt, axis=1).T
    list(pool.map(filt, parts))
    return x


def all_channel_noise(st, car, pool):
    """Robust noise s.d. (MAD) of every channel from 10 snippets spread over the stream."""
    n = st.n_samples
    L = int(min(n, 0.5 * st.fs))
    pad = int(0.02 * st.fs)
    xs = []
    for s0 in np.unique(np.linspace(0, max(n - L, 0), 10).astype(int)):
        a, b = max(0, s0 - pad), min(n, s0 + L + pad)
        xs.append(_ap_chunk(st, a, b, car, pool)[s0 - a:s0 - a + L])
    x = np.concatenate(xs)
    sd = np.median(np.abs(x - np.median(x, axis=0)), axis=0) / 0.6745
    sd[~(sd > 0)] = 1.0
    return sd.astype(np.float32)


def _dedup(t, ch, amp, st, d_samp, radius):
    """Keep an event only if no larger event lies within d_samp samples on a channel of the
    same shank within radius µm (the same spike seen on neighbouring sites)."""
    if len(t) < 2 or radius <= 0:
        return np.ones(len(t), bool)
    o = np.argsort(t, kind="stable")
    t, ch, a = t[o], ch[o], np.abs(amp[o])
    lo = np.searchsorted(t, t - d_samp, "left")
    hi = np.searchsorted(t, t + d_samp, "right")
    cnt = hi - lo
    i = np.repeat(np.arange(len(t)), cnt)
    j = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    m = i != j
    i, j = i[m], j[m]
    xp = st.xpos if st.xpos is not None else np.zeros(st.nch)
    yp = st.ypos
    sh = st.shank if st.shank is not None else np.zeros(st.nch, int)
    ci, cj = ch[i], ch[j]
    near = (sh[ci] == sh[cj]) & ((xp[ci] - xp[cj]) ** 2 + (yp[ci] - yp[cj]) ** 2 <= radius ** 2)
    bigger = (a[j] > a[i]) | ((a[j] == a[i]) & (j < i))
    drop = np.zeros(len(t), bool)
    drop[i[near & bigger]] = True
    keep = np.empty(len(t), bool)
    keep[o] = ~drop
    return keep


def detect_all_spikes(st, t0, t1, car, k_sd, polarity, dead_ms=1.0, radius_um=40.0,
                      window_ms=0.4, progress=None, cancelled=None):
    """Threshold detection on every channel. Returns times (s), channels, amplitudes (µV)."""
    fs = st.fs
    pool = ThreadPoolExecutor(N_WORKERS)
    try:
        sd = all_channel_noise(st, car, pool)
        thr = (k_sd * sd).astype(np.float32)
        i0, i1 = max(0, int(t0 * fs)), min(st.n_samples, int(t1 * fs))
        chunk, pad = int(2 * fs), int(0.02 * fs)
        dead = max(1, int(dead_ms * 1e-3 * fs))
        w = max(1, int(0.0008 * fs))
        d_samp = max(1, int(window_ms * 1e-3 * fs))
        T, C, A = [], [], []
        last = np.full(st.nch, -(1 << 60), np.int64)
        for c0 in range(i0, i1, chunk):
            if cancelled is not None and cancelled():
                return None
            c1 = min(i1, c0 + chunk)
            a, b = max(0, c0 - pad), min(st.n_samples, c1 + pad)
            x = _ap_chunk(st, a, b, car, pool)
            y = -x if polarity == "neg" else (x if polarity == "pos" else np.abs(x))
            above = y > thr
            ti, ci = np.nonzero(above[1:] & ~above[:-1])
            ti = ti + 1
            if len(ti):
                idx = np.minimum(ti[:, None] + np.arange(w), len(y) - 1)
                pk = idx[np.arange(len(ti)), np.argmax(y[idx, ci[:, None]], axis=1)]
                g = pk + a
                sel = (g >= c0) & (g < c1)
                pk, g, ci = pk[sel], g[sel], ci[sel]
                o = np.lexsort((g, ci))                 # per channel, in time order
                pk, g, ci = pk[o], g[o], ci[o]
                prev = np.empty_like(g)
                prev[1:] = g[:-1]
                first = np.ones(len(g), bool)
                first[1:] = ci[1:] != ci[:-1]
                prev[first] = last[ci[first]]
                ok = g - prev >= dead
                pk, g, ci = pk[ok], g[ok], ci[ok]
                amp = x[pk, ci]
                if len(g):
                    keep = _dedup(g, ci, amp, st, d_samp, radius_um)
                    pk, g, ci, amp = pk[keep], g[keep], ci[keep], amp[keep]
                    np.maximum.at(last, ci, g)
                    T.append(g)
                    C.append(ci)
                    A.append(amp)
            if progress is not None:
                progress((c1 - i0) / max(1, i1 - i0))
    finally:
        pool.shutdown(wait=False)
    g = np.concatenate(T) if T else np.zeros(0, np.int64)
    ch = np.concatenate(C) if C else np.zeros(0, np.int64)
    amp = np.concatenate(A) if A else np.zeros(0, np.float32)
    o = np.argsort(g, kind="stable")
    dur = max(1e-9, (i1 - i0) / fs)
    return dict(times=g[o] / fs, samples=g[o], ch=ch[o].astype(np.int32),
                amps=amp[o].astype(np.float32), sd=sd, thr=thr, t0=i0 / fs, t1=i1 / fs,
                rate=np.bincount(ch, minlength=st.nch) / dur, k_sd=k_sd, polarity=polarity,
                car=car or "off", dead_ms=dead_ms, radius_um=radius_um, window_ms=window_ms)


# --------------------------------------------------------------------------
# Export of selected channels for Toothy (LFP: .mat + probeinterface .json)
# --------------------------------------------------------------------------
MAT_LIMIT_BYTES = 1.9e9          # MATLAB v5 files hold at most 2 GB per variable


def export_lfp(st, chans, t0, t1, fs_out, car, out_path, progress=None, cancelled=None):
    """Write selected channels, low-passed and resampled to fs_out, in µV.

    .mat: variables data (samples x channels, float32), fs, units='uV', channel_names,
          shank, xpos, ypos, t_start  (Toothy reads fs and units from it automatically)
    .npy: plain samples x channels float32 array (Toothy asks for fs and units)
    """
    from fractions import Fraction
    out_path = Path(out_path)
    chans = np.asarray(chans, int)
    fs = st.fs
    fr = Fraction(fs_out / fs).limit_denominator(1000)
    up, down = fr.numerator, fr.denominator
    i0 = max(0, int(round(t0 * fs)))
    i1 = min(st.n_samples, int(round(t1 * fs)))
    i1 = i0 + ((i1 - i0) // down) * down
    n_out = (i1 - i0) * up // down
    L = down * max(1, int(round(10 * fs / down)))          # ~10 s chunks
    P = down * int(np.ceil(0.1 * fs / down))               # 100 ms padding
    off = stream_offsets(st)
    groups = st.shank if st.shank is not None else np.zeros(st.nch, int)
    shanks = np.unique(groups[chans])
    if out_path.suffix.lower() == ".npy":
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                        shape=(n_out, len(chans)))
    else:
        out = np.empty((n_out, len(chans)), np.float32)
    o = 0
    for c0 in range(i0, i1, L):
        if cancelled is not None and cancelled():
            if isinstance(out, np.memmap):
                del out
                out_path.unlink(missing_ok=True)
            return None
        c1 = min(i1, c0 + L)
        a = c0 - (min(P, c0) // down) * down
        b = min(st.n_samples, c1 + P)
        raw = np.asarray(st.data[a:b])
        x = (raw[:, chans].astype(np.float32) - off[chans]) * st.bit_volts[chans]
        if car and st.is_probe:
            for s in shanks:
                ref = _median_ref(raw, np.where(groups == s)[0], off, st.bit_volts)
                x[:, groups[chans] == s] -= ref[:, None]
        y = signal.resample_poly(x, up, down, axis=0) if (up, down) != (1, 1) else x
        s = (c0 - a) * up // down
        m = min((c1 - c0) * up // down, n_out - o)
        out[o:o + m] = y[s:s + m]
        o += m
        if progress is not None:
            progress((c1 - i0) / max(1, i1 - i0))
    if isinstance(out, np.memmap):
        out.flush()
        del out
    else:
        import scipy.io as sio
        xpos = st.xpos if st.xpos is not None else np.zeros(st.nch)
        sio.savemat(out_path, {
            "data": out, "fs": float(fs_out), "units": "uV",
            "channel_names": np.array([st.ch_names[c] for c in chans], dtype=object),
            "shank": groups[chans].astype(float), "xpos": np.asarray(xpos)[chans].astype(float),
            "ypos": st.ypos[chans].astype(float) if st.ypos is not None else np.zeros(len(chans)),
            "t_start": float(i0 / fs)}, do_compression=False)
    return n_out


def probe_json(st, chans, name="Neuropixels"):
    """probeinterface-format description of the exported channels (column i of the data
    = device channel i), readable by Toothy / SpikeInterface."""
    chans = np.asarray(chans, int)
    shank = st.shank[chans] if st.shank is not None else np.zeros(len(chans), int)
    xpos = (st.xpos if st.xpos is not None else np.zeros(st.nch))[chans]
    x = shank * float(SHANK_PITCH_UM) + xpos
    y = st.ypos[chans]
    n = len(chans)
    return {
        "specification": "probeinterface",
        "version": "0.2.24",
        "probes": [{
            "ndim": 2, "si_units": "um",
            "annotations": {"name": name, "manufacturer": "IMEC"},
            "contact_annotations": {},
            "contact_positions": [[float(a), float(b)] for a, b in zip(x, y)],
            "contact_plane_axes": [[[1.0, 0.0], [0.0, 1.0]]] * n,
            "contact_shapes": ["square"] * n,
            "contact_shape_params": [{"width": 12.0}] * n,
            "device_channel_indices": list(range(n)),
            "contact_ids": [str(i) for i in range(n)],
            "shank_ids": [str(int(s)) for s in shank],
        }]}


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
FOCUS_COLOR = "#FFFFFF"
SPIKE_COLOR = "#FFE14D"
SEL_COLOR = "#FFFFFF"


def _mod_add(mods):
    """Shift or Ctrl/Cmd: add to the selection (over an already selected region: remove)."""
    return bool(mods & (QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier |
                        QtCore.Qt.MetaModifier))


def _mod_remove(mods):
    return False


def toggle_add(current, hit):
    """Ctrl/Shift-select: add the region, or remove it if it is already fully selected."""
    current, hit = set(current), set(hit)
    if hit and hit <= current:
        return current - hit
    return current | hit


def _mod_column(mods):
    return bool(mods & QtCore.Qt.AltModifier)


MAP_COL_STEP = 45.0      # probe map: drawing distance between electrode columns
MAP_SHANK_GAP = 70.0     # probe map: extra gap between shanks


class ElideCombo(QtWidgets.QComboBox):
    """Combo box for long names: the closed box shortens the text in the middle (so both the
    folder and the recording stay readable), the drop-down list is as wide as the longest
    entry, and every entry has its full name as tooltip."""

    def __init__(self, min_width=220, max_width=520):
        super().__init__()
        self.setMinimumWidth(min_width)
        self.setMaximumWidth(max_width)
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self.view().setTextElideMode(QtCore.Qt.ElideMiddle)
        self.model().rowsInserted.connect(self._fit_popup)
        self.model().rowsRemoved.connect(self._fit_popup)
        self.currentIndexChanged.connect(lambda *_: self.setToolTip(self.currentText()))

    def _fit_popup(self, *_):
        fm = self.view().fontMetrics()
        for i in range(self.count()):
            if not self.itemData(i, QtCore.Qt.ToolTipRole):
                self.setItemData(i, self.itemText(i), QtCore.Qt.ToolTipRole)
        widest = max((fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())),
                     default=0)
        screen = self.screen().availableGeometry().width() if self.screen() else 1600
        self.view().setMinimumWidth(min(widest + 40, int(screen * 0.9)))
        self.setToolTip(self.currentText())

    def paintEvent(self, e):
        p = QtWidgets.QStylePainter(self)
        opt = QtWidgets.QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QtWidgets.QStyle.CC_ComboBox, opt)
        r = self.style().subControlRect(QtWidgets.QStyle.CC_ComboBox, opt,
                                        QtWidgets.QStyle.SC_ComboBoxEditField, self)
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, QtCore.Qt.ElideMiddle,
                                                        r.width() - 4)
        p.drawControl(QtWidgets.QStyle.CE_ComboBoxLabel, opt)


class ToothyEventsPanel(QtWidgets.QWidget):
    """Table of the dentate spikes / ripples Toothy found; click to go there."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.res = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        row = QtWidgets.QHBoxLayout()
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["All", "DS1", "DS2", "DS (not classified)", "SWR"])
        self.kind.currentIndexChanged.connect(self._fill)
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.kind, 1)
        b_prev = QtWidgets.QPushButton("◀ Prev")
        b_next = QtWidgets.QPushButton("Next ▶")
        b_prev.clicked.connect(lambda: self._step(-1))
        b_next.clicked.connect(lambda: self._step(1))
        row.addWidget(b_prev)
        row.addWidget(b_next)
        v.addLayout(row)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Type", "Time (s)", "Shank", "Amp.", "Half-width (ms)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.itemSelectionChanged.connect(self._go)
        v.addWidget(self.table, 1)
        self.setMinimumWidth(300)

    def set_results(self, res):
        import npx_toothy
        self.res = res
        self.summary.setText("<b>Toothy results</b><br>" + "<br>".join(npx_toothy.summary(res))
                             + f"<br><span style='color:gray'>{res['folder']}</span>")
        self._fill()

    def _rows(self):
        if self.res is None:
            return []
        want = {0: None, 1: "DS1", 2: "DS2", 3: "DS", 4: "SWR"}[self.kind.currentIndex()]
        return [e for e in self.res["events"] if want is None or e["kind"] == want]

    def _fill(self):
        import npx_toothy
        evs = self._rows()
        self.table.blockSignals(True)
        self.table.setRowCount(len(evs))
        for i, e in enumerate(evs):
            vals = [e["kind"], f"{e['t']:.3f}", "" if e["shank"] is None else str(e["shank"]),
                    "" if not np.isfinite(e["amp"]) else f"{e['amp']:.0f}",
                    "" if not np.isfinite(e["half_width"]) else f"{e['half_width']:.1f}"]
            for j, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(val)
                if j == 0:
                    it.setForeground(QtGui.QColor(npx_toothy.TYPES[e["kind"]]["color"]))
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)
        self._evs = evs

    def _go(self):
        r = self.table.currentRow()
        if 0 <= r < len(getattr(self, "_evs", [])):
            self.win.goto_event(self._evs[r]["t"])

    def _step(self, d):
        evs = getattr(self, "_evs", [])
        if not evs:
            return
        r = self.table.currentRow()
        if r < 0:                                # start from the shown time
            tc = self.win.t0 + self.win.window / 2
            ts = np.array([e["t"] for e in evs])
            r = int(np.searchsorted(ts, tc)) - (1 if d > 0 else 0)
        r = int(np.clip(r + d, 0, len(evs) - 1))
        self.table.selectRow(r)


class TraceViewBox(pg.ViewBox):
    """Left-drag scrubs time (x) and channels (y); wheel zooms channels;
    Ctrl/Cmd + wheel changes the trace amplitude (gain); Shift + wheel changes the time
    window; click selects a channel."""
    sigPanTime = QtCore.Signal(float)
    sigZoomTime = QtCore.Signal(int)
    sigGain = QtCore.Signal(int)
    sigClicked = QtCore.Signal(object)

    def __init__(self):
        super().__init__(enableMenu=False)
        self.setMouseEnabled(x=False, y=True)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() not in (QtCore.Qt.LeftButton, QtCore.Qt.MiddleButton):
            ev.ignore()
            return
        ev.accept()
        p1 = self.mapSceneToView(ev.scenePos())
        p0 = self.mapSceneToView(ev.lastScenePos())
        dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
        if dy:
            self.translateBy(y=-dy)
        if dx:
            self.sigPanTime.emit(-dx)

    def wheelEvent(self, ev, axis=None):
        mods = ev.modifiers()
        if mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier | QtCore.Qt.ShiftModifier):
            if hasattr(ev, "angleDelta"):
                d = ev.angleDelta()
                delta = d.y() or d.x()           # Shift+wheel arrives as horizontal on some OSes
            else:
                delta = ev.delta()
            if delta == 0:
                ev.accept()
                return
            if mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
                self.sigGain.emit(1 if delta > 0 else -1)
            else:
                self.sigZoomTime.emit(1 if delta < 0 else -1)
            ev.accept()
            return
        super().wheelEvent(ev, axis=1)

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            self.sigClicked.emit(self.mapSceneToView(ev.scenePos()))
        else:
            ev.ignore()


class TracePanel:
    """One trace plot (all visible shanks stacked, or a single shank)."""

    def __init__(self):
        self.vb = TraceViewBox()
        self.plot = pg.PlotWidget(viewBox=self.vb)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setLabel("bottom", "time (s)")
        self.plot.getAxis("left").setWidth(110)
        self.image = pg.ImageItem()
        self.image.setColorMap(pg.colormap.get("CET-D1A"))
        self.raster = pg.ImageItem()
        self.plot.addItem(self.image)
        self.plot.addItem(self.raster)
        self.markers = pg.ScatterPlotItem(symbol="t", size=9, pen=None,
                                          brush=pg.mkBrush(SPIKE_COLOR))
        self.markers.setZValue(15)
        self.thr_line = pg.PlotCurveItem(pen=pg.mkPen(SPIKE_COLOR, width=1,
                                                      style=QtCore.Qt.DashLine))
        self.thr_line.setZValue(14)
        self.plot.addItem(self.markers)
        self.plot.addItem(self.thr_line)
        self.unit_marks = pg.ScatterPlotItem(symbol="o", size=7, pen=None)
        self.unit_marks.setZValue(16)
        self.plot.addItem(self.unit_marks)
        self.ttl = []
        self.labels = []
        self.rows = np.zeros(0, int)
        self.rc = None
        self.title = None

    def set_ttl(self, n):
        for rise, fall in self.ttl:
            self.plot.removeItem(rise)
            self.plot.removeItem(fall)
        self.ttl = []
        for k in range(n):
            col = TTL_COLORS[k % len(TTL_COLORS)]
            pair = (pg.PlotCurveItem(pen=pg.mkPen(col, width=1)),
                    pg.PlotCurveItem(pen=pg.mkPen(col, width=1, style=QtCore.Qt.DashLine)))
            for c in pair:
                c.setZValue(10)
                self.plot.addItem(c)
            self.ttl.append(pair)

    def row_of(self, y, sp):
        p = int(round(-y / sp))
        if 0 <= p < len(self.rows) and self.rows[p] >= 0:
            return p, int(self.rows[p])
        return None, None


class ProbeViewBox(pg.ViewBox):
    """Left-drag draws a selection rectangle; click toggles a site; right-drag scrolls."""
    sigRect = QtCore.Signal(object, object, object)      # rect, modifiers, start point
    sigPoint = QtCore.Signal(object, object, bool)       # point, modifiers, double-click

    def __init__(self):
        super().__init__(enableMenu=False)
        self.setMouseEnabled(x=False, y=True)
        self.band = QtWidgets.QGraphicsRectItem()
        self.band.setPen(pg.mkPen(SEL_COLOR, width=1, style=QtCore.Qt.DashLine))
        self.band.setBrush(pg.mkBrush(255, 255, 255, 30))
        self.band.setZValue(50)
        self.band.hide()
        self.addItem(self.band, ignoreBounds=True)
        self._start = None
        self.space_pan = False          # set while Space is held (Probe setup): drag = move

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() == QtCore.Qt.LeftButton and self.space_pan:
            ev.accept()
            p1 = self.mapSceneToView(ev.scenePos())
            p0 = self.mapSceneToView(ev.lastScenePos())
            self.translateBy(x=-(p1.x() - p0.x()), y=-(p1.y() - p0.y()))
            return
        if ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            pos = self.mapSceneToView(ev.scenePos())
            if ev.isStart():
                self._start = self.mapSceneToView(ev.buttonDownScenePos())
            if self._start is None:
                return
            rect = QtCore.QRectF(self._start, pos).normalized()
            self.band.setRect(rect)
            self.band.show()
            if ev.isFinish():
                self.band.hide()
                start, self._start = self._start, None
                self.sigRect.emit(rect, ev.modifiers(), start)
        elif ev.button() in (QtCore.Qt.RightButton, QtCore.Qt.MiddleButton):
            ev.accept()
            p1 = self.mapSceneToView(ev.scenePos())
            p0 = self.mapSceneToView(ev.lastScenePos())
            self.translateBy(y=-(p1.y() - p0.y()))
        else:
            ev.ignore()

    def wheelEvent(self, ev, axis=None):
        mods = ev.modifiers()
        horiz = bool(mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier))
        self.setMouseEnabled(x=horiz, y=not horiz)
        super().wheelEvent(ev, axis=0 if horiz else 1)
        self.setMouseEnabled(x=False, y=True)

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            self.sigPoint.emit(self.mapSceneToView(ev.scenePos()), ev.modifiers(),
                               bool(ev.double()))
        else:
            ev.ignore()


class SpacePan(QtCore.QObject):
    """While Space is held, left-drag moves the probe view (like in drawing programs).
    Installed on the application while a window is open; eats the Space key so it does
    not press the focused button."""

    def __init__(self, vb, widget):
        super().__init__(widget)
        self.vb, self.widget = vb, widget

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and \
                ev.key() == QtCore.Qt.Key_Space and self.widget.isActiveWindow():
            if not ev.isAutoRepeat():
                on = t == QtCore.QEvent.KeyPress
                self.vb.space_pan = on
                if on:
                    self.widget.setCursor(QtCore.Qt.OpenHandCursor)
                else:
                    self.widget.unsetCursor()
            return True
        return False


class ProbeMap(pg.PlotWidget):
    def __init__(self):
        vb = ProbeViewBox()
        super().__init__(viewBox=vb)
        self.pvb = vb
        self.setMenuEnabled(False)
        self.hideButtons()
        self.getAxis("bottom").setStyle(showValues=False)
        self.getAxis("left").setLabel("depth from tip (µm)")
        self.scatter = pg.ScatterPlotItem(size=5, pen=None)
        self.sel = pg.ScatterPlotItem(size=8, pen=pg.mkPen(SEL_COLOR, width=1.4), brush=None)
        self.hl = pg.ScatterPlotItem(size=13, pen=pg.mkPen(SPIKE_COLOR, width=2), brush=None)
        self.hover = pg.ScatterPlotItem(size=12, pen=pg.mkPen("w", width=1), brush=None)
        for it in (self.scatter, self.sel, self.hover, self.hl):
            self.addItem(it)
        self.labels = []
        self.st = None

    def set_stream(self, st, visible, colors=None, active=None):
        for t in self.labels:
            self.removeItem(t)
        self.labels = []
        self.st = st
        for it in (self.scatter, self.sel, self.hl, self.hover):
            it.setData([])
        if st is None or not st.is_probe:
            return
        # electrode column of every site (rank of its x position within its shank)
        xp = st.xpos if st.xpos is not None else (st.eidx % 2) * 32.0
        self.col = np.zeros(st.nch, int)
        for s in np.unique(st.shank):
            m = st.shank == s
            ux = np.unique(np.round(xp[m], 1))
            self.col[m] = np.searchsorted(ux, np.round(xp[m], 1))
        self.ncol = int(self.col.max()) + 1
        self.pitch = self.ncol * MAP_COL_STEP + MAP_SHANK_GAP
        x = self.xy(np.arange(st.nch))[0]
        brushes = []
        for c, s in enumerate(st.shank):
            col = QtGui.QColor(colors[c] if colors is not None
                               else SHANK_COLORS[s % len(SHANK_COLORS)])
            if s not in visible:
                col.setAlpha(50)
            if active is not None and not active[c]:
                col = QtGui.QColor(90, 90, 90, 90)      # not recorded / streamed
            brushes.append(pg.mkBrush(col))
        self.scatter.setData(x, st.ypos, brush=brushes)
        mid = (self.ncol - 1) * MAP_COL_STEP / 2
        for s in np.unique(st.shank):
            t = pg.TextItem(f"S{s}", color=SHANK_COLORS[s % len(SHANK_COLORS)], anchor=(0.5, 0))
            t.setPos(s * self.pitch + mid, st.ypos.min() - 20)
            self.addItem(t)
            self.labels.append(t)
        n_sh = int(np.unique(st.shank).max()) + 1
        self.setXRange(-MAP_COL_STEP, (n_sh - 1) * self.pitch + (self.ncol - 1) * MAP_COL_STEP
                       + MAP_COL_STEP, padding=0)
        self.setYRange(st.ypos.min() - 80, st.ypos.max() + 40, padding=0)

    def xy(self, ch):
        """Drawing position of sites: columns spread apart so each one is easy to hit.
        (Only for the map - exported probe files use the real positions.)"""
        st = self.st
        return st.shank[ch] * self.pitch + self.col[ch] * MAP_COL_STEP, st.ypos[ch]

    def column_of(self, pt):
        """(shank, column) of the electrode column nearest to a map point."""
        if self.st is None or not self.st.is_probe:
            return None
        x = self.xy(np.arange(self.st.nch))[0]
        i = int(np.argmin(np.abs(x - pt.x())))
        return int(self.st.shank[i]), int(self.col[i])

    def column_channels(self, shank, col, y0=-np.inf, y1=np.inf):
        st = self.st
        return np.where((st.shank == shank) & (self.col == col) &
                        (st.ypos >= y0) & (st.ypos <= y1))[0]

    def channels_in(self, rect):
        if self.st is None or not self.st.is_probe:
            return np.zeros(0, int)
        x, y = self.xy(np.arange(self.st.nch))
        return np.where((x >= rect.left()) & (x <= rect.right()) &
                        (y >= rect.top()) & (y <= rect.bottom()))[0]

    def nearest(self, pt, max_um=25):
        if self.st is None or not self.st.is_probe:
            return None
        x, y = self.xy(np.arange(self.st.nch))
        d = np.hypot(x - pt.x(), y - pt.y())
        i = int(np.argmin(d))
        return i if d[i] <= max_um else None

    def show_selection(self, chans):
        if self.st is None or not self.st.is_probe or len(chans) == 0:
            self.sel.setData([])
            return
        x, y = self.xy(np.asarray(sorted(chans)))
        self.sel.setData(x, y)

    def show_focus(self, ch):
        if self.st is None or not self.st.is_probe or ch is None:
            self.hl.setData([])
        else:
            x, y = self.xy(np.array([ch]))
            self.hl.setData(x, y)

    def highlight(self, ch):
        if self.st is None or not self.st.is_probe or ch is None:
            self.hover.setData([])
        else:
            x, y = self.xy(np.array([ch]))
            self.hover.setData(x, y)


class SpikePanel(QtWidgets.QWidget):
    """Threshold spike detection on the clicked channel."""
    params_changed = QtCore.Signal()
    run_whole = QtCore.Signal()
    export_csv = QtCore.Signal()
    closed = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(300)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        top = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel("<b>Click a trace to detect spikes</b>")
        self.title.setWordWrap(True)
        top.addWidget(self.title, 1)
        b_close = QtWidgets.QToolButton(text="✕")
        b_close.setToolTip("Close spike detection (Esc)")
        b_close.clicked.connect(self.closed.emit)
        top.addWidget(b_close)
        v.addLayout(top)

        form = QtWidgets.QFormLayout()
        self.k_spin = QtWidgets.QDoubleSpinBox(decimals=1, minimum=1.0, maximum=50.0,
                                               singleStep=0.5, value=4.5, suffix=" × noise SD")
        self.k_spin.setKeyboardTracking(False)
        self.pol_combo = QtWidgets.QComboBox()
        self.pol_combo.addItems(["Negative", "Positive", "Both"])
        self.dead_spin = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20.0,
                                                  singleStep=0.25, value=1.0, suffix=" ms")
        self.dead_spin.setKeyboardTracking(False)
        self.scope_combo = QtWidgets.QComboBox()
        self.scope_combo.addItems(["Visible window", "Whole recording"])
        self.marks_check = QtWidgets.QCheckBox("Mark spikes on the trace")
        self.marks_check.setChecked(True)
        form.addRow("Threshold", self.k_spin)
        form.addRow("Polarity", self.pol_combo)
        form.addRow("Dead time", self.dead_spin)
        form.addRow("Range", self.scope_combo)
        form.addRow(self.marks_check)
        v.addLayout(form)
        for w in (self.k_spin, self.dead_spin):
            w.valueChanged.connect(lambda *_: self.params_changed.emit())
        for w in (self.pol_combo, self.scope_combo):
            w.currentIndexChanged.connect(lambda *_: self.params_changed.emit())
        self.marks_check.toggled.connect(lambda *_: self.params_changed.emit())

        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Run on whole recording")
        self.run_btn.clicked.connect(self.run_whole.emit)
        self.csv_btn = QtWidgets.QPushButton("Export spike times…")
        self.csv_btn.clicked.connect(self.export_csv.emit)
        row.addWidget(self.run_btn)
        row.addWidget(self.csv_btn)
        v.addLayout(row)
        self.progress = QtWidgets.QProgressBar(maximum=1000, textVisible=False)
        self.progress.setMaximumHeight(8)
        self.progress.hide()
        v.addWidget(self.progress)
        self.stats = QtWidgets.QLabel("")
        self.stats.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.stats.setWordWrap(True)
        v.addWidget(self.stats)

        self.wave_plot = pg.PlotWidget()
        self.wave_plot.setMenuEnabled(False)
        self.wave_plot.setLabel("bottom", "time (ms)")
        self.wave_plot.setLabel("left", "µV")
        self.wave_plot.setTitle("Waveforms (AP band)", size="9pt")
        self.wave_plot.setMinimumHeight(180)
        self.wave_all = pg.PlotCurveItem(pen=pg.mkPen(120, 120, 120, 70), connect="finite")
        self.wave_mean = pg.PlotCurveItem(pen=pg.mkPen(SPIKE_COLOR, width=2.5))
        self.thr_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("w", style=QtCore.Qt.DashLine))
        for it in (self.wave_all, self.wave_mean, self.thr_line):
            self.wave_plot.addItem(it)
        v.addWidget(self.wave_plot, 3)

        self.isi_plot = pg.PlotWidget()
        self.isi_plot.setMenuEnabled(False)
        self.isi_plot.setLabel("bottom", "inter-spike interval (ms)")
        self.isi_plot.setTitle("ISI histogram", size="9pt")
        self.isi_plot.setMinimumHeight(120)
        self.isi_bars = pg.BarGraphItem(x0=[], x1=[], height=[], brush=SPIKE_COLOR, pen=None)
        self.isi_plot.addItem(self.isi_bars)
        self.isi_plot.addItem(pg.InfiniteLine(pos=2.0, angle=90,
                                              pen=pg.mkPen("r", style=QtCore.Qt.DotLine)))
        v.addWidget(self.isi_plot, 2)

    def params(self):
        return dict(k_sd=self.k_spin.value(),
                    polarity=["neg", "pos", "both"][self.pol_combo.currentIndex()],
                    dead_ms=self.dead_spin.value())

    @property
    def whole(self):
        return self.scope_combo.currentIndex() == 1

    def show_result(self, st, r):
        if r is None:
            self.stats.setText("")
            self.wave_all.setData([], [])
            self.wave_mean.setData([], [])
            self.isi_bars.setOpts(x0=[], x1=[], height=[])
            return
        n = len(r["times"])
        dur = max(r["t1"] - r["t0"], 1e-9)
        isi = np.diff(r["times"]) * 1000.0
        viol = 100.0 * np.mean(isi < 2.0) if len(isi) else 0.0
        amp = np.median(r["amps"]) if n else float("nan")
        self.stats.setText(
            f"<b>{n}</b> spikes in {dur:.2f} s  →  <b>{n / dur:.2f} Hz</b><br>"
            f"noise SD {r['sd']:.1f} µV · threshold {r['thr']:.1f} µV<br>"
            f"median peak {amp:.1f} µV · ISI &lt; 2 ms: {viol:.1f} %"
            + ("" if r.get("whole") else "<br><i>visible window only</i>"))
        w, tw = r["waves"], r["wave_t"]
        if len(w):
            xs = np.tile(np.append(tw, np.nan), len(w))
            ys = np.concatenate([w, np.full((len(w), 1), np.nan, np.float32)], axis=1).ravel()
            self.wave_all.setData(xs, ys, connect="finite")
            self.wave_mean.setData(tw, w.mean(axis=0))
        else:
            self.wave_all.setData([], [])
            self.wave_mean.setData([], [])
        self.thr_line.setValue(-r["thr"] if r["polarity"] != "pos" else r["thr"])
        if len(isi):
            h, e = np.histogram(isi, bins=np.arange(0, 101, 1.0))
            self.isi_bars.setOpts(x0=e[:-1], x1=e[1:], height=h)
        else:
            self.isi_bars.setOpts(x0=[], x1=[], height=[])


def pick_folders(parent, title):
    """Folder dialog in which several folders can be selected (Ctrl/Cmd- or Shift-click)."""
    dlg = QtWidgets.QFileDialog(parent, title)
    dlg.setFileMode(QtWidgets.QFileDialog.Directory)
    dlg.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)
    dlg.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)
    last = getattr(parent, "settings", None)
    if last is not None and last.value("last_dir"):
        dlg.setDirectory(last.value("last_dir"))
    for view in dlg.findChildren(QtWidgets.QAbstractItemView):
        if isinstance(view.model(), QtWidgets.QFileSystemModel):
            view.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
    if dlg.exec() != QtWidgets.QDialog.Accepted:
        return []
    paths = [p for p in dlg.selectedFiles() if Path(p).is_dir()]
    if last is not None and paths:
        last.setValue("last_dir", str(Path(paths[0]).parent))
    return paths


def app_data_dir():
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "NeuropixelsViewer"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "NeuropixelsViewer"
    return Path.home() / ".local" / "share" / "NeuropixelsViewer"


def toothy_command(settings):
    """Command that starts Toothy: the Toothy add-on, a user-chosen Python/toothy
    executable, or 'toothy' on the PATH. None if not found."""
    custom = settings.value("toothy_command", "") or ""
    if custom and Path(custom).exists():
        return [custom, "-m", "toothy"] if "python" in Path(custom).name.lower() else [custom]
    base = app_data_dir() / "toothy" / "python"
    for c in ([base / "pythonw.exe", base / "python.exe"] if sys.platform == "win32"
              else [base / "bin" / "python3"]):
        if c.exists():
            return [str(c), "-m", "toothy"]
    exe = shutil.which("toothy")
    return [exe] if exe else None


def launch_toothy(settings, data_file, probe_file):
    """Start Toothy with its default folders pointing at the export and the exported
    probe as preferred probe (Toothy keeps these in toothy_paths.txt in its working folder)."""
    cmd = toothy_command(settings)
    if cmd is None:
        return False
    work = app_data_dir() / "toothy_work"
    work.mkdir(parents=True, exist_ok=True)
    paths_file = work / "toothy_paths.txt"
    param = ""
    if paths_file.exists():
        for line in paths_file.read_text().splitlines():
            if line.split("=")[0].strip() == "PARAMETER_FILE" and "=" in line:
                param = line.split("=", 1)[1].strip()
    folder = Path(data_file).resolve().parent
    paths_file.write_text(f"INPUT_DATA_DIR = {folder}\nPROBE_CONFIG_DIR = {folder}\n"
                          f"PREFERRED_PROBE_CONFIG = {Path(probe_file).resolve()}\n"
                          f"PARAMETER_FILE = {param}\n")
    log = open(work / "toothy_log.txt", "w")
    kw = dict(cwd=str(work), stdout=log, stderr=subprocess.STDOUT, close_fds=True)
    if sys.platform == "win32":
        kw["creationflags"] = 0x00000008 | 0x00000200      # DETACHED_PROCESS | NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    subprocess.Popen(cmd, **kw)
    return True


class ToothyDialog(QtWidgets.QDialog):
    """Options for exporting the selected channels for Toothy."""

    def __init__(self, parent, st, chans, t0, win, default_dir, default_name):
        super().__init__(parent)
        self.setWindowTitle("Export selected channels for Toothy")
        self.st, self.chans = st, np.asarray(chans, int)
        v = QtWidgets.QVBoxLayout(self)
        sh = sorted(set(int(s) for s in st.shank[self.chans]))
        depth = st.ypos[self.chans]
        v.addWidget(QtWidgets.QLabel(
            f"<b>{len(self.chans)} channels</b> on shank{'s' if len(sh) > 1 else ''} "
            f"{', '.join(map(str, sh))}, depth {depth.min():.0f}–{depth.max():.0f} µm<br>"
            f"from {st.name} ({st.fs:g} Hz)"))
        form = QtWidgets.QFormLayout()
        self.range_combo = QtWidgets.QComboBox()
        self.range_combo.addItems([f"Whole recording (0 – {st.duration:.1f} s)",
                                   f"Visible window ({t0:.2f} – {t0 + win:.2f} s)",
                                   "Custom"])
        self.from_spin = QtWidgets.QDoubleSpinBox(decimals=2, maximum=st.duration, suffix=" s")
        self.to_spin = QtWidgets.QDoubleSpinBox(decimals=2, maximum=st.duration, suffix=" s",
                                                value=st.duration)
        rng = QtWidgets.QHBoxLayout()
        rng.addWidget(self.from_spin)
        rng.addWidget(QtWidgets.QLabel("to"))
        rng.addWidget(self.to_spin)
        self._t0, self._win = t0, win
        self.fs_combo = QtWidgets.QComboBox()
        rates = [r for r in (1000.0, 1250.0, 2500.0) if r <= st.fs]
        self.rates = rates or [st.fs]
        self.fs_combo.addItems([f"{r:g} Hz" + ("  (Toothy default)" if r == 1000 else "")
                                for r in self.rates])
        self.car_check = QtWidgets.QCheckBox("Subtract shank median (CAR)")
        self.car_check.setToolTip("Usually leave off for LFP / CSD analysis: the median of a "
                                  "shank also contains real laminar signal.")
        self.path_edit = QtWidgets.QLineEdit(str(Path(default_dir) / f"{default_name}_toothy.mat"))
        b_browse = QtWidgets.QPushButton("Browse…")
        b_browse.clicked.connect(self._browse)
        prow = QtWidgets.QHBoxLayout()
        prow.addWidget(self.path_edit, 1)
        prow.addWidget(b_browse)
        form.addRow("Time range", self.range_combo)
        form.addRow("", rng)
        form.addRow("Sampling rate", self.fs_combo)
        form.addRow("", self.car_check)
        form.addRow("Save as", prow)
        self.settings = parent.settings
        self.open_check = QtWidgets.QCheckBox("Open in Toothy after exporting")
        self.locate_btn = QtWidgets.QPushButton("Locate Toothy…")
        self.locate_btn.setToolTip("Choose the python executable of an environment where Toothy "
                                   "is installed (or the 'toothy' program itself).")
        self.locate_btn.clicked.connect(self._locate)
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.open_check, 1)
        trow.addWidget(self.locate_btn)
        form.addRow("", trow)
        self._refresh_toothy()
        v.addLayout(form)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        for w in (self.range_combo, self.fs_combo):
            w.currentIndexChanged.connect(self._update)
        for w in (self.from_spin, self.to_spin):
            w.valueChanged.connect(self._update)
        self._update()

    def _refresh_toothy(self):
        cmd = toothy_command(self.settings)
        self.open_check.setEnabled(cmd is not None)
        self.open_check.setChecked(cmd is not None)
        self.open_check.setText("Open in Toothy after exporting" if cmd else
                                "Open in Toothy (not installed: install the Toothy add-on "
                                "or Locate…)")

    def _locate(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Python (or toothy) program of your Toothy installation")
        if fn:
            self.settings.setValue("toothy_command", fn)
            self._refresh_toothy()

    def _browse(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save for Toothy", self.path_edit.text(),
            "MATLAB file (*.mat);;NumPy array (*.npy)")
        if fn:
            self.path_edit.setText(fn)
            self._update()

    def time_range(self):
        i = self.range_combo.currentIndex()
        if i == 0:
            return 0.0, self.st.duration
        if i == 1:
            return self._t0, min(self.st.duration, self._t0 + self._win)
        return self.from_spin.value(), self.to_spin.value()

    @property
    def fs_out(self):
        return self.rates[self.fs_combo.currentIndex()]

    def _update(self, *_):
        custom = self.range_combo.currentIndex() == 2
        self.from_spin.setEnabled(custom)
        self.to_spin.setEnabled(custom)
        t0, t1 = self.time_range()
        size = max(0.0, t1 - t0) * self.fs_out * len(self.chans) * 4
        p = Path(self.path_edit.text())
        txt = f"File size ≈ {size / 1e6:.0f} MB. "
        if size > MAT_LIMIT_BYTES and p.suffix.lower() == ".mat":
            self.path_edit.setText(str(p.with_suffix(".npy")))
            p = p.with_suffix(".npy")
        if p.suffix.lower() == ".npy":
            txt += ("Saved as a NumPy array (too large for a .mat file); Toothy will ask for "
                    f"the sampling rate ({self.fs_out:g} Hz) and units (uV). ")
        else:
            txt += "Toothy reads the sampling rate and units from the .mat file. "
        txt += "A matching probe file (_probe.json) is written next to it."
        self.note.setText(txt)

    def accept(self):
        t0, t1 = self.time_range()
        if t1 - t0 <= 0.01:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "The time range is empty.")
            return
        super().accept()


class MainWindow(QtWidgets.QMainWindow):
    ttl_scanned = QtCore.Signal(object, object)
    spikes_done = QtCore.Signal(object, object)
    spikes_progress = QtCore.Signal(object, float)
    export_progress = QtCore.Signal(float)
    export_done = QtCore.Signal(object, object)
    live_ready = QtCore.Signal(object, object)
    live_found = QtCore.Signal(object, object)
    allspk_progress = QtCore.Signal(float)
    allspk_done = QtCore.Signal(object, object)
    live_stepped = QtCore.Signal(object)

    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1500, 900)
        self.setAcceptDrops(True)
        self.rec, self.st = None, None
        self.t0, self.spacing = 0.0, 100.0
        self.heat_lim = None
        self.needs_autoscale = True
        self._visible = set()
        self.panels = []
        self.selection = set()
        self.focus_ch = None
        self.spike_res = None
        self._spike_job = 0
        self.engine = BlockEngine()
        self.engine.ready.connect(self._block_ready)
        self.scan_pool = ThreadPoolExecutor(1)
        self.spike_pool = ThreadPoolExecutor(1)
        self.export_pool = ThreadPoolExecutor(1)
        self.ttl_scanned.connect(self._ttl_scanned)
        self.spikes_done.connect(self._spikes_done)
        self.spikes_progress.connect(self._spikes_progress)
        self.recordings = []
        self._pending_scans = 0
        self._build_ui()
        self.redraw_timer = QtCore.QTimer(self, singleShot=True, interval=30)
        self.redraw_timer.timeout.connect(lambda: self.render())
        self.spike_timer = QtCore.QTimer(self, singleShot=True, interval=200)
        self.spike_timer.timeout.connect(self._run_spikes_window)
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.play_timer.timeout.connect(self._play_tick)
        self.play_clock = QtCore.QElapsedTimer()
        self.all_spk = {}
        self.allspk_progress.connect(self._allspk_progress)
        self.allspk_done.connect(self._allspk_done)
        self.live = None
        self._live_busy = False
        self._live_seen = (0, 0)
        self._live_last = dict(offsets=0.0, status=0.0)
        self.live_pool = ThreadPoolExecutor(1)
        self.disc_pool = ThreadPoolExecutor(1)
        self.live_ready.connect(self._live_ready)
        self.live_found.connect(self._live_found)
        self.live_stepped.connect(self._live_stepped)
        self.live_timer = QtCore.QTimer(self, interval=40)
        self.live_timer.timeout.connect(self._live_tick)
        if path:
            QtCore.QTimer.singleShot(0, lambda: self.open_path(path))

    # ---------------- UI ----------------
    def _build_ui(self):
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        v = QtWidgets.QVBoxLayout(cw)
        v.setContentsMargins(8, 8, 8, 4)

        bar = QtWidgets.QHBoxLayout()
        b_open = QtWidgets.QPushButton("Open…")
        open_menu = QtWidgets.QMenu(b_open)
        open_menu.addAction("Open folder…  (Ctrl+O)", self.choose_folder)
        open_menu.addAction("Open several folders…", lambda: self.choose_folders(add=False))
        open_menu.addAction("Add folders to the list…  (Ctrl+Shift+O)",
                            lambda: self.choose_folders(add=True))
        open_menu.addSeparator()
        open_menu.addAction("Clear the list", self.clear_recordings)
        b_open.setMenu(open_menu)
        self.rec_combo = ElideCombo(260, 560)
        self.rec_combo.currentIndexChanged.connect(self._rec_changed)
        self.stream_combo = ElideCombo(150, 300)
        self.stream_combo.currentIndexChanged.connect(self._stream_changed)
        self.filter_combo = QtWidgets.QComboBox()
        self.filter_combo.addItems(list(FILTERS))
        self.filter_combo.setCurrentIndex(1)
        self.filter_combo.currentIndexChanged.connect(self._mode_changed)
        self.car_check = QtWidgets.QComboBox()
        for key, label in REF_MODES.items():
            self.car_check.addItem(label, key)
        saved_ref = self.settings_early().value("reference", "shank")
        self.car_check.setCurrentIndex(max(0, list(REF_MODES).index(saved_ref)
                                           if saved_ref in REF_MODES else 1))
        self.car_check.setToolTip("Reference subtracted in the display (and spike detection):\n"
                                  "median per shank, or global demux = median of the channels "
                                  "digitised at the same moment (like SpikeGLX/CatGT).")
        self.car_check.currentIndexChanged.connect(
            lambda *_: (self.settings.setValue("reference", self.car_mode or "off"),
                        self._mode_changed()))
        self.order_combo = QtWidgets.QComboBox()
        self.order_combo.addItems(["By shank & depth", "Recorded order"])
        self.order_combo.currentIndexChanged.connect(self._layout_changed)
        self.settings_early()
        saved = self.settings.value("shank_colors", None)
        if isinstance(saved, (list, tuple)):
            for i, c in enumerate(saved[:len(SHANK_COLORS)]):
                if QtGui.QColor(str(c)).isValid():
                    SHANK_COLORS[i] = str(c)
        self.reverse_check = QtWidgets.QCheckBox("Tip on top")
        self.reverse_check.setToolTip("Reverse depth order: probe tip at the top, "
                                      "top of the shank at the bottom")
        self.reverse_check.setChecked(self.settings.value("tip_on_top", False, type=bool))
        self.reverse_check.toggled.connect(
            lambda on: (self.settings.setValue("tip_on_top", on), self._layout_changed()))
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(["Traces", "Heatmap"])
        self.view_combo.currentIndexChanged.connect(self._mode_changed)
        self.spacing_spin = QtWidgets.QDoubleSpinBox(decimals=3, minimum=1e-4, maximum=1e7)
        self.spacing_spin.setKeyboardTracking(False)
        self.spacing_spin.valueChanged.connect(self._spacing_changed)
        b_auto = QtWidgets.QPushButton("Auto")
        b_auto.setToolTip("Auto-scale trace spacing / colour range")
        b_auto.clicked.connect(self._autoscale)
        self.gain = 1.0
        self.gain_spin = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.02, maximum=500.0,
                                                  value=1.0, prefix="×", singleStep=0.25)
        self.gain_spin.setToolTip("Trace amplitude (Ctrl/Cmd + mouse wheel on the traces).\n"
                                  "Changes the height of every trace without moving them; "
                                  "Auto resets it to ×1.")
        self.gain_spin.setKeyboardTracking(False)
        self.gain_spin.valueChanged.connect(self._gain_changed)
        self.ttl_check = QtWidgets.QCheckBox("TTL")
        self.ttl_check.setChecked(True)
        self.ttl_check.toggled.connect(self.schedule)
        b_recp = QtWidgets.QPushButton("● Recording")
        b_recp.setToolTip("Control Open Ephys: stream, record, file names, electrodes")
        b_recp.setStyleSheet("QPushButton { color: #E0405A; font-weight: bold; }")
        b_recp.clicked.connect(self.toggle_recorder)
        self.recp_btn = b_recp
        self.live_btn = QtWidgets.QToolButton(text="◉ Live", checkable=True)
        self.live_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.live_btn.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        self.live_btn.setToolTip("Live traces from the running Open Ephys (needs the "
                                 "'ZMQ Interface' plugin in its signal chain)")
        self.live_btn.setStyleSheet("QToolButton { color: #7FD08A; font-weight: bold; "
                                    "padding: 3px 6px; }")
        live_menu = QtWidgets.QMenu(self.live_btn)
        live_menu.addAction("Reconnect (find the ZMQ Interfaces again)", self.live_reconnect)
        live_menu.addAction("Set up the ZMQ Interfaces in Open Ephys (one per probe + ADC)",
                            self.live_setup_zmq)
        live_menu.addAction("Live settings (ports, ADC)…", self.live_settings)
        live_menu.addAction("Probe map from a recording…", self.live_geometry_from_file)
        live_menu.addAction("How to set up Open Ephys for live view…", self.live_help)
        self.live_btn.setMenu(live_menu)
        self.live_btn.toggled.connect(self.toggle_live)
        b_sort = QtWidgets.QPushButton("Prepare for sorting…")
        b_sort.setToolTip("Concatenate + preprocess recordings for Kilosort4 (Google Colab)")
        b_sort.clicked.connect(self._prepare_sorting)
        self.sort_btn = b_sort
        for w in [b_open, QtWidgets.QLabel("Recording"), self.rec_combo,
                  QtWidgets.QLabel("Stream"), self.stream_combo, self._sep(),
                  self.filter_combo, self.car_check, self._sep(), self.order_combo,
                  self.reverse_check, self.view_combo, self._sep(), QtWidgets.QLabel("Spacing"),
                  self.spacing_spin, QtWidgets.QLabel("Gain"), self.gain_spin, b_auto,
                  self._sep(), self.ttl_check, self._sep(),
                  b_recp, self.live_btn, b_sort]:
            bar.addWidget(w)
        bar.addStretch(1)
        v.addLayout(bar)

        bar2 = QtWidgets.QHBoxLayout()
        self.shank_box = QtWidgets.QHBoxLayout()
        bar2.addLayout(self.shank_box)
        self.split_check = QtWidgets.QCheckBox("Side by side")
        self.split_check.setToolTip("One panel per shank, next to each other.\n"
                                    "Keys 1-8 show a single shank, 0 shows all.")
        self.split_check.setChecked(self.settings.value("side_by_side", False, type=bool))
        self.split_check.toggled.connect(
            lambda on: (self.settings.setValue("side_by_side", on), self._layout_changed()))
        bar2.addSpacing(10)
        bar2.addWidget(self.split_check)
        self.probes_check = QtWidgets.QCheckBox("Probes side by side")
        self.probes_check.setToolTip("Show every probe of this recording (e.g. ProbeA and "
                                     "ProbeB) next to each other, on the same time axis")
        self.probes_check.setChecked(self.settings.value("probes_side_by_side", False, type=bool))
        self.probes_check.toggled.connect(
            lambda on: (self.settings.setValue("probes_side_by_side", on), self._layout_changed()))
        self.probes_check.hide()
        bar2.addWidget(self.probes_check)
        bar2.addSpacing(20)
        self.analog_btn = QtWidgets.QPushButton("Analog → TTL…")
        self.analog_btn.setToolTip("Find TTL edges on analog inputs (photodiode, triggers on the "
                                   "OneBox/NIDQ ADC) and mark them on the traces")
        self.analog_btn.clicked.connect(self.analog_to_ttl)
        bar2.addWidget(self.analog_btn)
        self.allspk_btn = QtWidgets.QPushButton("Detect spikes (all channels)…")
        self.allspk_btn.setToolTip("Threshold spike detection on every channel (same method as "
                                   "clicking a trace), with the same spike on neighbouring "
                                   "sites counted once")
        self.allspk_btn.clicked.connect(self.detect_all_spikes)
        bar2.addWidget(self.allspk_btn)
        self.spk_only = QtWidgets.QPushButton("Show spikes", checkable=True)
        self.spk_only.setToolTip("Show only the detected spikes (one tick per spike, per "
                                 "channel) instead of the traces")
        self.spk_only.toggled.connect(self._spk_only_toggled)
        self.spk_only.setEnabled(False)
        spk_menu = QtWidgets.QMenu(self)
        spk_menu.addAction("Save detected spikes…", self._save_all_spikes)
        spk_menu.addAction("Forget detected spikes", self._forget_all_spikes)
        self.spk_only.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.spk_only.customContextMenuRequested.connect(
            lambda pos: spk_menu.exec(self.spk_only.mapToGlobal(pos)))
        bar2.addWidget(self.spk_only)
        import npx_toothy
        self.toothy_res = {}                  # (recording, stream) -> Toothy results
        self.toothy_show = {k: True for k in npx_toothy.TYPES}
        self.toothy_show["channels"] = True
        self.toothy_btn2 = QtWidgets.QToolButton(text="Toothy results")
        self.toothy_btn2.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.toothy_btn2.setToolTip("Import what Toothy found (dentate spikes DS1/DS2, ripples, "
                                    "event channels) and mark it on the traces")
        self.toothy_menu = QtWidgets.QMenu(self.toothy_btn2)
        self.toothy_menu.aboutToShow.connect(self._fill_toothy_menu)
        self.toothy_btn2.setMenu(self.toothy_menu)
        bar2.addWidget(self.toothy_btn2)
        self.toothy_legend = QtWidgets.QLabel("")
        self.toothy_legend.setTextFormat(QtCore.Qt.RichText)
        bar2.addWidget(self.toothy_legend)
        self.toothy_dock = None
        self.ttl_legend = QtWidgets.QLabel()
        bar2.addWidget(self.ttl_legend)
        bar2.addStretch(1)
        help_btn = QtWidgets.QToolButton(text="Help")
        help_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        hm = QtWidgets.QMenu(help_btn)
        hm.addAction(f"About {APP_NAME}…", self.show_about)
        hm.addAction("Live view with Open Ephys…", self.live_help)
        hm.addAction("Documentation (web)…",
                     lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(APP_URL)))
        help_btn.setMenu(hm)
        bar2.addWidget(help_btn)
        v.addLayout(bar2)
        self.shank_checks = []

        self.split = QtWidgets.QSplitter()
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.probe = ProbeMap()
        self.probe.pvb.sigRect.connect(self._probe_rect)
        self.probe.pvb.sigPoint.connect(self._probe_point)
        lv.addWidget(self.probe, 1)
        self.sel_label = QtWidgets.QLabel("Drag on the probe to select channels")
        self.sel_label.setWordWrap(True)
        self.sel_label.setStyleSheet("color: gray; font-size: 11px")
        lv.addWidget(self.sel_label)
        srow = QtWidgets.QHBoxLayout()
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.clicked.connect(lambda: self._set_selection(set()))
        self.toothy_btn = QtWidgets.QPushButton("Send to Toothy…")
        self.toothy_btn.setToolTip("Export the selected channels as LFP for Toothy and open them "
                                   "in Toothy")
        self.toothy_btn.clicked.connect(self.export_toothy)
        self.color_btn = QtWidgets.QPushButton("Colour…")
        self.color_btn.setToolTip("Colour of the selected electrodes or of a shank")
        self.color_menu = QtWidgets.QMenu(self.color_btn)
        self.color_menu.aboutToShow.connect(self._fill_color_menu)
        self.color_btn.setMenu(self.color_menu)
        self.pick_btn = QtWidgets.QPushButton("Save for recording")
        self.pick_btn.setToolTip("Remember the selected electrodes as a pick for the probe "
                                 "recording (one pick per shank; a new pick of a shank "
                                 "replaces the old one).\nApply the picks later in Probe "
                                 "setup ▸ Picked in the viewer.")
        self.pick_btn.clicked.connect(self.save_pick)
        srow.addWidget(self.clear_btn)
        srow.addWidget(self.color_btn)
        srow.addWidget(self.toothy_btn, 1)
        srow2 = QtWidgets.QHBoxLayout()
        srow2.addWidget(self.pick_btn, 1)
        lv.addLayout(srow)
        lv.addLayout(srow2)
        self.left = left
        self.panel_split = QtWidgets.QSplitter()
        self.panel_split.setChildrenCollapsible(False)
        self.split.addWidget(left)
        self.split.addWidget(self.panel_split)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([190, 1310])
        v.addWidget(self.split, 1)
        self._update_selection_ui()

        self.spike_panel = SpikePanel()
        self.spike_panel.params_changed.connect(self._spike_params_changed)
        self.spike_panel.run_whole.connect(self._run_spikes_whole)
        self.spike_panel.export_csv.connect(self._export_spikes)
        self.spike_panel.closed.connect(lambda: self.set_focus(None))
        self.spike_dock = QtWidgets.QDockWidget("Spike detection", self)
        self.spike_dock.setWidget(self.spike_panel)
        self.spike_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable |
                                    QtWidgets.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.spike_dock)
        self.spike_dock.hide()
        import npx_sorting
        self.curation = npx_sorting.CurationPanel(self)
        self.curation.selection_changed.connect(self._units_changed)
        self.curation.edited.connect(self._units_changed)
        self.curation.goto_time.connect(self._goto_spike)
        self.units_dock = QtWidgets.QDockWidget("Units (curation)", self)
        self.units_dock.setWidget(self.curation)
        self.units_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable |
                                    QtWidgets.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.units_dock)
        self.units_dock.hide()
        self.sorting = None
        self._unit_ch = None

        nav = QtWidgets.QHBoxLayout()
        for txt, fn in [("⏮", lambda: self.goto(0)), ("◀◀", lambda: self.step(-1.0)),
                        ("◀", lambda: self.step(-0.5)), ("▶", lambda: self.step(0.5)),
                        ("▶▶", lambda: self.step(1.0)),
                        ("⏭", lambda: self.goto(1e12))]:
            b = QtWidgets.QPushButton(txt, maximumWidth=44)
            b.clicked.connect(fn)
            nav.addWidget(b)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, maximum=10000)
        self.slider.valueChanged.connect(self._slider_moved)
        nav.addWidget(self.slider, 1)
        nav.addWidget(QtWidgets.QLabel("Start (s)"))
        self.start_spin = QtWidgets.QDoubleSpinBox(decimals=3, maximum=1e9, singleStep=0.1)
        self.start_spin.setKeyboardTracking(False)
        self.start_spin.valueChanged.connect(lambda val: self.goto(val))
        nav.addWidget(self.start_spin)
        nav.addWidget(QtWidgets.QLabel("Window"))
        self.win_combo = QtWidgets.QComboBox()
        self.win_combo.addItems([f"{w:g} s" for w in WINDOWS_S])
        self.win_combo.setCurrentIndex(WINDOWS_S.index(1.0))
        self._win_prev = self.window
        self.win_combo.currentIndexChanged.connect(self._window_changed)
        nav.addWidget(self.win_combo)
        self.play_btn = QtWidgets.QPushButton("Play", checkable=True)
        self.play_btn.toggled.connect(self._toggle_play)
        nav.addWidget(self.play_btn)
        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItems([f"{s:g}x" for s in SPEEDS])
        self.speed_combo.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_combo.setToolTip("Playback speed (1x = real time)")
        nav.addWidget(self.speed_combo)
        self.live_pause = QtWidgets.QPushButton("❚❚ Pause live", checkable=True)
        self.live_pause.setToolTip("Freeze the live view (Space). While paused you can scroll "
                                   f"back through the last ~{int(PROBE_LIVE_S)} s.")
        self.live_pause.toggled.connect(self._live_pause_toggled)
        self.live_pause.hide()
        nav.addWidget(self.live_pause)
        b_png = QtWidgets.QPushButton("Save PNG")
        b_png.clicked.connect(self.save_png)
        nav.addWidget(b_png)
        v.addLayout(nav)

        self.status = QtWidgets.QLabel("Open an Open Ephys or SpikeGLX recording folder "
                                       "(or drag it onto the window).")
        self.info = QtWidgets.QLabel()
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.info)

        sc = QtGui.QShortcut
        sc(QtGui.QKeySequence.Open, self, self.choose_folder)
        sc(QtGui.QKeySequence("Ctrl+Shift+O"), self, lambda: self.choose_folders(add=True))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Right), self, lambda: self.step(1.0))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Left), self, lambda: self.step(-1.0))
        sc(QtGui.QKeySequence("Shift+Right"), self, lambda: self.step(0.25))
        sc(QtGui.QKeySequence("Shift+Left"), self, lambda: self.step(-0.25))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Up), self,
           lambda: self.spacing_spin.setValue(self.spacing / 1.25))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Down), self,
           lambda: self.spacing_spin.setValue(self.spacing * 1.25))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Space), self,
           lambda: (self.live_pause.toggle() if self._is_live_stream()
                    else self.play_btn.toggle()))
        sc(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self, lambda: self.set_focus(None))
        sc(QtGui.QKeySequence("0"), self, lambda: self.solo_shank(None))
        for k in range(1, 9):
            sc(QtGui.QKeySequence(str(k)), self, lambda k=k: self.solo_shank(k - 1))

    def settings_early(self):
        if not hasattr(self, "settings"):
            self.settings = QtCore.QSettings(os.environ.get("NPXV_SETTINGS_ORG", "PTE"),
                                             "NeuropixelsViewer")
        return self.settings

    @property
    def car_mode(self):
        """Current reference mode: False, "shank" or "demux"."""
        if self.st is None or not self.st.is_probe:
            return False
        m = self.car_check.currentData()
        return False if m == "off" else m

    @staticmethod
    def _sep():
        f = QtWidgets.QFrame()
        f.setFrameShape(QtWidgets.QFrame.VLine)
        f.setFrameShadow(QtWidgets.QFrame.Sunken)
        return f

    # ---------------- opening ----------------
    def choose_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Open recording folder (Open Ephys Record Node or SpikeGLX run folder)",
            self.settings.value("last_dir", ""))
        if d:
            self.settings.setValue("last_dir", str(Path(d).parent))
            self.open_paths([d])

    def choose_folders(self, add=False):
        paths = pick_folders(self, "Select one or more recording folders "
                                   "(Ctrl/Cmd- or Shift-click for several)")
        if paths:
            self.open_paths(paths, add=add)

    def clear_recordings(self):
        if not self._confirm_unsaved():
            return
        self.recordings = []
        self.rec_combo.clear()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()]
        if paths:
            add = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier)
            self.open_paths(paths, add=add)

    def open_path(self, path):
        self.open_paths([path])

    def open_paths(self, paths, add=False):
        """Find recordings in one or more folders. add=True appends them to the list."""
        paths = [Path(p) for p in paths]
        found, empty = [], []
        multi = len(paths) > 1 or (add and self.recordings)
        for path in paths:
            try:
                f = find_recordings(path)
            except Exception as ex:
                QtWidgets.QMessageBox.critical(self, APP_NAME, f"Could not read\n{path}\n\n{ex}")
                continue
            if not f:
                empty.append(path)
            name = path.name if path.is_dir() else path.parent.name
            found += [(f"{name} / {lab}" if multi and not lab.startswith(name) else lab, ld)
                      for lab, ld in f]
        if empty:
            self.status.setText("No recording found in: " + ", ".join(str(e) for e in empty))
        if not found:
            if not add:
                QtWidgets.QMessageBox.warning(
                    self, APP_NAME, "No Open Ephys (structure.oebin) or SpikeGLX (.meta/.bin) "
                    "recording found in\n" + "\n".join(str(p) for p in paths))
            return
        if add and self.recordings:
            have = {lab for lab, _ in self.recordings}
            new = [(lab, ld) for lab, ld in found if lab not in have]
            self.recordings += new
            self.rec_combo.blockSignals(True)
            for lab, _ in new:
                self.rec_combo.addItem(lab)
            self.rec_combo.blockSignals(False)
            self.status.setText(f"Added {len(new)} recording(s) - {len(self.recordings)} in the "
                                "Recording list")
            return
        self.recordings = found
        self.rec_combo.blockSignals(True)
        self.rec_combo.clear()
        for label, _ in found:
            self.rec_combo.addItem(label)
        self.rec_combo.blockSignals(False)
        self.setWindowTitle(f"{APP_NAME} - " + (str(paths[0]) if len(paths) == 1
                                                 else f"{len(paths)} folders"))
        self._rec_changed(0)

    def _rec_changed(self, i):
        if i < 0 or i >= len(self.recordings):
            return
        try:
            rec = self.recordings[i][1]()
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Could not read recording:\n{ex}")
            return
        if not rec.streams:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "No continuous data (.dat/.bin) found.")
            return
        if not self._confirm_unsaved():
            return
        self.play_btn.setChecked(False)
        self.rec = rec
        self._load_sorting(rec)
        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        for s in rec.streams:
            self.stream_combo.addItem(f"{s.name} ({s.nch} ch)")
        probe_idx = next((k for k, s in enumerate(rec.streams) if s.is_probe), 0)
        self.stream_combo.setCurrentIndex(probe_idx)
        self.stream_combo.blockSignals(False)
        for job in rec.scans:   # SpikeGLX digital lines: decode in the background
            fut = self.scan_pool.submit(run_scan, job)
            fut.add_done_callback(
                lambda f, rec=rec: None if f.cancelled() else self.ttl_scanned.emit(
                    rec, f.result() if not f.exception() else []))
        self._pending_scans = len(rec.scans)
        self._update_ttl_legend()
        self._stream_changed(probe_idx)

    # ---------------- recording control (Open Ephys) ----------------
    def toggle_recorder(self):
        if getattr(self, "recorder", None) is None:
            import npx_recorder
            self.recorder = npx_recorder.RecorderPanel(self)
            self.rec_dock = QtWidgets.QDockWidget("Recording (Open Ephys)", self)
            scroll = QtWidgets.QScrollArea()            # the dock can be made small
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
            scroll.setWidget(self.recorder)
            self.recorder.setMinimumWidth(240)
            self.rec_dock.setWidget(scroll)
            self.rec_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable |
                                      QtWidgets.QDockWidget.DockWidgetFloatable |
                                      QtWidgets.QDockWidget.DockWidgetClosable)
            self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.rec_dock)
            self.rec_dock.show()
            scroll.setMinimumWidth(250)
            QtCore.QTimer.singleShot(0, lambda: self.resizeDocks([self.rec_dock], [300],
                                                                  QtCore.Qt.Horizontal))
            return
        self.rec_dock.setVisible(not self.rec_dock.isVisible())

    # ---------------- Toothy results (dentate spikes, ripples) ----------------
    def _toothy_key(self, st=None):
        st = self.st if st is None else st
        if self.rec is None or st is None:
            return None
        return f"{self.rec.path}|{st.name}"

    def _toothy_for(self, st):
        k = self._toothy_key(st)
        return self.toothy_res.get(k) if k else None

    def _toothy_saved(self):
        try:
            return json.loads(self.settings.value("toothy_results", "{}") or "{}")
        except ValueError:
            return {}

    def _toothy_autoload(self):
        """Results imported before for this recording come back by themselves."""
        k = self._toothy_key()
        if k is None or k in self.toothy_res:
            self._toothy_ui()
            return
        saved = self._toothy_saved().get(k)
        if saved and Path(saved[0]).is_dir():
            import npx_toothy
            try:
                self.toothy_res[k] = npx_toothy.load_results(saved[0], saved[1] or None)
            except Exception:
                pass
        self._toothy_ui()

    def _fill_toothy_menu(self):
        import npx_toothy
        m = self.toothy_menu
        m.clear()
        m.addAction("Import Toothy results…", self.import_toothy)
        res = self._toothy_for(self.st)
        if res is None:
            m.addSeparator()
            a = m.addAction("(nothing imported for this recording yet)")
            a.setEnabled(False)
            return
        m.addAction("Events table…", self.show_toothy_table)
        m.addSeparator()
        counts = {k: sum(1 for e in res["events"] if e["kind"] == k) for k in npx_toothy.TYPES}
        for k, d in npx_toothy.TYPES.items():
            if not counts[k]:
                continue
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(d["color"]))
            a = m.addAction(QtGui.QIcon(pm), f"Show {d['label']} ({counts[k]})")
            a.setCheckable(True)
            a.setChecked(self.toothy_show[k])
            a.toggled.connect(lambda on, k=k: self._toothy_toggle(k, on))
        if any(res["channels"].values()):
            a = m.addAction("Label the event channels (hilus / ripple / theta)")
            a.setCheckable(True)
            a.setChecked(self.toothy_show["channels"])
            a.toggled.connect(lambda on: self._toothy_toggle("channels", on))
        m.addSeparator()
        m.addAction("Summary…", self.toothy_summary)
        m.addAction("Forget these results", self.forget_toothy)

    def _toothy_toggle(self, k, on):
        self.toothy_show[k] = on
        self._toothy_ui()
        self.schedule()

    def import_toothy(self):
        import npx_toothy
        st = self.st
        if st is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Open the recording first.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Toothy's output folder (with DS_DF_… files)",
            self.settings.value("toothy_dir", self.settings.value("export_dir", "")))
        if not d:
            return
        self.settings.setValue("toothy_dir", d)
        cands = npx_toothy.find_info(d)
        info_path = cands[0] if len(cands) == 1 else None
        if info_path is None:
            fn, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "The _info.json written by 'Send to Toothy' for this analysis",
                str(Path(d).parent), "Export info (*_info.json);;JSON (*.json)")
            info_path = fn or None
        try:
            res = npx_toothy.load_results(d, info_path)
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Could not read Toothy's results:\n{ex}")
            return
        info = res["info"]
        target = st
        if info:
            same_rec = Path(info.get("source", "")).resolve() == Path(str(self.rec.path)).resolve()
            if not same_rec:
                if QtWidgets.QMessageBox.question(
                        self, APP_NAME, "These results were made from another recording:\n"
                        f"{info.get('source')}\n\nOpen that recording and show them there?"
                ) == QtWidgets.QMessageBox.Yes and Path(info["source"]).exists():
                    self.open_paths([info["source"]])
                    QtWidgets.QApplication.processEvents()
                else:
                    return
            target = next((x for x in self.rec.streams if x.name == info.get("stream")), self.st)
            if target is not self.st and self.rec is not None:
                self.stream_combo.setCurrentIndex(self.rec.streams.index(target))
        else:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, "No _info.json from 'Send to Toothy' was given, so the events "
                "are placed as if the analysed file started at 0 s of this stream.")
        k = self._toothy_key(target)
        self.toothy_res[k] = res
        saved = self._toothy_saved()
        saved[k] = [d, res.get("info_path")]
        self.settings.setValue("toothy_results", json.dumps(saved))
        self._toothy_ui()
        self.schedule()
        n = len(res["events"])
        self.status.setText(f"Toothy results: {n} events  ({'; '.join(npx_toothy.summary(res))})"
                            f" from {d}")
        if n:
            self.show_toothy_table()

    def forget_toothy(self):
        k = self._toothy_key()
        self.toothy_res.pop(k, None)
        saved = self._toothy_saved()
        saved.pop(k, None)
        self.settings.setValue("toothy_results", json.dumps(saved))
        if self.toothy_dock is not None:
            self.toothy_dock.hide()
        self._toothy_ui()
        self.schedule()

    def toothy_summary(self):
        import npx_toothy
        res = self._toothy_for(self.st)
        if res is None:
            return
        info = res["info"]
        ch = res["channels"]
        names = lambda cc: ", ".join(self.st.ch_names[c] for c in cc if c < self.st.nch) or "-"
        QtWidgets.QMessageBox.information(
            self, "Toothy results",
            "\n".join(npx_toothy.summary(res)) +
            (f"\n\nAnalysed: {info.get('t_start', 0):.1f}–{info.get('t_end', 0):.1f} s of "
             f"{info.get('stream', '?')}, {len(info.get('channels', []))} channels"
             if info else "") +
            f"\nHilus (DS) channel: {names(ch['hilus'])}\nRipple channel: {names(ch['ripple'])}"
            f"\nTheta channel: {names(ch['theta'])}\n\nFolder: {res['folder']}")

    def _toothy_ui(self):
        import npx_toothy
        res = self._toothy_for(self.st) if self.st is not None else None
        if res is None:
            self.toothy_legend.setText("")
            self.toothy_btn2.setText("Toothy results")
            return
        parts = []
        for k, d in npx_toothy.TYPES.items():
            n = sum(1 for e in res["events"] if e["kind"] == k)
            if n:
                op = "1" if self.toothy_show[k] else "0.35"
                parts.append(f"<span style='color:{d['color']}; opacity:{op}'>▼</span> "
                             f"{k} ({n})" + ("" if self.toothy_show[k] else " – hidden"))
        self.toothy_legend.setText("  ".join(parts))
        self.toothy_btn2.setText("Toothy results ✓")
        if self.toothy_dock is not None and self.toothy_dock.isVisible():
            self.toothy_dock.widget().set_results(res)

    def _draw_toothy(self, p, tb, span):
        import npx_toothy
        st = self._pst(p)
        items = p.__dict__.setdefault("toothy_items", {})
        labels = p.__dict__.setdefault("toothy_labels", [])
        for t in labels:
            p.plot.removeItem(t)
        labels.clear()
        res = self._toothy_for(st)
        if res is None:
            for it in items.values():
                it.setData([], [])
            return
        sp = self.spacing
        rows = p.rows
        rowpos = {int(c): r for r, c in enumerate(rows) if c >= 0}
        exported = [int(c["index"]) for c in res["info"].get("channels", [])] or list(rowpos)
        sh = st.shank if st.shank is not None else np.zeros(st.nch, int)
        span_of = {}

        def y_span(shank):
            if shank not in span_of:
                rr = [rowpos[c] for c in exported
                      if c in rowpos and (shank is None or int(sh[c]) == shank)]
                span_of[shank] = (None if not rr else
                                  (-(max(rr) + 0.5) * sp, -(min(rr) - 0.5) * sp))
            return span_of[shank]
        evs = [e for e in res["events"] if tb <= e["t"] <= tb + span]
        for k, d in npx_toothy.TYPES.items():
            line = items.get(k)
            mark = items.get(k + "_m")
            if line is None:
                line = pg.PlotCurveItem(pen=pg.mkPen(d["color"], width=1.4))
                line.setZValue(7)
                mark = pg.ScatterPlotItem(symbol="t", size=11, pen=pg.mkPen("#000", width=0.8),
                                          brush=pg.mkBrush(d["color"]))
                mark.setZValue(8)
                p.plot.addItem(line)
                p.plot.addItem(mark)
                items[k], items[k + "_m"] = line, mark
            sel = [e for e in evs if e["kind"] == k] if self.toothy_show[k] else []
            xs, ys, mx, my = [], [], [], []
            for e in sel[:3000]:
                yy = y_span(e["shank"])
                if yy is None:
                    yy = y_span(None)
                if yy is None:
                    continue
                xs += [e["t"], e["t"], np.nan]
                ys += [yy[0], yy[1], np.nan]
                mx.append(e["t"])
                my.append(yy[1])
            line.setData(np.array(xs, float), np.array(ys, float), connect="finite")
            mark.setData(mx, my)
        if self.toothy_show["channels"]:
            tags = {}                              # channel -> roles (one label per channel)
            for role, tag in (("hilus", "DS / hilus"), ("ripple", "ripple"), ("theta", "theta")):
                for c in res["channels"].get(role, []):
                    if c in rowpos:
                        tags.setdefault(c, []).append(tag)
            for c, tt in tags.items():
                col = "#FF5BD1" if "DS / hilus" in tt else ("#B388FF" if "ripple" in tt
                                                           else "#7FD0FF")
                t = pg.TextItem(f"◀ {st.ch_names[c]}: {' + '.join(tt)}", color=col,
                                anchor=(1, 0.5), fill=pg.mkBrush(0, 0, 0, 180))
                t.setPos(tb + span, -rowpos[c] * sp)
                t.setZValue(9)
                p.plot.addItem(t)
                labels.append(t)

    def show_toothy_table(self):
        res = self._toothy_for(self.st)
        if res is None:
            return
        if self.toothy_dock is None:
            self.toothy_dock = QtWidgets.QDockWidget("Toothy events", self)
            self.toothy_dock.setWidget(ToothyEventsPanel(self))
            self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.toothy_dock)
        self.toothy_dock.widget().set_results(res)
        self.toothy_dock.show()
        self.toothy_dock.raise_()

    def goto_event(self, t):
        self.goto(max(0.0, t - self.window / 2), now=True)


    # ---------------- spikes on all channels ----------------
    def _spikes_only(self):
        return (self.spk_only.isChecked() and self.st is not None
                and id(self.st) in self.all_spk and not self._live_running())

    def _spk_only_toggled(self, on):
        for p in self.panels:
            p.rc = None
        self.schedule()

    def _update_spk_ui(self):
        has = self.st is not None and id(self.st) in self.all_spk
        self.spk_only.setEnabled(has)
        if not has and self.spk_only.isChecked():
            self.spk_only.blockSignals(True)
            self.spk_only.setChecked(False)
            self.spk_only.blockSignals(False)
        r = self.all_spk.get(id(self.st)) if has else None
        self.spk_only.setText(f"Show spikes ({len(r['times']):,})" if r else "Show spikes")

    def detect_all_spikes(self):
        st = self.st
        if st is None or not st.is_probe:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Choose a probe stream first.")
            return
        if self._is_live_stream():
            QtWidgets.QMessageBox.information(self, APP_NAME, "Pause the live view or open a "
                                              "recording - detection runs on recorded data.")
            return
        sp = self.spike_panel
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Detect spikes on all channels")
        f = QtWidgets.QFormLayout(dlg)
        k = QtWidgets.QDoubleSpinBox(minimum=2, maximum=20, decimals=1, singleStep=0.5,
                                     value=sp.k_spin.value())
        k.setSuffix(" × noise SD")
        pol = QtWidgets.QComboBox()
        pol.addItems(["negative", "positive", "both"])
        pol.setCurrentIndex(sp.pol_combo.currentIndex())
        dead = QtWidgets.QDoubleSpinBox(minimum=0.2, maximum=10, decimals=1, value=1.0,
                                        suffix=" ms")
        dedup = QtWidgets.QCheckBox("Count a spike seen on neighbouring sites once")
        dedup.setChecked(True)
        rad = QtWidgets.QDoubleSpinBox(minimum=0, maximum=500, decimals=0, value=40,
                                       suffix=" µm")
        win = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=2, decimals=2, value=0.4,
                                       suffix=" ms")
        dedup.toggled.connect(rad.setEnabled)
        dedup.toggled.connect(win.setEnabled)
        rng = QtWidgets.QComboBox()
        rng.addItems([f"Whole stream ({st.duration:.0f} s)",
                      f"Shown window ({self.t0:.1f}-{self.t0 + self.window:.1f} s)",
                      "From - to…"])
        t_from = QtWidgets.QDoubleSpinBox(maximum=st.duration, decimals=1, suffix=" s")
        t_to = QtWidgets.QDoubleSpinBox(maximum=st.duration, decimals=1, suffix=" s",
                                        value=st.duration)
        tr = QtWidgets.QHBoxLayout()
        tr.addWidget(t_from)
        tr.addWidget(QtWidgets.QLabel("to"))
        tr.addWidget(t_to)
        for wgt in (t_from, t_to):
            wgt.setEnabled(False)
        rng.currentIndexChanged.connect(lambda i: [x.setEnabled(i == 2) for x in (t_from, t_to)])
        ref = REF_MODES.get(self.car_mode or "off", "No reference")
        f.addRow("Threshold", k)
        f.addRow("Polarity", pol)
        f.addRow("Dead time", dead)
        f.addRow(dedup)
        f.addRow("   same spike if within", rad)
        f.addRow("   and within", win)
        f.addRow("Range", rng)
        f.addRow("", tr)
        info = QtWidgets.QLabel(f"AP band 300-6000 Hz (zero-phase), reference: {ref}.\n"
                                "Takes roughly as long as the recording on a 4-core PC; you "
                                "can keep browsing meanwhile.")
        info.setStyleSheet("color: gray")
        info.setWordWrap(True)
        f.addRow(info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Detect")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        t0, t1 = [(0.0, st.duration), (self.t0, self.t0 + self.window),
                  (t_from.value(), t_to.value())][rng.currentIndex()]
        if t1 <= t0:
            return
        params = dict(car=self.car_mode, k_sd=k.value(),
                      polarity=["neg", "pos", "both"][pol.currentIndex()],
                      dead_ms=dead.value(), radius_um=rad.value() if dedup.isChecked() else 0.0,
                      window_ms=win.value())
        self._allspk_cancel = False
        self._allspk_dlg = QtWidgets.QProgressDialog("Detecting spikes on all channels…",
                                                     "Cancel", 0, 1000, self)
        self._allspk_dlg.setWindowTitle(APP_NAME)
        self._allspk_dlg.setWindowModality(QtCore.Qt.NonModal)
        self._allspk_dlg.setMinimumDuration(0)
        self._allspk_dlg.canceled.connect(lambda: setattr(self, "_allspk_cancel", True))
        self._allspk_dlg.show()
        self.allspk_btn.setEnabled(False)

        def run():
            return detect_all_spikes(st, t0, t1, progress=self.allspk_progress.emit,
                                     cancelled=lambda: self._allspk_cancel, **params)
        fut = self.export_pool.submit(run)
        fut.add_done_callback(lambda f: None if f.cancelled() else self.allspk_done.emit(
            st, f.result() if not f.exception() else f.exception()))

    def _allspk_progress(self, frac):
        dlg = getattr(self, "_allspk_dlg", None)
        if dlg is not None:
            dlg.setValue(int(1000 * frac))

    def _allspk_done(self, st, res):
        self.allspk_btn.setEnabled(True)
        dlg = getattr(self, "_allspk_dlg", None)
        if dlg is not None:
            dlg.close()
            self._allspk_dlg = None
        if res is None:
            self.status.setText("Spike detection cancelled.")
            return
        if isinstance(res, Exception):
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Spike detection failed:\n{res}")
            return
        self.all_spk[id(st)] = res
        self._update_spk_ui()
        active = int((res["rate"] > 0.5).sum())
        self.status.setText(
            f"{len(res['times']):,} spikes on {active} channels (> 0.5/s) in "
            f"{res['t0']:.1f}-{res['t1']:.1f} s  ·  median rate of active channels "
            f"{np.median(res['rate'][res['rate'] > 0.5]) if active else 0:.1f}/s")
        if self.st is st:
            self.spk_only.setChecked(True)
            self.schedule()

    def _forget_all_spikes(self):
        if self.st is not None:
            self.all_spk.pop(id(self.st), None)
        self._update_spk_ui()
        self.schedule()

    def _save_all_spikes(self):
        r = self.all_spk.get(id(self.st)) if self.st is not None else None
        if r is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "No spikes detected yet.")
            return
        st = self.st
        default_dir = self.settings.value("export_dir", str(Path.home() / "Documents"))
        name = re.sub(r"[^\w\-]+", "_", f"{self.rec.path.name}_{st.name}_all_spikes")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save spikes", str(Path(default_dir) / f"{name}.npz"),
            "NumPy (*.npz);;CSV table (*.csv)")
        if not fn:
            return
        self.settings.setValue("export_dir", str(Path(fn).parent))
        depth = st.ypos[r["ch"]]
        shank = st.shank[r["ch"]] if st.shank is not None else np.zeros(len(r["ch"]), int)
        if fn.lower().endswith(".csv"):
            with open(fn, "w") as fh:
                fh.write(f"# {self.rec.path} | {st.name} | threshold {r['k_sd']:g} x SD "
                         f"({r['polarity']}), reference {r['car']}, dead {r['dead_ms']:g} ms, "
                         f"neighbours {r['radius_um']:g} um / {r['window_ms']:g} ms\n")
                fh.write("time_s,sample,channel,channel_name,shank,depth_um,amplitude_uV\n")
                for t, smp, c, sh, d, a in zip(r["times"], r["samples"], r["ch"], shank, depth,
                                               r["amps"]):
                    fh.write(f"{t:.6f},{smp},{c},{st.ch_names[c]},{sh},{d:.0f},{a:.1f}\n")
        else:
            np.savez(fn, times_s=r["times"], samples=r["samples"], channel=r["ch"],
                     amplitude_uV=r["amps"], shank=shank, depth_um=depth,
                     channel_noise_uV=r["sd"], rate_hz=r["rate"],
                     params=json.dumps({k: r[k] for k in ("k_sd", "polarity", "car", "dead_ms",
                                                         "radius_um", "window_ms", "t0", "t1")}))
        self.status.setText(f"Saved {len(r['times']):,} spikes to {fn}")

    def _hide_spk(self, p):
        for c in getattr(p, "spk_curves", {}).values():
            c.setData([], [])

    def _render_spikes(self, vp, panels=None):
        panels = self.panels if panels is None else panels
        st, sp = vp["st"], self.spacing
        r = self.all_spk[id(st)]
        tb, span = self.t0, self.window
        i0, i1 = np.searchsorted(r["times"], [tb, tb + span])
        T, C, A = r["times"][i0:i1], r["ch"][i0:i1], r["amps"][i0:i1]
        n_shown = 0
        for p in panels:
            p.raster.hide()
            p.image.hide()
            p.rc = None
            if not hasattr(p, "spk_curves"):
                p.spk_curves = {}
            ylo, yhi = p.vb.viewRange()[1]
            rows = p.rows
            valid = np.where(rows >= 0)[0]
            rowpos = np.full(st.nch, -1)
            rowpos[rows[valid]] = valid
            rr = rowpos[C]
            m = rr >= 0
            t, c, rr, a = T[m], C[m], rr[m], A[m]
            if len(t) > 400000:
                keep = np.argsort(-np.abs(a))[:400000]
                t, c, rr = t[keep], c[keep], rr[keep]
            n_shown += len(t)
            y = -rr * sp
            if st.shank is not None:
                names = self._chan_colors(st)
                uniq = sorted(set(names))
                pos = np.array([uniq.index(n) for n in names])
                key = pos[c]
                cols = {int(i): uniq[i] for i in np.unique(key)}
            else:
                key = np.zeros(len(t), int)
                cols = {0: GENERIC_COLOR}
            if self.focus_ch is not None:
                key = np.where(c == self.focus_ch, -1, key)
                cols[-1] = FOCUS_COLOR
            for kk, curve in p.spk_curves.items():
                if kk not in cols:
                    curve.setData([], [])
            for kk, col in cols.items():
                sel = key == kk
                curve = p.spk_curves.get(kk)
                if curve is None:
                    curve = pg.PlotCurveItem()
                    curve.setZValue(5)
                    p.plot.addItem(curve)
                    p.spk_curves[kk] = curve
                curve.setPen(pg.mkPen(col, width=1.5))
                xs = np.repeat(t[sel], 2)
                ys = np.column_stack([y[sel] - 0.42 * sp, y[sel] + 0.42 * sp]).ravel()
                curve.setData(xs, ys, connect="pairs")
            self._panel_overlays(p, tb, span, ylo, yhi)
        self.status.setText(
            f"Spikes only  ·  {n_shown:,} spikes in view  ·  threshold {r['k_sd']:g} × SD "
            f"({r['polarity']}), reference {r['car']}  ·  {tb:.3f}-{tb + span:.3f} s"
            + ("" if r["t0"] <= tb and tb + span <= r["t1"] + 1e-9 else
               f"  ·  detected in {r['t0']:.1f}-{r['t1']:.1f} s only"))

    # ---------------- live traces (Open Ephys ZMQ Interface plugin) ----------------
    def _is_live_stream(self, st=None):
        st = self.st if st is None else st
        return st is not None and getattr(st, "_live", None) is not None

    def _live_running(self):
        return self._is_live_stream() and self.live is not None and not self.live.paused

    def toggle_live(self, on):
        if on and self.live is None:
            self.start_live()
        elif not on and self.live is not None:
            self.stop_live()

    def start_live(self, quiet=False, ports=None):
        if self.live is not None:
            return
        import npx_live
        if npx_live.zmq is None:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "Live view needs the 'pyzmq' package. "
                                          "Run the installer of this version again.")
            self._set_live_btn(False)
            return
        s = self.settings
        host = s.value("oe_host", "127.0.0.1")
        found = None
        if ports is None and s.value("live_auto_find", True, type=bool):
            # look for every running ZMQ Interface (one per probe + ADC) - about 1-2 s
            self.status.setText("Live: looking for ZMQ Interface plugins in Open Ephys…")
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                found = npx_live.discover(host)
            except Exception:
                found = None
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        probe_ports, adc_port = (ports if ports is not None else
                                 npx_live.pick_ports(found) if found else ([], None))
        if not probe_ports:
            probe_ports = [int(x) for x in str(s.value("live_port", npx_live.ZMQ_PORT)).split(",")
                           if x.strip().isdigit()] or [npx_live.ZMQ_PORT]
            a = str(s.value("live_adc_port", "")).strip()
            adc_port = int(a) if a.isdigit() else None
        else:
            s.setValue("live_port", ",".join(str(p) for p in probe_ports))
            s.setValue("live_adc_port", str(adc_port) if adc_port else "")
        try:
            self.live = npx_live.LiveSession(
                host, probe_ports, adc_port, geometry=self._live_geometry,
                on_ready=lambda rec, role: self.live_ready.emit(rec, role))
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Could not start the live view:\n{ex}")
            self._set_live_btn(False)
            return
        self._live_seen = (0, -1)
        self._set_live_btn(True)
        self.live_timer.start()
        self.status.setText(self.live.status())
        self._warn_duplicate_streams(found)

    def stop_live(self):
        live, self.live = self.live, None
        self.live_timer.stop()
        self._set_live_btn(False)
        if live is None:
            return
        live.stop()
        i = next((k for k, (lab, ld) in enumerate(self.recordings)
                  if getattr(ld, "live", False)), None)
        was_current = self.rec is live.rec
        if i is not None:
            self.recordings.pop(i)
            self.rec_combo.blockSignals(True)
            self.rec_combo.removeItem(i)
            self.rec_combo.blockSignals(False)
        self.live_pause.blockSignals(True)
        self.live_pause.setChecked(False)
        self.live_pause.blockSignals(False)
        self._update_live_ui()
        if was_current:
            if self.recordings:
                self.rec_combo.setCurrentIndex(0)
                self._rec_changed(0)
            else:
                self.rec = self.st = None
                self.stream_combo.clear()
                for p in self.panels:
                    p.raster.clear()
                    p.image.clear()
                self.status.setText("Live view stopped.")

    def _set_live_btn(self, on):
        self.live_btn.blockSignals(True)
        self.live_btn.setChecked(on)
        self.live_btn.blockSignals(False)

    def _live_ready(self, rec, role):
        if self.live is None or rec is not self.live.rec:
            return
        if role != "probe0":                      # other streams arrived later: refresh list
            if self.rec is rec:
                cur = self.stream_combo.currentIndex()
                self.stream_combo.blockSignals(True)
                self.stream_combo.clear()
                for st in rec.streams:
                    self.stream_combo.addItem(f"{st.name} ({st.nch} ch)")
                self.stream_combo.setCurrentIndex(max(0, cur))
                self.stream_combo.blockSignals(False)
            return

        def loader(rec=rec):
            return rec
        loader.live = True
        self.recordings.insert(0, ("● LIVE - Open Ephys", loader))
        self.rec_combo.blockSignals(True)
        self.rec_combo.insertItem(0, "● LIVE - Open Ephys")
        self.rec_combo.setCurrentIndex(0)
        self.rec_combo.blockSignals(False)
        self._rec_changed(0)
        st = rec.streams[0]
        if not getattr(st, "_geometry_ok", True):
            self.status.setText("Live: probe map unknown - assumed electrodes 0-383. Send your "
                                "electrodes with Probe setup, or use Live ▸ Probe map from a "
                                "recording.")

    def _np_probe_type(self, name):
        """Probe type of a probe by name, from the Neuropix plugin (NP INFO), cached."""
        cache = self.__dict__.setdefault("_np_types", {})
        if name not in cache:
            try:
                import npx_recorder
                client = npx_recorder.OEClient(self.settings.value("oe_host", "127.0.0.1"))
                pid = next((p["id"] for p in client.processors()
                            if any(k in str(p.get("name", "")).lower()
                                   for k in ("onebox", "neuropix"))), None)
                info = json.loads(client.config(pid, "NP INFO")) if pid is not None else {}
                for pr in info.get("probes", []):
                    cache[pr.get("name", "")] = pr.get("type", "")
            except Exception:
                pass
            cache.setdefault(name, "")
        return cache[name]

    def _live_geometry(self, st):
        """Probe layout for a live probe stream (per probe name, e.g. ProbeA): the newer of the
        layout last sent to that probe with Probe setup and the newest recording of that
        stream in the 'Save in' folder. Without either: the probe type's first 384
        electrodes (returns False = 'assumed')."""
        import npx_live
        s = self.settings
        name = st.name.replace(" (live)", "")
        n_probes = len(self.live.probes) if self.live is not None else 1
        cands = []
        for suffix in (f"/{name}",) + (("",) if n_probes == 1 else ()):
            lay = s.value("probe_layout" + suffix, "")
            if not lay:
                continue
            try:
                cands.append((float(s.value("probe_layout_time" + suffix, 0) or 0), "layout",
                              (json.loads(lay), suffix)))
                break
            except ValueError:
                pass
        parent = Path(s.value("rec_parent", "") or ".")
        try:
            oebins = list(parent.glob("*/Record Node */experiment*/recording*/structure.oebin"))
            if oebins:
                newest = max(oebins, key=lambda p: p.stat().st_mtime)
                cands.append((newest.stat().st_mtime, "oebin", newest))
        except OSError:
            pass
        ptype = (s.value(f"probe_type/{name}", "") or self._np_probe_type(name)
                 or s.value("probe_type", "Neuropixels 2.0 - Multishank"))
        for _, kind, val in sorted(cands, key=lambda c: -c[0]):
            try:
                if kind == "layout" and npx_live.geometry_from_layout(st, ptype, val[0]):
                    st._geometry_src = "Probe setup"
                    st._active = None
                    try:
                        only = json.loads(s.value("probe_active_channels" + val[1], "") or "null")
                    except ValueError:
                        only = None
                    if only:
                        st._active = np.zeros(st.nch, bool)
                        st._active[[c for c in only if 0 <= c < st.nch]] = True
                    return True
                if kind == "oebin" and npx_live.geometry_from_recording(st, val):
                    st._geometry_src = str(val.parent)
                    st._active = None
                    return True
            except Exception:
                continue
        try:                                     # nothing known: the type's default electrodes
            npx_live.geometry_from_layout(st, ptype, list(range(384)))
        except Exception:
            pass
        return False

    def live_geometry_from_file(self):
        if self.live is None or not self.live.probe_streams():
            QtWidgets.QMessageBox.information(self, APP_NAME, "Start the live view first.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Recording made with the same electrodes", self.settings.value("rec_parent", ""))
        if not d:
            return
        import npx_live
        oebins = find_oebins(d)
        st = self.st if self.st in self.live.probe_streams() else self.live.primary
        if not oebins or not npx_live.geometry_from_recording(st, oebins[-1]):
            QtWidgets.QMessageBox.warning(self, APP_NAME, "No Open Ephys probe recording with "
                                          f"{st.nch} channels found there.")
            return
        st._geometry_ok = True
        st._demux = None
        if self.st is st:
            self._stream_changed(self.stream_combo.currentIndex())

    def live_settings(self):
        import npx_live
        s = self.settings
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Live view")
        f = QtWidgets.QFormLayout(dlg)
        host = QtWidgets.QLineEdit(s.value("oe_host", "127.0.0.1"))
        port = QtWidgets.QLineEdit(str(s.value("live_port", npx_live.ZMQ_PORT)))
        port.setToolTip("One port per probe, separated by commas (e.g. 5556, 5558)")
        auto = QtWidgets.QCheckBox("Find the ZMQ Interfaces automatically when Live starts")
        auto.setChecked(s.value("live_auto_find", True, type=bool))
        adc_on = QtWidgets.QCheckBox("Also receive the OneBox ADC (TTL marks from the ADC)")
        adc_val = str(s.value("live_adc_port", "")).strip()
        adc_on.setChecked(adc_val.isdigit())
        adc = QtWidgets.QSpinBox(minimum=1024, maximum=65000,
                                 value=int(adc_val) if adc_val.isdigit() else 5558)
        adc.setEnabled(adc_on.isChecked())
        adc_on.toggled.connect(adc.setEnabled)
        f.addRow("Open Ephys computer", host)
        f.addRow("Probe streams - ZMQ data ports", port)
        f.addRow(auto)
        f.addRow(adc_on)
        f.addRow("ADC stream - ZMQ data port", adc)
        find_row = QtWidgets.QHBoxLayout()
        b_find = QtWidgets.QPushButton("Find ZMQ Interfaces")
        b_find.setToolTip("Look for running ZMQ Interface plugins and fill in their ports "
                          "(the stream should be running so their streams can be recognised)")
        found_lab = QtWidgets.QLabel("")
        found_lab.setWordWrap(True)
        find_row.addWidget(b_find)
        find_row.addWidget(found_lab, 1)
        f.addRow(find_row)

        def do_find():
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                found = npx_live.discover(host.text().strip() or "127.0.0.1")
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            if not found:
                found_lab.setText("<span style='color:#E0405A'>None found. Is Open Ephys "
                                  "running with a ZMQ Interface in the signal chain?</span>")
                return
            found_lab.setText("Found: " + ", ".join(
                f"port {p} ({n or 'stream not running'})" for p, n in found))
            pp, ap = npx_live.pick_ports(found)
            if pp:
                port.setText(", ".join(map(str, pp)))
            if ap:
                adc_on.setChecked(True)
                adc.setValue(ap)
        b_find.clicked.connect(do_find)
        note = QtWidgets.QLabel("Each ZMQ Interface plugin sends one stream. Its 'data port' is "
                                "the number shown in the plugin; the next number (+1) is used "
                                "for heartbeats, so give a second plugin e.g. 5558.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        f.addRow(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        s.setValue("oe_host", host.text().strip() or "127.0.0.1")
        s.setValue("live_port", ",".join(x.strip() for x in port.text().split(",")
                                         if x.strip().isdigit()) or str(npx_live.ZMQ_PORT))
        s.setValue("live_auto_find", auto.isChecked())
        s.setValue("live_adc_port", str(adc.value()) if adc_on.isChecked() else "")
        if self.live is not None:                 # restart with the new settings
            self.stop_live()
            self.start_live()

    def _live_found(self, live, result):
        """A search found ZMQ Interfaces that differ from what the live view uses (another
        port, another plugin, a plugin switched to another stream): reconnect to them."""
        if live is not self.live or live.paused:
            return
        (pp, ap), found = result
        if not pp:
            return
        if live.probe.info is not None and any(n is None for _, n in found):
            return                     # stream not running: streams can't be told apart now
        names = dict(found)
        cur_ports = [r.port for r in live.probes]
        cur_adc = live.aux.port if live.aux is not None else None
        renamed = any(r.info is not None and names.get(r.port) and
                      names[r.port] != r.info.name for r in live.receivers)
        if (sorted(cur_ports) == sorted(pp) and (ap is None or ap == cur_adc)
                and not renamed):
            return
        self.stop_live()
        self.settings.setValue("live_port", ",".join(map(str, pp)))
        self.settings.setValue("live_adc_port", str(ap) if ap else "")
        self.start_live(ports=(pp, ap))
        self.status.setText(f"Live: found ZMQ Interfaces on ports {', '.join(map(str, pp))}"
                            + (f" (ADC on {ap})" if ap else "") + " - connected there.")

    def _warn_duplicate_streams(self, found):
        """Two ZMQ Interfaces sending the same stream (e.g. both set to ProbeA): say so."""
        by = {}
        for port, name in found or []:
            if name:
                by.setdefault(name, []).append(port)
        dup = {n: p for n, p in by.items() if len(p) > 1}
        if not dup:
            return
        txt = "; ".join(f"ports {', '.join(map(str, p))} all send {n}" for n, p in dup.items())
        self.status.setText(f"Live: {txt} - ◉ Live ▸ Set up the ZMQ Interfaces fixes this.")
        if QtWidgets.QMessageBox.question(
                self, APP_NAME, f"Two ZMQ Interface plugins send the same stream ({txt}), so "
                "the other probe cannot be shown.\n\nSet them up now? Each ZMQ Interface gets "
                "its own probe (ProbeA, ProbeB, ...) and the OneBox ADC. The stream is stopped "
                "for a few seconds and started again.") == QtWidgets.QMessageBox.Yes:
            QtCore.QTimer.singleShot(0, self.live_setup_zmq)

    def live_setup_zmq(self):
        """Assign one stream per ZMQ Interface in Open Ephys (stops/starts the stream)."""
        import npx_recorder
        client = npx_recorder.OEClient(self.settings.value("oe_host", "127.0.0.1"))
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            mode = client.mode()
            running = mode in ("ACQUIRE", "RECORD")
            if mode == "RECORD":
                QtWidgets.QApplication.restoreOverrideCursor()
                QtWidgets.QMessageBox.warning(self, APP_NAME, "A recording is running - stop it "
                                              "first.")
                return
            if running:
                client.set_mode("IDLE")
                t_end = time.monotonic() + 10
                while client.mode() != "IDLE" and time.monotonic() < t_end:
                    time.sleep(0.2)
                time.sleep(1.0)
            lines = client.setup_zmq_interfaces()
            if running:
                time.sleep(1.0)
                client.set_mode("ACQUIRE")
        except Exception as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Could not set up the ZMQ Interfaces:"
                                          f"\n{ex}\n\n(Is Open Ephys running with its HTTP "
                                          "server on?)")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        rec = getattr(self, "recorder", None)
        for line in lines:
            if rec is not None:
                rec.log(line)
        QtWidgets.QMessageBox.information(
            self, APP_NAME, "\n".join(lines) + "\n\nSave the signal chain in Open Ephys "
            "(File ▸ Save) so it stays like this next time.")
        if self.live is not None:
            QtCore.QTimer.singleShot(2500, self.live_reconnect)

    def live_reconnect(self):
        if self.live is not None:
            self.stop_live()
        self.start_live()

    def live_help(self):
        QtWidgets.QMessageBox.information(self, APP_NAME, LIVE_HELP)

    def _update_live_ui(self):
        live = self._is_live_stream()
        self.live_pause.setVisible(live)
        running = self._live_running()
        for w in (self.play_btn, self.slider, self.start_spin, self.speed_combo):
            w.setEnabled(not running)
        if live and self.play_btn.isChecked():
            self.play_btn.setChecked(False)

    def live_layout_changed(self):
        """Electrodes were sent with Probe setup: use the new probe map for the live view
        (the data switch to it when the stream starts again)."""
        live = self.live
        if live is None:
            return
        for st in live.probe_streams():
            st._geometry_ok = self._live_geometry(st)
            st._demux = None
        for proc in live.procs.values():
            proc.reset()
        if self.st in live.probe_streams():
            self._stream_changed(self.stream_combo.currentIndex())
        self.status.setText("Live: new electrode layout - start the stream to see it.")

    def _live_pause_toggled(self, on):
        live = self.live
        if live is None or not self._is_live_stream():
            return
        self.live_pause.setText("▶ Resume live" if on else "❚❚ Pause live")
        live.set_paused(on)
        for st in live.rec.streams:
            st._gen = getattr(st, "_gen", 0) + 1     # paused data: fresh cache keys
        self._update_live_ui()
        for p in self.panels:
            p.rc = None
        if on:
            self.goto(max(0.0, self.st.duration - self.window), now=True)
        else:
            self.schedule()

    def _live_tick(self):
        live = self.live
        if live is None:
            return
        now = time.monotonic()
        pr = live.probe
        if pr.error:
            self.status.setText(live.status())
        # nothing answers on the configured port: look for the plugin on other ports once
        # look for ZMQ Interfaces again: quickly when nothing answers, and every ~10 s so
        # plugins added or switched to another stream in Open Ephys are picked up
        every = 8.0 if (pr.info is None and not pr.hb_last) else 10.0
        if (now - live.started > 4.0 and now - getattr(live, "_searched", 0.0) > every
                and not live.paused and not getattr(live, "_searching", False)):
            live._searched = now
            live._searching = True
            import npx_live

            def search(live=live):
                try:
                    found = npx_live.discover(live.host)
                    return npx_live.pick_ports(found), found
                finally:
                    live._searching = False
            fut = self.disc_pool.submit(search)
            fut.add_done_callback(lambda f: None if f.cancelled() or f.exception() else
                                  self.live_found.emit(live, f.result()))
        st = self.st if self._is_live_stream() and self.st in live.rec.streams else live.primary
        n_restart = sum(r.restarts for r in live.probes)
        if live.primary is not None and (n_restart, live.ttl_version) != self._live_seen:
            restarted = n_restart != self._live_seen[0]
            self._live_seen = (n_restart, live.ttl_version)
            if restarted and self._live_seen[1] != -1:
                live.reset_ttl()
                self._live_seen = (n_restart, live.ttl_version)
                for pst in live.probe_streams():
                    pst._geometry_ok = self._live_geometry(pst)
                    pst._demux = None
                for proc in live.procs.values():
                    proc.reset()
                if self.st in live.probe_streams():
                    self._stream_changed(self.stream_combo.currentIndex())
            if self.rec is live.rec:
                n = len(live.rec.ttl)
                for p in self.panels:
                    if len(p.ttl) != n:
                        p.set_ttl(n)
        if self.rec is live.rec and now - self._live_last["status"] > 1.0:
            self._live_last["status"] = now
            self._update_ttl_legend()
            if st is not None:
                self.info.setText(f"LIVE · {st.name} · {st.nch} ch · {st.fs:g} Hz · "
                                  f"{st.data.shape[0] / st.fs:.0f} s"
                                  + ("" if getattr(st, "_geometry_ok", True)
                                     else " · probe map: assumed"))
        if st is None:
            if now - self._live_last["status"] > 0.5:
                self._live_last["status"] = now
                if self.rec is None or self.rec is live.rec:
                    self.status.setText(live.status())
            return
        if live.paused or self._live_busy:
            return
        do_off = now - self._live_last["offsets"] > 2.0
        if do_off:
            self._live_last["offsets"] = now
        vps = []
        if self._live_running():
            shown = ([self._pst(p) for p in self.panels] if self._probes_split() else [self.st])
            vps = [v for v in (self._view_params(s) for s in shown) if v is not None]
        if not vps and not do_off:
            return
        self._live_busy = True

        def work():
            if do_off:
                live.update_offsets()
            for vp in vps:
                proc = live.proc_for(vp["st"])
                if proc is not None:
                    proc.step(vp["mode"], vp["car"], vp["q"], vp["k"], vp["ncols"])
        fut = self.live_pool.submit(work)
        fut.add_done_callback(lambda f: None if f.cancelled() else
                              self.live_stepped.emit(f.exception()))

    def _live_stepped(self, err):
        self._live_busy = False
        if err is not None:
            self.status.setText(f"Live processing error: {err}")
            return
        if self._live_running():
            self.render()

    def _render_live(self, vp, panels=None):
        panels = self.panels if panels is None else panels
        live, st = self.live, vp["st"]
        proc = live.proc_for(st)
        k, fs_p, ncols = vp["k"], vp["fs_p"], vp["ncols"]
        if proc is None:
            return
        if proc.cfg != (vp["mode"], vp["car"], vp["q"], k, ncols):
            return                                 # settings changed: next step resets
        heat = self.view_combo.currentIndex() == 1
        fields = ("mean",) if heat else ("mn", "mx")
        arr, b0 = proc.window(ncols, fields,
                              getattr(self, "_live_t_end", None) if self._probes_split() else None)
        if arr is None:
            return
        tb, span = b0 * k / fs_p, ncols * k / fs_p
        self.t0 = max(0.0, tb)
        if (self.needs_autoscale and proc.sd is not None
                and getattr(proc, "processed", 0) >= 0.3 * st.fs):   # enough real data
            self._do_autoscale(st, heat, arr, [proc.sd],
                               np.concatenate([p.rows[p.rows >= 0] for p in panels]))
        geo = dict(tb=tb, span=span, b_start=b0, ncols=ncols, heat=heat, complete=True)
        for p in panels:
            self._render_panel(p, vp, arr, geo)
        shown = "" if st is live.primary else f"showing {st.name}  ·  "
        self.status.setText(
            f"{shown}{live.status()}  ·  {vp['mode']}"
            f"{dict(shank=' + CAR', demux=' + global demux').get(vp['car'], '')}  ·  "
            f"{len(self.all_rows)} channels  ·  t = {tb + span:.1f} s")

    # ---------------- analog inputs -> TTL ----------------
    def analog_to_ttl(self):
        if self.rec is None:
            return
        aux = [s for s in self.rec.streams if not s.is_probe]
        if not aux:
            QtWidgets.QMessageBox.information(self, APP_NAME, "This recording has no analog "
                                              "(ADC / NIDQ / OneBox) inputs.")
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Analog inputs → TTL marks")
        v = QtWidgets.QVBoxLayout(dlg)
        form = QtWidgets.QFormLayout()
        s_combo = QtWidgets.QComboBox()
        for s in aux:
            s_combo.addItem(f"{s.name} ({s.nch} ch)")
        ch_list = QtWidgets.QListWidget()
        ch_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        ch_list.setMaximumHeight(150)
        lvl = QtWidgets.QLabel("")
        auto = QtWidgets.QCheckBox("Automatic threshold (half way between low and high level)")
        auto.setChecked(True)
        thr = QtWidgets.QDoubleSpinBox(decimals=3, minimum=-20, maximum=20, value=1.0, suffix=" V")
        thr.setEnabled(False)
        auto.toggled.connect(lambda on: thr.setEnabled(not on))
        minw = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0, maximum=1000, value=1.0, suffix=" ms")
        inv = QtWidgets.QCheckBox("Onset is the falling edge (signal goes low when on)")

        def fill(i):
            ch_list.clear()
            for c, nm in enumerate(aux[i].ch_names):
                ch_list.addItem(nm)

        def show_level():
            it = ch_list.currentRow()
            if it < 0:
                return
            lo, hi = analog_level(aux[s_combo.currentIndex()], it)
            lvl.setText(f"{aux[s_combo.currentIndex()].ch_names[it]}: low ≈ {lo:.3f}, "
                        f"high ≈ {hi:.3f} {aux[s_combo.currentIndex()].units}"
                        + ("  (flat - probably not connected)" if hi - lo < 0.05 else ""))
            if auto.isChecked():
                thr.setValue((lo + hi) / 2)
        s_combo.currentIndexChanged.connect(fill)
        ch_list.currentRowChanged.connect(lambda *_: show_level())
        fill(0)
        form.addRow("Stream", s_combo)
        form.addRow("Channels", ch_list)
        form.addRow("", lvl)
        form.addRow("", auto)
        form.addRow("Threshold", thr)
        form.addRow("Minimum pulse", minw)
        form.addRow("", inv)
        v.addLayout(form)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Find edges")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if self._pending_analog_dialog(dlg, ch_list) != QtWidgets.QDialog.Accepted:
            return
        st = aux[s_combo.currentIndex()]
        chans = [ch_list.row(i) for i in ch_list.selectedItems()]
        if not chans:
            return
        n_found = []
        for ch in chans:
            r, f, used = analog_ttl(st, ch, None if auto.isChecked() else thr.value(),
                                    min_ms=minw.value(), invert=inv.isChecked())
            name = f"{st.ch_names[ch]} > {used:.2f} {st.units}"
            self.rec.ttl = [e for e in self.rec.ttl
                            if not (e.get("analog") and e["stream"] == st.name
                                    and e.get("channel") == ch)]
            self.rec.ttl.append(dict(stream=st.name, name=name, line=ch, rise=r, fall=f,
                                     analog=True, channel=ch, threshold=used))
            n_found.append(f"{st.ch_names[ch]}: {len(r)}")
        for p in self.panels:
            p.set_ttl(len(self.rec.ttl))
        self._update_ttl_legend()
        self.schedule()
        self.status.setText("Analog TTL edges found - " + ", ".join(n_found))

    def _pending_analog_dialog(self, dlg, ch_list):
        if ch_list.count():
            ch_list.setCurrentRow(0)
            ch_list.item(0).setSelected(True)
        return dlg.exec()

    # ---------------- spike sorting / curation ----------------
    def _prepare_sorting(self):
        import npx_sorting
        npx_sorting.run_prepare(self)

    def _confirm_unsaved(self):
        s = self.sorting
        if s is None or not s.dirty:
            return True
        r = QtWidgets.QMessageBox.question(
            self, APP_NAME, "Save the curation changes first?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard |
            QtWidgets.QMessageBox.Cancel)
        if r == QtWidgets.QMessageBox.Cancel:
            return False
        if r == QtWidgets.QMessageBox.Save:
            self.curation.save()
        return True

    def _load_sorting(self, rec):
        import npx_sorting
        self.sorting = None
        self._unit_ch = None
        d = getattr(rec, "sorting_dir", None)
        st = next((s for s in rec.streams if s.is_probe), None)
        if d is not None and st is not None:
            try:
                self.sorting = npx_sorting.Sorting(d, st)
                self.sorting_stream = st
                self._sorting_bin = (rec.path / "continuous.bin" if rec.fmt == "Prepared"
                                     else Path(st.data.filename) if hasattr(st.data, "filename")
                                     else None)
            except Exception as ex:
                QtWidgets.QMessageBox.warning(self, APP_NAME,
                                              f"Could not load the sorting in\n{d}\n\n{ex}")
        self.curation.set_sorting(self.sorting)
        if self.sorting is not None:
            self.units_dock.show()
            self.units_dock.raise_()
        else:
            self.units_dock.hide()

    def _units_changed(self):
        self._unit_ch = None
        self.schedule()

    def _goto_spike(self, t, ch):
        if self.st is not self.sorting_stream:
            return
        if self.st.shank is not None and int(self.st.shank[ch]) not in self.visible_shanks():
            for cb in self.shank_checks:
                if cb.shank == int(self.st.shank[ch]):
                    cb.setChecked(True)
        self.goto(t - self.window / 2, now=True)
        for p in self.panels:
            hit = np.where(p.rows == ch)[0]
            if len(hit):
                lo, hi = p.vb.viewRange()[1]
                h = hi - lo
                y = -hit[0] * self.spacing
                p.plot.setYRange(y - h / 2, y + h / 2, padding=0)

    def _draw_unit_marks(self, p, tb, span):
        s = self.sorting
        if s is None or self._pst(p) is not getattr(self, "sorting_stream", None):
            p.unit_marks.setData([])
            return
        sp = self.spacing
        row_of = np.full(self.st.nch, -1)
        row_of[p.rows[p.rows >= 0]] = np.where(p.rows >= 0)[0]
        xs, ys, brushes = [], [], []
        i0 = np.searchsorted(s.times, int(tb * s.fs))
        i1 = np.searchsorted(s.times, int((tb + span) * s.fs))
        if self.curation.all_marks.isChecked() and i1 > i0:
            if self._unit_ch is None:
                ids = s.ids()
                m = np.zeros(max(ids) + 1 if ids else 1, int)
                for c in ids:
                    m[c] = s.peak_channel(c)
                self._unit_ch = m
            clu = s.clusters[i0:i1]
            ok = clu < len(self._unit_ch)
            ch = self._unit_ch[clu[ok]]
            r = row_of[ch]
            vis = r >= 0
            xs.append(s.times[i0:i1][ok][vis] / s.fs)
            ys.append(-r[vis] * sp)
            faint = pg.mkBrush(255, 255, 255, 90)
            cust = {c: pg.mkBrush(col) for c, col in s.colors.items()}
            brushes += [cust.get(int(c), faint) for c in clu[ok][vis]]
        for k, c in enumerate(self.curation.selected()[:6]):
            if c not in s.members:
                continue
            r = row_of[s.peak_channel(c)]
            if r < 0:
                continue
            t = s.times[s.members[c]]
            a, b = np.searchsorted(t, [int(tb * s.fs), int((tb + span) * s.fs)])
            xs.append(t[a:b] / s.fs)
            ys.append(np.full(b - a, -r * sp + 0.0))
            brushes += [pg.mkBrush(self.curation.color_for(c, k))] * (b - a)
        if xs:
            p.unit_marks.setData(np.concatenate(xs), np.concatenate(ys), brush=brushes)
        else:
            p.unit_marks.setData([])

    def _ttl_scanned(self, rec, events):
        if rec is not self.rec:
            return
        self._pending_scans -= 1
        rec.ttl.extend(events)
        for p in self.panels:
            p.set_ttl(len(rec.ttl))
        self._update_ttl_legend()
        self.schedule()

    def _stream_changed(self, i):
        if self.rec is None or i < 0:
            return
        self.st = self.rec.streams[i]
        st = self.st
        while self.shank_box.count():
            w = self.shank_box.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.left.setVisible(st.is_probe)
        self.shank_checks = []
        if st.is_probe:
            self.shank_box.addWidget(QtWidgets.QLabel("Shanks:"))
            act = self._active_mask(st)
            for s in np.unique(st.shank if act is None else st.shank[act]):
                n = int(((st.shank == s) & (True if act is None else act)).sum())
                cb = QtWidgets.QCheckBox(f"S{s} ({n} ch)")
                cb.setChecked(True)
                cb.setToolTip(f"Show shank {s}. Ctrl/Cmd-click (or key {s + 1}) "
                              "to show only this shank.")
                cb.setStyleSheet(f"QCheckBox {{ color: {SHANK_COLORS[s % len(SHANK_COLORS)]};"
                                 f" font-weight: bold; }}")
                cb.shank = int(s)
                cb.toggled.connect(lambda on, cb=cb: self._shank_toggled(cb))
                cb.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
                cb.customContextMenuRequested.connect(lambda pos, cb=cb: self._shank_menu(cb, pos))
                cb.setToolTip(cb.toolTip() + "\nRight-click: change the colour of this shank.")
                self.shank_box.addWidget(cb)
                self.shank_checks.append(cb)
        self.split_check.setVisible(st.is_probe and len(self.shank_checks) > 1)
        if st.fs < 5000 and FILTERS[self.filter_combo.currentText()] is not None \
                and FILTERS[self.filter_combo.currentText()][1] > st.fs / 2:
            self.filter_combo.blockSignals(True)
            self.filter_combo.setCurrentText("LFP (1-300 Hz)")
            self.filter_combo.blockSignals(False)
        self.car_check.setEnabled(st.is_probe)
        self.order_combo.setEnabled(st.is_probe)
        self.spacing_spin.setSuffix(f" {st.units}" if st.units else "")
        self.info.setText(f"{self.rec.fmt}  ·  {st.name}  ·  {st.nch} ch  ·  {st.fs:g} Hz  ·  "
                          f"{st.duration:.1f} s")
        self.needs_autoscale = True
        self.selection = set()
        self.set_focus(None, render=False)
        self._update_live_ui()
        self._update_spk_ui()
        self._toothy_autoload()
        self._layout_changed()

    def _update_ttl_legend(self):
        scanning = self._pending_scans > 0
        if not self.rec or (not self.rec.ttl and not scanning):
            self.ttl_legend.setText("")
            return
        parts = ["<i>reading digital lines…</i>"] if scanning else []
        for k, e in enumerate(self.rec.ttl):
            col = TTL_COLORS[k % len(TTL_COLORS)]
            if e.get("analog"):
                label = e["name"]
            elif self.rec.fmt == "SpikeGLX":
                label = f"{e['name']} bit {e['line']}"
            else:
                label = f"{e['stream']} line {e['line']}"
            parts.append(f"<span style='color:{col}'>■</span> {label} ({len(e['rise'])})")
        self.ttl_legend.setText("TTL:  " + "   ".join(parts))

    # ---------------- shanks / panels ----------------
    def visible_shanks(self):
        return {cb.shank for cb in self.shank_checks if cb.isChecked()}

    def _shank_toggled(self, cb):
        mods = QtWidgets.QApplication.keyboardModifiers()
        if mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
            self.solo_shank(cb.shank)
            return
        if not self.visible_shanks():            # never hide everything
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)
        self._layout_changed()

    # ---------------- electrode colours ----------------
    def _elec_key(self, st, c):
        return f"e{int(st.eidx[c])}" if st.eidx is not None else f"c{int(c)}"

    def _elec_colors(self):
        d = getattr(self, "_elec_col_cache", None)
        if d is None:
            try:
                d = json.loads(self.settings.value("electrode_colors", "{}") or "{}")
            except ValueError:
                d = {}
            self._elec_col_cache = d
        return d

    def _active_mask(self, st):
        """Channels in use (live view after selecting fewer than 384 electrodes), or None."""
        a = getattr(st, "_active", None) if st is not None else None
        if a is None or len(a) != st.nch or a.all() or not a.any():
            return None
        return a

    def _chan_colors(self, st):
        """Colour (hex) of every channel: its electrode colour if one was set, else its shank's."""
        sh = st.shank if st.shank is not None else np.zeros(st.nch, int)
        cols = [SHANK_COLORS[int(s) % len(SHANK_COLORS)] for s in sh]
        d = self._elec_colors()
        if d:
            for c in range(st.nch):
                v = d.get(self._elec_key(st, c))
                if v:
                    cols[c] = v
        return cols

    def _fill_color_menu(self):
        m = self.color_menu
        m.clear()
        st = self.st
        if st is None or not st.is_probe:
            m.addAction("(open a probe stream)").setEnabled(False)
            return
        n = len(self.selection)
        a = m.addAction(f"Colour of the {n} selected electrodes…", self.color_selection)
        a.setEnabled(n > 0)
        a = m.addAction("Shank colour again for the selected electrodes",
                        lambda: self._set_elec_color(self.selection, None))
        a.setEnabled(n > 0)
        m.addSeparator()
        for s in np.unique(st.shank):
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(SHANK_COLORS[int(s) % len(SHANK_COLORS)]))
            m.addAction(QtGui.QIcon(pm), f"Colour of shank {s}…",
                        lambda s=int(s): self.pick_shank_color(s))
        m.addSeparator()
        m.addAction("Reset all electrode colours", self.reset_elec_colors)
        m.addAction("Reset all shank colours", self.reset_shank_colors)

    def color_selection(self):
        if not self.selection or self.st is None:
            return
        first = self._chan_colors(self.st)[min(self.selection)]
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(first), self,
                                            f"Colour of {len(self.selection)} electrodes")
        if c.isValid():
            self._set_elec_color(self.selection, c.name())

    def _set_elec_color(self, chans, color):
        st = self.st
        if st is None:
            return
        d = self._elec_colors()
        for c in chans:
            k = self._elec_key(st, c)
            if color:
                d[k] = color
            else:
                d.pop(k, None)
        self._elec_colors_changed()

    def reset_elec_colors(self):
        self._elec_col_cache = {}
        self._elec_colors_changed()

    def _elec_colors_changed(self):
        self.settings.setValue("electrode_colors", json.dumps(self._elec_colors()))
        for p in self.panels:
            p.rc = None
        self._layout_changed()

    def _shank_menu(self, cb, pos):
        m = QtWidgets.QMenu(self)
        m.addAction(f"Colour of shank {cb.shank}…", lambda: self.pick_shank_color(cb.shank))
        m.addAction("Show only this shank", lambda: self.solo_shank(cb.shank))
        m.addSeparator()
        m.addAction("Reset all shank colours", self.reset_shank_colors)
        m.exec(cb.mapToGlobal(pos))

    def pick_shank_color(self, s):
        i = s % len(SHANK_COLORS)
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(SHANK_COLORS[i]), self,
                                            f"Colour of shank {s}")
        if c.isValid():
            SHANK_COLORS[i] = c.name()
            self._shank_colors_changed()

    def reset_shank_colors(self):
        SHANK_COLORS[:] = DEFAULT_SHANK_COLORS
        self._shank_colors_changed()

    def _shank_colors_changed(self):
        self.settings.setValue("shank_colors", list(SHANK_COLORS))
        for cb in self.shank_checks:
            cb.setStyleSheet(f"QCheckBox {{ color: {SHANK_COLORS[cb.shank % len(SHANK_COLORS)]};"
                             f" font-weight: bold; }}")
        for p in self.panels:
            p.rc = None
        self._layout_changed()

    def solo_shank(self, shank):
        if not self.shank_checks:
            return
        if shank is not None and shank not in {cb.shank for cb in self.shank_checks}:
            return
        for cb in self.shank_checks:
            cb.blockSignals(True)
            cb.setChecked(shank is None or cb.shank == shank)
            cb.blockSignals(False)
        self._layout_changed()

    def _rows_for(self, shanks, gaps, st=None):
        st = self.st if st is None else st
        rev = self.reverse_check.isChecked()
        rows = []
        if st.is_probe and self.order_combo.currentIndex() == 0:
            act = self._active_mask(st)
            for s in shanks:
                idx = np.where((st.shank == s) & (True if act is None else act))[0]
                depth_key = st.ypos[idx] if rev else -st.ypos[idx]
                idx = idx[np.lexsort((st.eidx[idx], depth_key))]
                if rows and gaps:
                    rows += [-1] * SHANK_GAP_ROWS
                rows += idx.tolist()
        else:
            vis = set(shanks)
            act = self._active_mask(st)
            rows = [c for c in range(st.nch) if (not st.is_probe or st.shank[c] in vis)
                    and (act is None or act[c])]
            if rev:
                rows = rows[::-1]
        return np.array(rows, dtype=int)

    def _new_panel(self):
        p = TracePanel()
        p.vb.sigYRangeChanged.connect(self.schedule)
        p.vb.sigResized.connect(self.schedule)
        p.vb.sigPanTime.connect(self._pan_time)
        p.vb.sigZoomTime.connect(self._zoom_time)
        p.vb.sigGain.connect(self._step_gain)
        p.vb.sigClicked.connect(lambda pos, p=p: self._panel_clicked(p, pos))
        p.plot.scene().sigMouseMoved.connect(lambda pos, p=p: self._mouse_moved(p, pos))
        self.panel_split.addWidget(p.plot)
        return p

    def _probe_streams(self):
        return [s for s in self.rec.streams if s.is_probe] if self.rec is not None else []

    def _probes_split(self):
        """Several probes shown next to each other (one panel per probe)."""
        return (self.probes_check.isChecked() and self.st is not None and self.st.is_probe
                and len(self._probe_streams()) > 1)

    def _pst(self, p):
        """The stream a panel shows."""
        return getattr(p, "st", None) or self.st

    def _layout_changed(self, *_):
        st = self.st
        if st is None:
            return
        self.probes_check.setVisible(st.is_probe and len(self._probe_streams()) > 1)
        if self._probes_split():
            self._layout_probes()
            return
        vis = sorted(self.visible_shanks()) if st.is_probe else [0]
        split = (self.split_check.isChecked() and st.is_probe and len(vis) > 1
                 and self.order_combo.currentIndex() == 0)
        groups = [[s] for s in vis] if split else [vis]
        while len(self.panels) < len(groups):
            self.panels.append(self._new_panel())
        while len(self.panels) > len(groups):
            p = self.panels.pop()
            p.plot.hide()
            p.plot.setParent(None)
            p.plot.deleteLater()
        n_ttl = len(self.rec.ttl) if self.rec else 0
        for i, (p, grp) in enumerate(zip(self.panels, groups)):
            p.st = st
            p.rows = self._rows_for(grp, gaps=not split)
            p.rc = None
            p.shanks = grp
            if len(p.ttl) != n_ttl:
                p.set_ttl(n_ttl)
            p.plot.getAxis("left").setWidth(110 if i == 0 else 64)
            if split:
                col = SHANK_COLORS[grp[0] % len(SHANK_COLORS)]
                p.plot.setTitle(f"<span style='color:{col}'><b>Shank {grp[0]}</b></span>",
                                size="10pt")
            else:
                p.plot.setTitle(None)
        if split:
            self.panel_split.setSizes([1000] * len(self.panels))
        self.probe.set_stream(st, set(vis), self._chan_colors(st), self._active_mask(st))
        self.probe.getPlotItem().invertY(self.reverse_check.isChecked())
        self.probe.show_selection(self.selection)
        self.probe.show_focus(self.focus_ch)
        self._set_ticks()
        self._reset_yrange()
        self.schedule()

    def _layout_probes(self):
        """One panel per probe stream; the current stream's shank choice applies to it, the
        other probes show all their shanks."""
        st = self.st
        streams = self._probe_streams()
        while len(self.panels) < len(streams):
            self.panels.append(self._new_panel())
        while len(self.panels) > len(streams):
            q = self.panels.pop()
            q.plot.hide()
            q.plot.setParent(None)
            q.plot.deleteLater()
        n_ttl = len(self.rec.ttl) if self.rec else 0
        for i, (p, ps) in enumerate(zip(self.panels, streams)):
            p.st = ps
            act = self._active_mask(ps)
            shanks = (sorted(self.visible_shanks()) if ps is st else
                      sorted(np.unique(ps.shank if act is None else ps.shank[act]).tolist()))
            p.rows = self._rows_for(shanks, gaps=True, st=ps)
            p.rc = None
            p.shanks = shanks
            if len(p.ttl) != n_ttl:
                p.set_ttl(n_ttl)
            p.plot.getAxis("left").setWidth(110 if i == 0 else 90)
            name = ps.name.replace(" (live)", "")
            p.plot.setTitle(f"<b>{name}</b>" + ("  (current)" if ps is st else ""), size="10pt")
        self.panel_split.setSizes([1000] * len(self.panels))
        vis = self.visible_shanks()
        self.probe.set_stream(st, set(vis), self._chan_colors(st), self._active_mask(st))
        self.probe.getPlotItem().invertY(self.reverse_check.isChecked())
        self.probe.show_selection(self.selection)
        self.probe.show_focus(self.focus_ch)
        self._set_ticks()
        self._reset_yrange()
        self.schedule()

    @property
    def all_rows(self):
        if not self.panels:
            return np.zeros(0, int)
        return np.concatenate([p.rows[p.rows >= 0] for p in self.panels])

    def _set_ticks(self):
        sp = self.spacing
        probes = self._probes_split()
        split = len(self.panels) > 1 and not probes
        for p in self.panels:
            st = self._pst(p)
            rows = p.rows
            valid = np.where(rows >= 0)[0]
            every = max(1, int(np.ceil(len(valid) / 40)))
            ticks = []
            for i in valid[::every]:
                c = rows[i]
                lab = (f"{st.ypos[c]:.0f}µm" if split else
                       st.ch_names[c] + (f"  {st.ypos[c]:.0f}µm" if st.is_probe else ""))
                ticks.append((-i * sp, lab))
            p.plot.getAxis("left").setTicks([ticks, []])
            for t in p.labels:
                p.plot.removeItem(t)
            p.labels = []
            if st.is_probe and self.order_combo.currentIndex() == 0 and not split:
                for s in np.unique(st.shank[rows[valid]]):
                    idx = valid[st.shank[rows[valid]] == s]
                    col = SHANK_COLORS[s % len(SHANK_COLORS)]
                    t = pg.TextItem(f" Shank {s} ", color="#000", fill=pg.mkBrush(col),
                                    anchor=(0, 0))
                    t.setZValue(20)
                    t.row = int(idx.min())
                    p.plot.addItem(t)
                    p.labels.append(t)

    def _reset_yrange(self):
        for p in self.panels:
            n = max(len(p.rows), 1)
            p.plot.setYRange(-(n - 0.5) * self.spacing, 0.5 * self.spacing, padding=0)

    # ---------------- navigation ----------------
    @property
    def window(self):
        return WINDOWS_S[self.win_combo.currentIndex()]

    @property
    def speed(self):
        return SPEEDS[self.speed_combo.currentIndex()]

    def _sync_nav(self):
        span = max(self.st.duration - self.window, 1e-9)
        for w, val in [(self.start_spin, self.t0), (self.slider, int(10000 * self.t0 / span))]:
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)

    def goto(self, t, now=False):
        if self.st is None:
            return
        self.t0 = float(np.clip(t, 0, max(0.0, self.st.duration - self.window)))
        self._sync_nav()
        if now:
            self.redraw_timer.stop()
            self.render()
        else:
            self.schedule()

    def step(self, frac):
        self.goto(self.t0 + frac * self.window)

    def _pan_time(self, dt):
        self.goto(self.t0 + dt, now=True)

    def _window_changed(self, _):
        centre = self.t0 + self._win_prev / 2
        self._win_prev = self.window
        self.goto(centre - self.window / 2)

    def _zoom_time(self, step):
        i = int(np.clip(self.win_combo.currentIndex() + step, 0, len(WINDOWS_S) - 1))
        self.win_combo.setCurrentIndex(i)

    def _slider_moved(self, val):
        if self.st is not None:
            self.goto(val / 10000 * max(self.st.duration - self.window, 0))

    def _toggle_play(self, on):
        self.play_btn.setText("Pause" if on else "Play")
        if on:
            if self.st is None:
                self.play_btn.setChecked(False)
                return
            if self.t0 >= self.st.duration - self.window - 1e-6:
                self.goto(0)
            self.play_clock.restart()
            self.play_timer.start(15)
        else:
            self.play_timer.stop()
            self.schedule()

    def _play_tick(self):
        st = self.st
        vp = self._view_params()
        if st is None or vp is None:
            self.play_btn.setChecked(False)
            return
        dt = min(self.play_clock.restart() / 1000.0, 0.1) * self.speed
        end = max(0.0, st.duration - self.window)
        t_new = min(self.t0 + dt, end)
        blocks = self._blocks(vp, t_new)
        if not self._spikes_only():
            self._request(vp, blocks, t_new)
        if not self._spikes_only() and not all(self.engine.has((vp["cfg"], bi))
                                                for bi in blocks):
            self.status.setText("Buffering…")
            return
        self.t0 = t_new
        self._sync_nav()
        self.render(vp)
        if t_new >= end - 1e-9:
            self.play_btn.setChecked(False)

    # ---------------- processing requests ----------------
    def _view_params(self, st=None):
        st = self.st if st is None else st
        if st is None or not self.panels or len(self.all_rows) == 0:
            return None
        mode = self.filter_combo.currentText()
        car = self.car_mode
        q = proc_factor(st, mode)
        fs_p = st.fs / q
        vb = self.panels[0].vb
        dpr = self.panels[0].plot.devicePixelRatioF()
        wpx = max(120, int(vb.width() * dpr))
        k = max(1, int(round(self.window * fs_p / wpx)))
        band = FILTERS[mode]
        min_dur = 0.0 if band is None else (2.0 if band[0] < 10 else 0.25)
        nb = max(256, int(np.ceil(min_dur * fs_p / k)))
        total = int(np.ceil(st.n_samples / q / k))
        ncols = max(1, int(np.ceil(self.window * fs_p / k)))
        return dict(st=st, mode=mode, car=car, q=q, fs_p=fs_p, k=k, nb=nb, dpr=dpr,
                    total=total, ncols=ncols, cfg=(id(st), getattr(st, "_gen", 0), mode, car, q, k, nb))

    def _blocks(self, vp, t0, dur=None):
        dur = self.window if dur is None else dur
        b0 = int(t0 * vp["fs_p"] / vp["k"])
        b1 = min(vp["total"], b0 + int(np.ceil(dur * vp["fs_p"] / vp["k"])))
        if b1 <= b0:
            return []
        return list(range(b0 // vp["nb"], (b1 - 1) // vp["nb"] + 1))

    def _request(self, vp, visible, t0, prune=True):
        """Queue the visible blocks first, then the ones playback/stepping will need next."""
        playing = self.play_btn.isChecked()
        ahead = self.window + max(1.0, self.window) * (2.0 * max(1.0, self.speed) if playing else 1.0)
        wanted = list(visible)
        wanted += [b for b in self._blocks(vp, t0, ahead) if b not in wanted][:40]
        if not playing:
            wanted += [b for b in self._blocks(vp, max(0.0, t0 - self.window)) if b not in wanted]
        st, nb = vp["st"], vp["nb"]
        for bi in wanted:
            self.engine.request((vp["cfg"], bi),
                                lambda bi=bi: process_block(st, vp["mode"], vp["car"], vp["q"],
                                                           vp["k"], bi * nb, nb))
        keys = {(vp["cfg"], bi) for bi in wanted}
        if prune:
            self.engine.prune(keys)
        return keys

    def _block_ready(self, key):
        err = self.engine.errors.pop(key, None)
        if err is not None:
            self.status.setText(f"Error while processing: {err}")
        if key in self._visible and not self.play_btn.isChecked():
            self.schedule()

    # ---------------- drawing ----------------
    def _mode_changed(self, *_):
        self.needs_autoscale = True
        self.heat_lim = None
        self.schedule()
        self._spike_params_changed()

    def _spacing_changed(self, val):
        if abs(val - self.spacing) < 1e-12:
            return
        self.spacing = val
        self._set_ticks()
        self._reset_yrange()
        self.schedule()

    def _step_gain(self, step):
        g = self.gain * (1.25 if step > 0 else 0.8)
        self.gain_spin.setValue(float(np.clip(g, 0.02, 500.0)))

    def _gain_changed(self, val):
        self.gain = float(val)
        self.schedule()

    def _autoscale(self):
        self.gain_spin.blockSignals(True)
        self.gain_spin.setValue(1.0)
        self.gain_spin.blockSignals(False)
        self.gain = 1.0
        self.needs_autoscale = True
        self.heat_lim = None
        self.schedule()

    def schedule(self, *_):
        self.redraw_timer.start()

    def render(self, vp=None):
        vp = vp or self._view_params()
        if vp is None:
            for p in self.panels:
                p.raster.clear()
                p.image.clear()
            return
        try:
            if self._probes_split():
                self._visible = set()
                wanted = set()
                self._live_t_end = None
                if self._live_running():            # common time: the slowest probe's head
                    rng = [r for r in (self.live.proc_for(self._pst(p)).time_range()
                                       if self.live.proc_for(self._pst(p)) else None
                                       for p in self.panels) if r is not None]
                    if rng:
                        t_end = min(r[1] for r in rng)
                        # only if every probe still has data there (else each shows its newest)
                        if all(r[0] <= t_end - 0.5 * self.window for r in rng):
                            self._live_t_end = t_end
                for p in self.panels:
                    pvp = vp if self._pst(p) is vp["st"] else self._view_params(self._pst(p))
                    if pvp is not None:
                        wanted |= self._render_one(pvp, [p], prune=False) or set()
                if wanted:
                    self.engine.prune(wanted)
            else:
                self._visible = set()
                self._render_one(vp, self.panels)
        except Exception as ex:
            self.status.setText(f"Error: {ex}")

    def _render_one(self, vp, panels, prune=True):
        st = vp["st"]
        if self._live_running():
            self._render_live(vp, panels)
            return None
        if self._spikes_only() and id(st) in self.all_spk:
            self._render_spikes(vp, panels)
            return None
        keys = self._render(vp, panels, prune)
        if self._is_live_stream() and self.live is not None:
            self.status.setText("LIVE PAUSED  ·  " + self.status.text())
        return keys

    def _render(self, vp, panels=None, prune=True):
        panels = self.panels if panels is None else panels
        st, k, nb, fs_p = vp["st"], vp["k"], vp["nb"], vp["fs_p"]
        heat = self.view_combo.currentIndex() == 1
        b_start = int(self.t0 * fs_p / k)
        ncols = max(1, min(vp["ncols"], vp["total"] - b_start))
        blocks = self._blocks(vp, self.t0)
        self._visible |= {(vp["cfg"], bi) for bi in blocks}
        keys = self._request(vp, blocks, self.t0, prune)

        fields = ("mean",) if heat else ("mn", "mx")
        arr = {f: np.full((ncols, st.nch), np.nan, np.float32) for f in fields}
        sds, missing = [], 0
        for bi in blocks:
            res = self.engine.get((vp["cfg"], bi))
            if res is None:
                missing += 1
                continue
            lo = bi * nb
            s0 = max(b_start, lo)
            s1 = min(b_start + ncols, lo + res["mn"].shape[0])
            if s1 > s0:
                for f in fields:
                    arr[f][s0 - b_start:s1 - b_start] = res[f][s0 - lo:s1 - lo]
            sds.append(res["sd"])
        tb = b_start * k / fs_p
        span = ncols * k / fs_p
        all_ch = np.concatenate([p.rows[p.rows >= 0] for p in panels]) if panels else \
            np.zeros(0, int)
        if self.needs_autoscale and sds:
            self._do_autoscale(st, heat, arr, sds, all_ch)
        geo = dict(tb=tb, span=span, b_start=b_start, ncols=ncols, heat=heat,
                   complete=(missing == 0))
        for p in panels:
            self._render_panel(p, vp, arr, geo)
        if not self.play_btn.isChecked() or not missing:
            self.status.setText(
                f"{vp['mode']}{dict(shank=' + CAR', demux=' + global demux').get(vp['car'], '')}"
                f"  ·  {len(all_ch)} channels  ·  "
                f"{tb:.3f}-{tb + self.window:.3f} s"
                + (f"  ·  processing… ({missing} block{'s' if missing > 1 else ''})"
                   if missing else ""))
        if self.focus_ch is not None and not self.spike_panel.whole:
            if not self.play_btn.isChecked():
                self.spike_timer.start(200)          # restart: runs once you stop moving
            elif not self.spike_timer.isActive():
                self.spike_timer.start(400)          # during playback: at most ~2.5x per s
        return keys

    def _render_panel(self, p, vp, arr, g):
        self._hide_spk(p)
        st, sp, rows = vp["st"], self.spacing, p.rows
        valid = np.where(rows >= 0)[0]
        chans = rows[valid]
        ylo, yhi = p.vb.viewRange()[1]
        tb, span = g["tb"], g["span"]
        if g["heat"]:
            p.raster.hide()
            img = np.zeros((len(rows), g["ncols"]), np.float32)
            img[valid] = np.nan_to_num(arr["mean"][:, chans].T)
            lim = (self.heat_lim or 1.0) / self.gain
            p.image.setImage(img[::-1], levels=(-lim, lim), autoLevels=False)
            p.image.setRect(QtCore.QRectF(tb, -(len(rows) - 0.5) * sp, span, len(rows) * sp))
            p.image.show()
        else:
            p.image.hide()
            if st.is_probe:
                names = self._chan_colors(st)
                uniq = sorted(set(names[c] for c in chans))
                palette = [tuple(QtGui.QColor(c).getRgb()) for c in uniq]
                pos = {c: i for i, c in enumerate(uniq)}
                cidx = np.array([pos[names[c]] for c in chans], int)
            else:
                palette = [tuple(QtGui.QColor(GENERIC_COLOR).getRgb())]
                cidx = np.zeros(len(chans), int)
            if self.focus_ch is not None and st is self.st and self.focus_ch in chans:
                palette = palette + [tuple(QtGui.QColor(FOCUS_COLOR).getRgb())]
                cidx = cidx.copy()
                cidx[chans == self.focus_ch] = len(palette) - 1
            hpx = max(60, int(p.vb.height() * vp["dpr"]))
            img = self._raster_traces(p, vp, arr, chans, (-valid * sp).astype(np.float32),
                                      cidx, palette, ylo, yhi, hpx, g)
            p.raster.setImage(img, autoLevels=False, levels=None)
            p.raster.setRect(QtCore.QRectF(tb, ylo, span, yhi - ylo))
            p.raster.show()
        self._panel_overlays(p, tb, span, ylo, yhi)

    def _panel_overlays(self, p, tb, span, ylo, yhi):
        sp = self.spacing
        show_ttl = self.ttl_check.isChecked()
        for e, (rise, fall) in zip(self.rec.ttl, p.ttl):
            for arr_t, curve in [(e["rise"], rise), (e["fall"], fall)]:
                sel = arr_t[(arr_t >= tb) & (arr_t <= tb + span)][:1000] if show_ttl else []
                if len(sel) == 0:
                    curve.setData([], [])
                    continue
                xs = np.repeat(sel, 3)
                xs[2::3] = np.nan
                ys = np.tile([ylo, yhi, np.nan], len(sel))
                curve.setData(xs, ys, connect="finite")
        self._draw_spike_marks(p, tb, span)
        self._draw_unit_marks(p, tb, span)
        self._draw_toothy(p, tb, span)
        p.plot.setXRange(tb, tb + self.window, padding=0)
        for lab in p.labels:
            lab.setPos(tb, -(lab.row - 0.5) * sp)

    def _raster_traces(self, p, vp, arr, chans, offs, cidx, palette, ylo, yhi, H, g):
        """Rasterize traces; when only scrolled, shift the previous image and draw just the
        new columns (keeps playback and dragging smooth)."""
        b_start, ncols, complete = g["b_start"], g["ncols"], g["complete"]
        sig = (vp["cfg"], p.rows.tobytes(), float(self.spacing), float(ylo), float(yhi),
               H, ncols, len(palette), self.focus_ch, self.gain)
        rc = p.rc
        mn, mx = arr["mn"][:, chans], arr["mx"][:, chans]
        if self.gain != 1.0:
            mn, mx = mn * self.gain, mx * self.gain
        if rc is not None and rc["sig"] == sig and rc["complete"]:
            d = b_start - rc["b0"]
            if d == 0 and complete:
                return rc["img"]
            if 0 < d < ncols - 1:                       # scrolled forward
                c0 = ncols - d - 1
                part = rasterize(mn[c0:], mx[c0:], offs, cidx, palette, ylo, yhi, H)
                img = np.empty_like(rc["img"])
                img[:, :c0 + 1] = rc["img"][:, d:]
                img[:, c0 + 1:] = part[:, 1:]
                p.rc = dict(sig=sig, b0=b_start, img=img, complete=complete)
                return img
            if 0 < -d < ncols - 1:                      # scrolled back
                e = -d
                part = rasterize(mn[:e + 1], mx[:e + 1], offs, cidx, palette, ylo, yhi, H)
                img = np.empty_like(rc["img"])
                img[:, e:] = rc["img"][:, :ncols - e]
                img[:, :e] = part[:, :e]
                p.rc = dict(sig=sig, b0=b_start, img=img, complete=complete)
                return img
        img = rasterize(mn, mx, offs, cidx, palette, ylo, yhi, H)
        p.rc = dict(sig=sig, b0=b_start, img=img, complete=complete)
        return img

    def _do_autoscale(self, st, heat, arr, sds, chans):
        self.needs_autoscale = False
        sd = np.nanmedian(np.vstack(sds), axis=0)[chans]
        if heat:
            vals = np.abs(arr["mean"][:, chans])
            lim = float(np.nanpercentile(vals, 99)) if np.isfinite(vals).any() else 1.0
            self.heat_lim = lim or 1.0
            return
        if st.is_probe:
            good = sd[np.isfinite(sd) & (sd > 0)]
            new = 10.0 * float(np.median(good)) if len(good) else 100.0
        else:
            ptp = np.nanmax(arr["mx"][:, chans], axis=0) - np.nanmin(arr["mn"][:, chans], axis=0)
            ptp = ptp[np.isfinite(ptp)]
            new = 1.2 * float(ptp.max()) if len(ptp) and ptp.max() > 0 else 1.0
        new = float(f"{new:.2g}")
        self.spacing = new
        self.spacing_spin.blockSignals(True)
        self.spacing_spin.setValue(new)
        self.spacing_spin.blockSignals(False)
        self._set_ticks()
        self._reset_yrange()

    # ---------------- channel selection (probe map) / Toothy ----------------
    def _set_selection(self, chans):
        act = self._active_mask(self.st) if self.st is not None else None
        self.selection = set(int(c) for c in chans if act is None or act[int(c)])
        self.probe.show_selection(self.selection)
        self._update_selection_ui()

    def _update_selection_ui(self):
        n = len(self.selection)
        if n == 0 or self.st is None or not self.st.is_probe:
            self.sel_label.setText("Drag on the probe to select channels. Ctrl/Cmd or "
                                   "Shift adds more (again over a selected part: removes it), "
                                   "Alt/Option-drag = one column only, "
                                   "double-click = whole column, click = one site")
        else:
            ch = np.array(sorted(self.selection))
            sh = sorted(set(int(s) for s in self.st.shank[ch]))
            d = self.st.ypos[ch]
            self.sel_label.setText(f"<b>{n} selected</b> · shank {', '.join(map(str, sh))}"
                                   f" · {d.min():.0f}–{d.max():.0f} µm")
        self.toothy_btn.setEnabled(n >= 2)
        self.pick_btn.setEnabled(n > 0)
        self.clear_btn.setEnabled(n > 0)

    def _probe_rect(self, rect, mods, start=None):
        if _mod_column(mods) and start is not None:
            # Alt/Option-drag: only the electrode column where the drag started
            sc = self.probe.column_of(start)
            hit = set() if sc is None else set(
                self.probe.column_channels(*sc, rect.top(), rect.bottom()).tolist())
        else:
            hit = set(self.probe.channels_in(rect).tolist())
        if _mod_add(mods):
            self._set_selection(toggle_add(self.selection, hit))
        else:
            self._set_selection(hit)

    def _probe_point(self, pt, mods, double=False):
        if double:
            # double-click: the whole electrode column (Ctrl/Cmd or Shift adds)
            sc = self.probe.column_of(pt)
            if sc is None:
                return
            hit = set(self.probe.column_channels(*sc).tolist())
            if _mod_add(mods):
                self._set_selection(toggle_add(self.selection, hit))
            else:
                self._set_selection(hit)
            return
        ch = self.probe.nearest(pt)
        if ch is None:
            return
        self._set_selection(self.selection ^ {ch})

    def save_pick(self):
        """Keep the selected electrodes (per shank) for Probe setup."""
        import npx_recorder as nr
        st = self.st
        if st is None or not self.selection or not st.is_probe:
            return
        name = st.name.replace(" (live)", "")
        ptype = (self.settings.value(f"probe_type/{name}", "") or
                 (self._np_probe_type(name) if self._is_live_stream() else "") or
                 nr.stream_probe_type(st))
        chans = np.array(sorted(self.selection))
        picks = nr.load_picks(self.settings)
        entry = picks.setdefault(name, {"type": ptype, "shanks": {}})
        if entry.get("type") != ptype:                  # another probe type: start over
            entry.update(type=ptype, shanks={})
        sh = st.shank if st.shank is not None else np.zeros(st.nch, int)
        done = []
        for s_ in np.unique(sh[chans]):
            cc = chans[sh[chans] == s_]
            el = nr.channels_to_electrodes(st, cc, ptype)
            if not el:
                continue
            d = st.ypos[cc]
            entry["shanks"][str(int(s_))] = dict(
                electrodes=el, depth=f"{d.min():.0f}–{d.max():.0f}",
                when=time.strftime("%H:%M"))
            done.append(f"shank {int(s_)}: {len(el)}")
        nr.save_picks(self.settings, picks)
        allp = ", ".join(f"S{k} {len(v['electrodes'])}" for k, v in
                         sorted(entry["shanks"].items(), key=lambda kv: int(kv[0])))
        self.status.setText(f"Saved for the {name} recording - {'; '.join(done)}.  "
                            f"Picks now: {allp}  (Probe setup ▸ Picked in the viewer)")
        rec = getattr(self, "recorder", None)
        if rec is not None:
            rec.log(f"Pick saved for {name}: {'; '.join(done)}")

    def export_toothy(self):
        st = self.st
        if st is None or len(self.selection) < 2:
            return
        chans = np.array(sorted(self.selection))
        rev = self.reverse_check.isChecked()
        chans = chans[np.lexsort((st.eidx[chans], st.ypos[chans] if rev else -st.ypos[chans],
                                  st.shank[chans]))]
        default_dir = self.settings.value("export_dir", str(Path.home() / "Documents"))
        if not Path(default_dir).exists():
            default_dir = str(Path.home())
        base = re.sub(r"[^\w\-]+", "_", f"{self.rec.path.name}_{st.name}").strip("_")
        dlg = ToothyDialog(self, st, chans, self.t0, self.window, default_dir, base)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        out = Path(dlg.path_edit.text())
        if out.suffix.lower() not in (".mat", ".npy"):
            out = out.with_suffix(".mat")
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as ex:
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Cannot write to {out.parent}:\n{ex}")
            return
        self.settings.setValue("export_dir", str(out.parent))
        t0, t1 = dlg.time_range()
        fs_out, car = dlg.fs_out, dlg.car_check.isChecked()
        prog = QtWidgets.QProgressDialog("Exporting channels for Toothy…", "Cancel", 0, 1000, self)
        prog.setWindowModality(QtCore.Qt.WindowModal)
        prog.setMinimumDuration(0)
        state = {"cancel": False, "frac": 0.0}
        prog.canceled.connect(lambda: state.__setitem__("cancel", True))
        fut = self.export_pool.submit(
            export_lfp, st, chans, t0, t1, fs_out, car, out,
            progress=lambda f: state.__setitem__("frac", f),
            cancelled=lambda: state["cancel"])
        while not fut.done():
            prog.setValue(int(1000 * state["frac"]))
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
            QtCore.QThread.msleep(30)
        prog.close()
        try:
            n_out = fut.result()
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Export failed:\n{ex}")
            return
        if n_out is None:
            self.status.setText("Export cancelled.")
            return
        stem = out.with_suffix("")
        probe_path = Path(f"{stem}_probe.json")
        probe_path.write_text(json.dumps(probe_json(st, chans, name=f"{st.name} selection"),
                                         indent=2))
        info = dict(source=str(self.rec.path), format=self.rec.fmt, stream=st.name,
                    fs_original=st.fs, fs=fs_out, units="uV", t_start=t0, t_end=t1,
                    n_samples=int(n_out), car=car, data_file=out.name, probe_file=probe_path.name,
                    channels=[dict(column=i, name=st.ch_names[c], index=int(c),
                                   shank=int(st.shank[c]), depth_um=float(st.ypos[c]))
                              for i, c in enumerate(chans)])
        Path(f"{stem}_info.json").write_text(json.dumps(info, indent=2))
        how = ("fs and units are read from the file automatically" if out.suffix == ".mat"
               else f"enter sampling rate {fs_out:g} Hz and units uV when asked")
        opened = False
        if dlg.open_check.isChecked():
            try:
                opened = launch_toothy(self.settings, out, probe_path)
            except Exception as ex:
                QtWidgets.QMessageBox.warning(self, APP_NAME, f"Could not start Toothy:\n{ex}")
        QtWidgets.QMessageBox.information(
            self, APP_NAME,
            f"Exported {len(chans)} channels, {t1 - t0:.1f} s at {fs_out:g} Hz:\n\n"
            f"{out}\n{probe_path.name}  (probe geometry)\n{stem.name}_info.json  (details)\n\n"
            + ("Toothy is starting (it can take a few seconds). Its file dialogs open in this "
               f"folder and {probe_path.name} is set as the preferred probe. " if opened else "")
            + f"In Toothy's data ingestion: select {out.name} as the recording ({how}); "
            f"the probe is {probe_path.name}.")

    # ---------------- single-channel spike detection ----------------
    def _panel_clicked(self, p, pos):
        if self.st is None or not p.rows.size:
            return
        _, ch = p.row_of(pos.y(), self.spacing)
        if ch is None:
            return
        ps = self._pst(p)
        if ps is not self.st and self.rec is not None and ps in self.rec.streams:
            self.stream_combo.setCurrentIndex(self.rec.streams.index(ps))   # switch probe
            return
        self.set_focus(None if ch == self.focus_ch else ch)

    def set_focus(self, ch, render=True):
        self.focus_ch = ch
        self.spike_res = None
        self._spike_job += 1
        self.probe.show_focus(ch)
        st = self.st
        if ch is None or st is None:
            self.spike_dock.hide()
        else:
            loc = (f" · shank {st.shank[ch]} · {st.ypos[ch]:.0f} µm" if st.is_probe else "")
            self.spike_panel.title.setText(f"<b>{st.ch_names[ch]}</b>{loc}")
            self.spike_panel.show_result(st, None)
            self.spike_dock.show()
            if st.fs < 2 * SPIKE_BAND[0] * 10:
                self.spike_panel.stats.setText("Sampling rate too low for spike detection "
                                               "(use the AP stream).")
            elif not self.spike_panel.whole:
                self.spike_timer.start(10)
            else:
                self.spike_panel.stats.setText("Press <b>Run on whole recording</b>.")
        for p in self.panels:
            p.rc = None
        if render:
            self.schedule()

    def _spike_params_changed(self):
        if self.focus_ch is None:
            return
        self._spike_job += 1
        self.spike_res = None
        self.spike_panel.progress.hide()
        if self.spike_panel.whole:
            self.spike_panel.show_result(self.st, None)
            self.spike_panel.stats.setText("Press <b>Run on whole recording</b>.")
        else:
            self.spike_timer.start(50)
        self.schedule()

    def _spike_kwargs(self):
        return dict(car=self.car_mode,
                    **self.spike_panel.params())

    def _run_spikes_window(self):
        st, ch = self.st, self.focus_ch
        if st is None or ch is None or self.spike_panel.whole or st.fs < 6000:
            return
        self._spike_job += 1
        job = self._spike_job
        t0, t1 = self.t0, min(st.duration, self.t0 + self.window)
        kw = self._spike_kwargs()
        fut = self.spike_pool.submit(detect_spikes, st, ch, t0, t1, **kw)
        fut.add_done_callback(lambda f: self.spikes_done.emit(
            job, f.result() if not f.exception() else f.exception()))

    def _run_spikes_whole(self):
        st, ch = self.st, self.focus_ch
        if st is None or ch is None or st.fs < 6000:
            return
        if not self.spike_panel.whole:
            self.spike_panel.scope_combo.setCurrentIndex(1)
        self._spike_job += 1
        job = self._spike_job
        self.spike_panel.progress.setValue(0)
        self.spike_panel.progress.show()
        kw = self._spike_kwargs()
        fut = self.spike_pool.submit(
            detect_spikes, st, ch, 0.0, st.duration, max_waves=500,
            progress=lambda f: self.spikes_progress.emit(job, f),
            cancelled=lambda: job != self._spike_job, **kw)
        fut.add_done_callback(lambda f: self.spikes_done.emit(
            job, f.result() if not f.exception() else f.exception()))

    def _spikes_progress(self, job, frac):
        if job == self._spike_job:
            self.spike_panel.progress.setValue(int(1000 * frac))

    def _spikes_done(self, job, res):
        if job != self._spike_job or res is None:
            return
        self.spike_panel.progress.hide()
        if isinstance(res, Exception):
            self.spike_panel.stats.setText(f"Error: {res}")
            return
        res["whole"] = self.spike_panel.whole
        self.spike_res = res
        self.spike_panel.show_result(self.st, res)
        if not self.play_btn.isChecked():
            self.schedule()

    def _draw_spike_marks(self, p, tb, span):
        r, ch = self.spike_res, self.focus_ch
        if (r is None or ch is None or r["ch"] != ch or ch not in p.rows
                or self._pst(p) is not self.st
                or not self.spike_panel.marks_check.isChecked()):
            p.markers.setData([])
            p.thr_line.setData([], [])
            return
        row = int(np.where(p.rows == ch)[0][0])
        base = -row * self.spacing
        t = r["times"][(r["times"] >= tb) & (r["times"] <= tb + span)]
        p.markers.setData(t, np.full(len(t), base + 0.45 * self.spacing))
        mode = FILTERS[self.filter_combo.currentText()]
        if mode is not None and mode[0] >= 100 and r["car"] == (self.car_mode or "off"):
            levels = {"neg": [-r["thr"]], "pos": [r["thr"]], "both": [-r["thr"], r["thr"]]}
            xs, ys = [], []
            for lv in levels[r["polarity"]]:
                xs += [tb, tb + span, np.nan]
                ys += [base + lv * self.gain, base + lv * self.gain, np.nan]
            p.thr_line.setData(np.array(xs), np.array(ys), connect="finite")
        else:
            p.thr_line.setData([], [])

    def _export_spikes(self):
        r, st = self.spike_res, self.st
        if r is None or st is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "No spikes detected yet.")
            return
        ch = r["ch"]
        default_dir = self.settings.value("export_dir", str(Path.home() / "Documents"))
        name = re.sub(r"[^\w\-]+", "_", f"{self.rec.path.name}_{st.name}_{st.ch_names[ch]}_spikes")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export spike times", str(Path(default_dir) / f"{name}.csv"), "CSV (*.csv)")
        if not fn:
            return
        loc = (f"shank {st.shank[ch]}, depth {st.ypos[ch]:.0f} um" if st.is_probe else "")
        with open(fn, "w", newline="") as f:
            f.write(f"# {self.rec.path} | {st.name} | {st.ch_names[ch]} {loc}\n")
            f.write(f"# AP band {SPIKE_BAND[0]:g}-{SPIKE_BAND[1]:g} Hz, CAR={r['car']}, "
                    f"threshold {r['k_sd']:g} x SD = {r['thr']:.2f} uV ({r['polarity']}), "
                    f"dead time {r['dead_ms']:g} ms, range {r['t0']:.3f}-{r['t1']:.3f} s\n")
            f.write("time_s,amplitude_uV\n")
            for t, a in zip(r["times"], r["amps"]):
                f.write(f"{t:.6f},{a:.2f}\n")
        self.settings.setValue("export_dir", str(Path(fn).parent))
        self.status.setText(f"Saved {len(r['times'])} spike times to {fn}")

    # ---------------- hover / export ----------------
    def _mouse_moved(self, p, pos):
        if self.st is None or len(p.rows) == 0:
            return
        vb = p.vb
        if not vb.sceneBoundingRect().contains(pos):
            return
        pt = vb.mapSceneToView(pos)
        _, c = p.row_of(pt.y(), self.spacing)
        st = self._pst(p)
        if c is not None and st is not self.st:
            self.status.setText(f"t = {pt.x():.4f} s   {st.name}  {st.ch_names[c]}   "
                                f"depth {st.ypos[c]:.0f} µm   (click: make this probe the "
                                "current one)")
            return
        if c is not None:
            txt = f"t = {pt.x():.4f} s   {st.ch_names[c]}"
            if st.is_probe:
                txt += (f"   shank {st.shank[c]}   depth {st.ypos[c]:.0f} µm"
                        f"   electrode {st.eidx[c]}")
            r = self.all_spk.get(id(st))
            if r is not None:
                txt += f"   {r['rate'][c]:.1f} spikes/s"
            self.status.setText(txt + "   (click: spike detection)")
            self.probe.highlight(c)
        else:
            self.probe.highlight(None)

    def closeEvent(self, e):
        if not self._confirm_unsaved():
            e.ignore()
            return
        self.play_timer.stop()
        self._spike_job += 1
        if getattr(self, "recorder", None) is not None:
            self.recorder.shutdown()
        if self.live is not None:
            self.live.stop()
        self.live_timer.stop()
        self.live_pool.shutdown(wait=False, cancel_futures=True)
        self.disc_pool.shutdown(wait=False, cancel_futures=True)
        self.engine.shutdown()
        for pool in (self.scan_pool, self.spike_pool, self.export_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)

    def show_about(self):
        import PySide6
        QtWidgets.QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h3>{APP_NAME}</h3><p>Version <b>{APP_VERSION}</b></p>"
            "<p>Viewer, live display and recording control for Neuropixels recordings made "
            "with Open Ephys or SpikeGLX.</p>"
            f"<p><a href='{APP_URL}'>{APP_URL}</a></p>"
            f"<p style='color:gray'>Python {sys.version.split()[0]} · Qt {PySide6.__version__} "
            f"· numpy {np.__version__}<br>© Gergely Szarka · MIT License</p>")

    def save_png(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save view", "view.png",
                                                      "PNG (*.png)")
        if fn:
            self.centralWidget().grab().save(fn)


class ViewerApp(QtWidgets.QApplication):
    """Catches macOS 'open document' events (folder dropped on the app or Dock icon)."""
    def __init__(self, argv):
        super().__init__(argv)
        self.window = None
        self.pending = None

    def event(self, e):
        if e.type() == QtCore.QEvent.FileOpen:
            path = e.file() or e.url().toLocalFile()
            if path:
                if self.window is not None:
                    self.window.open_path(path)
                else:
                    self.pending = path
            return True
        return super().event(e)


def main():
    for stream in ("stdout", "stderr"):          # windowed builds have no console
        if getattr(sys, stream) is None:
            setattr(sys, stream, open(os.devnull, "w"))
    argv = sys.argv[1:]
    if "--version" in argv:
        print(f"{APP_NAME} {APP_VERSION}")
        return
    if "--selftest" in argv:
        i = argv.index("--selftest")
        report = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else None
        import npx_selftest
        sys.exit(npx_selftest.run(report))
    if sys.platform == "win32":   # own taskbar entry + icon instead of Python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PTE.NeuropixelsViewer")
        except Exception:
            pass
    app = ViewerApp(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(app_icon())
    args = [a for a in sys.argv[1:] if not a.startswith("-psn_")]   # macOS process serial no.
    w = MainWindow(args[0] if args else None)
    app.window = w
    w.show()
    if app.pending and not args:
        QtCore.QTimer.singleShot(0, lambda: w.open_path(app.pending))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
