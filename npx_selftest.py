"""Built-in self-test of Neuropixels Viewer.

    NeuropixelsViewer --selftest [report.txt]        (installed app)
    python npx_viewer.py --selftest [report.txt]     (from source)

Makes a small synthetic recording (Open Ephys and SpikeGLX formats) in a temporary folder
and runs the main parts of the program on it: loading, filters and references, TTL
events, analog -> TTL, spike detection (one channel and all channels), exports, sorting
preparation and curation, the probe/electrode model, the live-data path (a local
stand-in for the Open Ephys ZMQ Interface plugin) and the main window itself.

Exit code 0 = everything passed, 1 = something failed. The report lists every step.
The release build runs this on the built app before packaging the installers.
"""
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np


class _Report:
    def __init__(self, path):
        self.path = path
        self.lines = []
        self.failed = 0

    def say(self, text):
        self.lines.append(text)
        try:
            print(text, flush=True)
        except Exception:
            pass
        if self.path:
            try:
                Path(self.path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")
            except Exception:
                pass

    def check(self, name, fn):
        t = time.perf_counter()
        try:
            detail = fn()
            self.say(f"PASS  {name}  ({time.perf_counter() - t:.1f} s)"
                     + (f"  - {detail}" if detail else ""))
            return True
        except Exception as ex:
            self.failed += 1
            self.say(f"FAIL  {name}: {type(ex).__name__}: {ex}")
            for line in traceback.format_exc().rstrip().splitlines():
                self.say("      " + line)
            return False


def _expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _free_port_pair():
    """An even port p with p and p+1 free (data + heartbeat port of the ZMQ plugin)."""
    for _ in range(50):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        p -= p % 2
        ok = True
        for q in (p, p + 1):
            t = socket.socket()
            try:
                t.bind(("127.0.0.1", q))
            except OSError:
                ok = False
            finally:
                t.close()
        if ok and p > 1024:
            return p
    raise RuntimeError("no free port pair")


class _FakeZmqPlugin(threading.Thread):
    """Publishes data like the Open Ephys ZMQ Interface plugin (one message per channel per
    block, JSON header, float32 µV samples) and answers heartbeats on port + 1."""

    def __init__(self, port, data, fs, bv, stream="ProbeA", block=700):
        super().__init__(daemon=True)
        self.port, self.data, self.fs, self.bv = port, data, fs, bv
        self.stream, self.block = stream, block
        self.stop = threading.Event()
        self.sent = 0

    def run(self):
        import zmq
        ctx = zmq.Context.instance()
        pub = ctx.socket(zmq.PUB)
        pub.bind(f"tcp://127.0.0.1:{self.port}")
        rep = ctx.socket(zmq.REP)
        rep.bind(f"tcp://127.0.0.1:{self.port + 1}")
        t0 = time.monotonic()
        n, nch = self.data.shape
        pos, msg = 0, 0
        try:
            while not self.stop.is_set():
                while True:
                    try:
                        rep.recv(zmq.NOBLOCK)
                        rep.send(b"heartbeat received")
                    except zmq.Again:
                        break
                if pos + self.block > (time.monotonic() - t0) * self.fs:
                    time.sleep(0.002)
                    continue
                i = pos % (n - self.block)
                blk = self.data[i:i + self.block].astype(np.float32) * self.bv
                for ch in range(nch):
                    msg += 1
                    h = {"message_num": msg, "type": "data",
                         "content": {"stream": self.stream, "channel_num": ch,
                                     "channel_name": f"CH{ch}", "num_samples": self.block,
                                     "sample_num": pos, "sample_rate": self.fs},
                         "data_size": self.block * 4, "timestamp": int(time.time() * 1000)}
                    pub.send_multipart([b"DATA\0", json.dumps(h).encode(),
                                        np.ascontiguousarray(blk[:, ch]).tobytes()])
                if pos % int(self.fs) < self.block:          # a TTL edge every second
                    h = {"message_num": msg, "type": "event",
                         "content": {"stream": self.stream, "source_node": 100, "type": 3,
                                     "sample_num": pos}, "data_size": 10, "timestamp": 0}
                    pub.send_multipart([b"EVENT\0", json.dumps(h).encode(),
                                        bytes([0, 1]) + (1).to_bytes(8, "little")])
                pos += self.block
                self.sent = pos
        finally:
            pub.close(0)
            rep.close(0)


def run(report_path=None):
    rep = _Report(report_path)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    os.environ["NPXV_SETTINGS_ORG"] = "PTE-selftest"     # never touch the user's settings
    QtCore.QSettings("PTE-selftest", "NeuropixelsViewer").clear()

    import npx_viewer as nv
    rep.say(f"{nv.APP_NAME} {nv.APP_VERSION} self-test  ·  Python {sys.version.split()[0]}  ·  "
            f"{sys.platform}  ·  frozen={bool(getattr(sys, 'frozen', False))}")
    tmp = Path(tempfile.mkdtemp(prefix="npxv_selftest_"))
    S = {}

    def t_imports():
        import scipy.signal, pyqtgraph, zmq, PySide6           # noqa: F401
        import npx_sorting, npx_recorder, npx_live, npx_testdata  # noqa: F401
        return f"pyzmq {zmq.__version__}, PySide6 {PySide6.__version__}"

    def t_make():
        import npx_testdata
        oe, sg = npx_testdata.make(tmp / "data", seconds=4, units=30, seed=3, quiet=True)
        S["oe"], S["sg"] = oe, sg
        _expect((oe / "experiment1/recording1/structure.oebin").exists(), "no structure.oebin")
        return "4 s, 384 channels, both formats"

    def t_load_oe():
        found = nv.find_recordings(S["oe"])
        _expect(found, "nothing found")
        rec = found[0][1]()
        st = next(s for s in rec.streams if s.is_probe)
        _expect(st.nch == 384, f"{st.nch} channels")
        _expect(sorted(set(st.shank.tolist())) == [0, 1, 2, 3], "shanks")
        _expect(len(rec.streams) == 2, "ADC stream missing")
        _expect(len(rec.ttl) >= 1, "TTL events missing")
        S["rec"], S["st"] = rec, st
        return f"{len(rec.streams)} streams, {len(rec.ttl)} TTL lines, {st.duration:.1f} s"

    def t_load_sglx():
        found = nv.find_recordings(S["sg"])
        _expect(found, "nothing found")
        rec = found[0][1]()
        st = next(s for s in rec.streams if s.is_probe)
        _expect(st.nch == 384, f"{st.nch} channels")
        diff = np.abs(np.sort(st.ypos) - np.sort(S["st"].ypos)).max()
        _expect(diff < 1e-6, "SpikeGLX geometry differs from Open Ephys")
        S["sg_rec"] = rec
        return f"{len(rec.streams)} streams"

    def t_process():
        st = S["st"]
        out = []
        for mode in nv.FILTERS:
            for car in nv.REF_MODES:
                carv = None if car == "off" else car
                q = nv.proc_factor(st, mode)
                r = nv.process_block(st, mode, carv, q, 20, 0, 600)
                arr = r[0] if isinstance(r, tuple) else r
                vals = arr["mn"] if isinstance(arr, dict) else arr
                _expect(np.isfinite(np.asarray(vals, float)).all(), f"{mode}/{car} not finite")
                out.append(f"{mode.split()[0]}/{car}")
        return ", ".join(out)

    def t_analog():
        rec = S["rec"]
        adc = next(s for s in rec.streams if not s.is_probe)
        r = nv.analog_ttl(adc, 0)
        rise = r[0] if isinstance(r, tuple) else r["rise"]
        _expect(3 <= len(rise) <= 5, f"{len(rise)} photodiode edges (expected 4)")
        return f"{len(rise)} photodiode flashes found"

    def t_spikes():
        st = S["st"]
        sd = np.array([nv.channel_noise(st, c, "shank") for c in range(0, 384, 64)])
        _expect(np.all((sd > 3) & (sd < 40)), f"noise {sd}")
        r = nv.detect_all_spikes(st, 0.0, 2.0, "shank", 5.0, "neg")
        _expect(len(r["times"]) > 50, f"only {len(r['times'])} spikes")
        ch = int(np.argmax(r["rate"]))
        one = nv.detect_spikes(st, ch, 0.0, 2.0, "shank", 5.0, "neg")
        _expect(len(one["times"]) > 0, "no spikes on the busiest channel")
        S["allspk"] = r
        return (f"{len(r['times'])} spikes on all channels, {len(one['times'])} on "
                f"channel {ch}, noise {np.median(sd):.1f} µV")

    def t_exports():
        st = S["st"]
        chans = list(range(96))
        pj = nv.probe_json(st, chans)
        _expect("probes" in pj or "contact_positions" in json.dumps(pj), "probe json")
        out = tmp / "lfp_export.mat"
        nv.export_lfp(st, chans, 0.0, 2.0, 1000.0, "shank", str(out))
        _expect(out.exists() and out.stat().st_size > 1000, "LFP export missing")
        return f"{out.stat().st_size // 1024} kB .mat"

    def t_toothy():
        import npx_toothy
        st = S["st"]
        chans = [c for c in range(st.nch) if st.shank[c] == 1][:32]
        info = dict(source=str(S["rec"].path), format=S["rec"].fmt, stream=st.name,
                    fs=1000.0, t_start=1.0, t_end=3.0,
                    channels=[dict(column=i, name=st.ch_names[c], index=int(c),
                                   shank=int(st.shank[c]), depth_um=float(st.ypos[c]))
                              for i, c in enumerate(chans)])
        exp = tmp / "toothy_export"
        exp.mkdir()
        (exp / "sel_info.json").write_text(json.dumps(info))
        truth = npx_toothy.write_fake(exp / "toothy_output", info, n_ds=30, n_swr=12)
        res = npx_toothy.load_results(exp / "toothy_output")
        kinds = [e["kind"] for e in res["events"]]
        _expect(kinds.count("DS1") == truth["ds1"] and kinds.count("DS2") == truth["ds2"]
                and kinds.count("SWR") == 12, f"counts {kinds.count('DS1')}/{kinds.count('DS2')}")
        ds = [e for e in res["events"] if e["kind"].startswith("DS")]
        _expect(abs(ds[0]["t"] - (1.0 + truth["t"][0])) < 1e-3, "event time not shifted to the "
                "recording's time axis")
        _expect(all(e["shank"] == 1 for e in res["events"]), "shank mapping")
        _expect(res["channels"]["hilus"] == [chans[2]], f"hilus channel {res['channels']}")
        S["toothy"] = res
        return (f"{truth['ds1']} DS1, {truth['ds2']} DS2, 12 ripples, hilus channel "
                f"{st.ch_names[chans[2]]}")

    def t_sorting():
        import npx_sorting as ns
        opts = dict(stream=S["st"].name, exclude=[], highpass=300.0, car="shank",
                    artefact_uv=0.0, artefact_ms=1.0, aux=True, nblocks=0,
                    th_universal=9.0, th_learned=8.0)
        prep = tmp / "prepared"
        ns.prepare_for_sorting([("test", S["rec"])], prep, opts, log=lambda *a: None)
        _expect(ns.is_prepared(prep), "not marked as prepared")
        rec = ns.load_prepared(prep)
        st = rec.streams[0]
        # stand-in Kilosort output: one unit per 32 channels from the detected spikes
        r = S["allspk"]
        ks = prep / "kilosort4"
        ks.mkdir()
        nt = 61
        cl = (r["ch"] // 32).astype(np.int64)
        units = np.unique(cl)
        templ = np.zeros((int(units.max()) + 1, nt, st.nch), np.float32)
        for u in units:
            templ[u, 20:30, int(u) * 32] = -1.0
        np.save(ks / "spike_times.npy", r["samples"].astype(np.uint64))
        np.save(ks / "spike_clusters.npy", cl.astype(np.int32))
        np.save(ks / "spike_templates.npy", cl.astype(np.int32))
        np.save(ks / "amplitudes.npy", np.abs(r["amps"]).astype(np.float32))
        np.save(ks / "templates.npy", templ)
        np.save(ks / "channel_map.npy", np.arange(st.nch, dtype=np.int32))
        np.save(ks / "channel_positions.npy", np.column_stack([st.xpos, st.ypos]))
        (ks / "params.py").write_text(
            f"dat_path = '../continuous.bin'\nn_channels_dat = {st.nch}\ndtype = 'int16'\n"
            f"offset = 0\nsample_rate = {st.fs}\nhp_filtered = False\n")
        (ks / "cluster_KSLabel.tsv").write_text(
            "cluster_id\tKSLabel\n" + "".join(f"{u}\tgood\n" for u in units))
        rec = ns.load_prepared(prep)
        _expect(rec.sorting_dir is not None, "sorting folder not found")
        s = ns.Sorting(rec.sorting_dir, rec.streams[0])
        n0 = len(s.members)
        if n0 >= 2:
            a, b = sorted(s.members)[:2]
            s.merge([a, b])
            _expect(len(s.members) == n0 - 1, "merge")
            s.undo()
            _expect(len(s.members) == n0, "undo")
        s.set_label([sorted(s.members)[0]], "noise")
        s.save()
        _expect((rec.sorting_dir / "cluster_group.tsv").exists(), "cluster_group.tsv not saved")
        nb = prep / "kilosort4_colab.ipynb"
        return f"{n0} units, merge/undo/label/save ok" + (", Colab notebook" if any(
            prep.glob("*.ipynb")) or nb.exists() else "")

    def t_probe_model():
        import npx_recorder as nr
        out = []
        for t in ("Neuropixels 2.0 - Multishank", "Neuropixels 2.0 - Single Shank",
                  "Neuropixels 1.0"):
            m = nr.probe_model(t)
            sel = nr.resolve_selection(m, list(range(384)))
            _expect(len(set(m["channel"][sel].tolist())) == 384, f"{t}: channels")
            out.append(f"{m['kind']} {len(m['channel'])} el.")
        m = nr.probe_model("Neuropixels 2.0 - Multishank")
        st = S["st"]
        el = nr.channels_to_electrodes(st, list(range(st.nch)), "Neuropixels 2.0 - Multishank")
        _expect(len(el) == 384 and np.allclose(m["y"][el], st.ypos)
                and np.array_equal(m["shank"][el], st.shank),
                "electrode model does not match the recording's sites")
        f = tmp / "t.imro"
        nr.write_imro(f, m, el, "TIP")
        _expect(sorted(nr.read_imro(f)) == sorted(el), "IMRO round trip")
        return "; ".join(out) + "; IMRO round trip"

    def t_live():
        import npx_live
        _expect(npx_live.zmq is not None, "pyzmq missing")
        st = S["st"]
        raw = np.asarray(st.data[:int(st.fs * 2)])
        port = _free_port_pair()
        pub = _FakeZmqPlugin(port, raw, st.fs, float(st.bit_volts[0]))
        pub.start()
        sess = None
        try:
            time.sleep(0.3)
            found = npx_live.discover("127.0.0.1", ports=[port], timeout=1.0)
            _expect(found and found[0][1] == "ProbeA", f"discover: {found}")
            ready = []
            sess = npx_live.LiveSession("127.0.0.1", [port], None,
                                        on_ready=lambda r, role: ready.append(role))
            t_end = time.monotonic() + 15
            while time.monotonic() < t_end and (not ready or sess.probe.buffer.n < 20000):
                time.sleep(0.1)
            _expect(ready, "no live stream (no data received)")
            lst = sess.primary
            n = lst.data.n
            _expect(n >= 20000, f"only {n} samples received")
            got = lst.data[n - 3000:n]
            k = (np.arange(n - 3000, n)) % (raw.shape[0] - 700)
            same = np.mean(np.all(got == raw[k], axis=1))
            _expect(same > 0.9, f"received data differ from sent ({same:.0%} rows equal)")
            sess.update_offsets()
            proc = sess.proc_for(lst)
            proc.step("AP (300-6000 Hz)", "shank", 1, 20, 500)
            arr, b0 = proc.window(500, ("mn", "mx"))
            _expect(arr is not None and np.isfinite(arr["mn"][-50:]).all(), "live processing")
            return f"{n} samples, {sess.probe.dropped} dropped, TTL lines {len(sess.rec.ttl)}"
        finally:
            if sess is not None:
                sess.stop()
            pub.stop.set()
            pub.join(2)

    def t_gui():
        from PySide6 import QtCore as C
        w = nv.MainWindow(str(S["oe"]))
        w.resize(1400, 900)
        w.show()

        def wait_until(cond, sec):
            t_end = time.monotonic() + sec
            while time.monotonic() < t_end:
                app.processEvents()
                if cond():
                    return True
                time.sleep(0.01)
            return False
        try:
            _expect(wait_until(lambda: w.st is not None and w.panels and
                               w.panels[0].rc is not None, 40), "traces never drawn")
            _expect(not nv.app_icon().isNull(), "app icon not found in the bundle")
            steps = ["icon", "Open Ephys traces"]
            for name in ("LFP (1-300 Hz)", "Raw", "AP (300-6000 Hz)"):
                w.filter_combo.setCurrentText(name)
                for p in w.panels:
                    p.rc = None
                _expect(wait_until(lambda: w.panels[0].rc is not None, 30), f"{name} not drawn")
            steps.append("filters")
            w.split_check.setChecked(True)
            _expect(wait_until(lambda: len(w.panels) == 4 and all(
                p.rc is not None for p in w.panels), 30), "side-by-side shanks")
            steps.append("shanks side by side")
            w.view_combo.setCurrentIndex(1)
            _expect(wait_until(lambda: w.panels[0].image.image is not None, 30), "heatmap")
            w.view_combo.setCurrentIndex(0)
            steps.append("heatmap")
            if "toothy" in S:
                w.split_check.setChecked(False)
                w.toothy_res[w._toothy_key()] = S["toothy"]
                w._toothy_ui()
                w.goto(1.0, now=True)
                for p in w.panels:
                    p.rc = None
                _expect(wait_until(lambda: any(
                    p.__dict__.get("toothy_items", {}).get("DS1") is not None and
                    p.toothy_items["DS1"].xData is not None and len(p.toothy_items["DS1"].xData)
                    for p in w.panels), 30), "Toothy marks not drawn")
                w.show_toothy_table()
                _expect(w.toothy_dock.widget().table.rowCount() == len(S["toothy"]["events"]),
                        "Toothy events table")
                steps.append("Toothy marks + table")
            w.open_paths([str(S["sg"])])
            _expect(wait_until(lambda: w.rec is not None and w.rec.fmt.lower().startswith(
                "spikeglx") and w.panels[0].rc is not None, 40), "SpikeGLX traces")
            steps.append("SpikeGLX traces")
            w.toggle_recorder()
            app.processEvents()
            steps.append("recording panel")
            return ", ".join(steps)
        finally:
            w.close()
            app.processEvents()

    for name, fn in [("Packages", t_imports), ("Synthetic recording", t_make),
                     ("Open Ephys loading", t_load_oe), ("SpikeGLX loading", t_load_sglx),
                     ("Filters and references", t_process), ("Analog -> TTL", t_analog),
                     ("Spike detection", t_spikes), ("Exports (LFP, probe)", t_exports),
                     ("Toothy results import", t_toothy),
                     ("Sorting preparation and curation", t_sorting),
                     ("Probe / electrode model", t_probe_model),
                     ("Live data (ZMQ)", t_live), ("Main window", t_gui)]:
        if name not in ("Packages", "Synthetic recording") and "oe" not in S:
            rep.say(f"SKIP  {name} (no test recording)")
            rep.failed += 1
            continue
        if name in ("Filters and references", "Analog -> TTL", "Spike detection",
                    "Toothy results import",
                    "Exports (LFP, probe)", "Probe / electrode model", "Live data (ZMQ)",
                    "Sorting preparation and curation") and "st" not in S:
            rep.say(f"SKIP  {name} (recording did not load)")
            rep.failed += 1
            continue
        if name == "Sorting preparation and curation" and "allspk" not in S:
            rep.say(f"SKIP  {name} (spike detection failed)")
            rep.failed += 1
            continue
        rep.check(name, fn)

    if os.environ.get("NPXV_SELFTEST_FAIL"):          # to check that a failure stops a build
        rep.check("Forced failure (NPXV_SELFTEST_FAIL)", lambda: _expect(False, "forced"))
    shutil.rmtree(tmp, ignore_errors=True)
    rep.say("ALL PASSED" if rep.failed == 0 else f"{rep.failed} STEP(S) FAILED")
    return 0 if rep.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
