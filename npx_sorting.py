"""
Spike-sorting workflow for Neuropixels Viewer.

1. prepare_for_sorting(): concatenate recordings (Open Ephys or SpikeGLX), high-pass,
   per-shank median reference, artefact blanking, drop bad channels -> int16 .bin that
   Kilosort4 can read, plus probe file, recording.json (segments, TTL, geometry) and a
   ready-to-run Google Colab notebook.
2. load_prepared() / load_kilosort_folder(): open the prepared folder (or an existing
   Kilosort output folder) as a recording together with its sorting.
3. Sorting + CurationPanel: unit table, waveforms, correlograms, amplitudes, labelling,
   merge / split / undo, saved in Phy's file format (spike_clusters.npy, cluster_group.tsv).
"""
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import signal

import npx_viewer as nv

PREP_MARK = "npx_viewer_prepared"
LABEL_COLORS = {"good": "#3FBF6F", "mua": "#E8A33A", "noise": "#8A8A8A", "": "#C8CDD4"}
UNIT_COLORS = ["#FF4FD8", "#3FE0FF", "#FFE14D", "#9DFF4F", "#FF7A3F", "#B48CFF"]


# --------------------------------------------------------------------------
# 1. Preparation (CatGT-like) for Kilosort
# --------------------------------------------------------------------------
def probe_stream(rec, name=None):
    probes = [s for s in rec.streams if s.is_probe]
    for s in probes:
        if name is None or s.name == name:
            return s
    return probes[0] if probes else None      # e.g. Open Ephys "ProbeA" vs SpikeGLX "imec0.ap"


def aux_stream(rec):
    for s in rec.streams:
        if not s.is_probe:
            return s
    return None


def check_compatible(streams):
    a = streams[0]
    for s in streams[1:]:
        if s.nch != a.nch or abs(s.fs - a.fs) > 1e-6:
            return f"{s.name}: {s.nch} ch @ {s.fs:g} Hz differs from {a.nch} ch @ {a.fs:g} Hz"
        if not (np.allclose(s.ypos, a.ypos) and np.array_equal(s.shank, a.shank)):
            return "the recordings use different electrode selections (probe maps differ)"
    return None


def _prep_chunk(st, keep, i0, i1, hp, car, art_uv, art_ms):
    """Process samples [i0, i1) of one stream -> int16 (n, len(keep)), n_blanked."""
    fs = st.fs
    pad = int(0.05 * fs) if hp else 0
    a, b = max(0, i0 - pad), min(st.n_samples, i1 + pad)
    raw = np.asarray(st.data[a:b])
    off = nv.stream_offsets(st)
    sub = raw if len(keep) == raw.shape[1] else raw[:, keep]
    x = np.subtract(sub, off[keep], dtype=np.float32)
    if hp:
        sos = signal.butter(3, hp, btype="highpass", fs=fs, output="sos")
        if x.shape[0] > 30:
            x = signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    ref = nv.reference_groups(st, car)
    if ref is not None:
        groups = ref[keep]
        for s in np.unique(groups):
            cols = np.where(groups == s)[0]
            if len(cols) > 1:
                x[:, cols] -= np.median(x[:, cols], axis=1, keepdims=True)
    x = x[i0 - a:i1 - a]
    blanked = 0
    if art_uv:
        uv = np.median(np.abs(x[:, ::4]), axis=1) * float(np.median(st.bit_volts[keep]))
        bad = uv > art_uv
        if bad.any():
            w = max(1, int(art_ms * 1e-3 * fs))
            bad = np.convolve(bad.astype(np.int8), np.ones(2 * w + 1, np.int8), "same") > 0
            x[bad] = 0
            blanked = int(bad.sum())
    return np.clip(np.round(x), -32768, 32767).astype("<i2"), blanked


def kilosort_probe(st, keep):
    """Kilosort4 probe dict (json-able). Channel i of the .bin = keep[i]."""
    xp = st.xpos if st.xpos is not None else (st.eidx % 2) * 32.0
    return {"chanMap": list(range(len(keep))),
            "xc": [float(st.shank[c] * nv.SHANK_PITCH_UM + xp[c]) for c in keep],
            "yc": [float(st.ypos[c]) for c in keep],
            "kcoords": [float(st.shank[c]) for c in keep],
            "n_chan": len(keep)}


def prepare_for_sorting(sources, out_dir, opts, progress=None, cancelled=None, log=print):
    """sources: list of (label, Recording) in the order to concatenate.
    opts: stream, exclude (channel indices), highpass (Hz or 0), car, artefact_uv (0 = off),
          artefact_ms, aux (bool), nblocks, th_universal, th_learned.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    streams = [probe_stream(rec, opts.get("stream")) for _, rec in sources]
    if any(s is None for s in streams):
        raise ValueError("Every recording needs the selected probe stream.")
    err = check_compatible(streams)
    if err:
        raise ValueError(f"Cannot concatenate: {err}")
    st0 = streams[0]
    keep = np.array([c for c in range(st0.nch) if c not in set(opts.get("exclude", []))], int)
    total = sum(s.n_samples for s in streams)
    chunk = int(5 * st0.fs)
    pool = ThreadPoolExecutor(nv.N_WORKERS)
    segments, done, blanked_total = [], 0, 0
    t_start = time.time()
    try:
        with open(out / "continuous.bin", "wb") as f:
            start = 0
            for (label, rec), st in zip(sources, streams):
                log(f"{label}: {st.duration:.1f} s")
                jobs = [(i, min(st.n_samples, i + chunk)) for i in range(0, st.n_samples, chunk)]
                it = pool.map(lambda ij: _prep_chunk(st, keep, ij[0], ij[1], opts["highpass"],
                                                     opts["car"], opts["artefact_uv"],
                                                     opts["artefact_ms"]), jobs)
                for (i0, i1), (y, nbl) in zip(jobs, it):
                    if cancelled is not None and cancelled():
                        raise InterruptedError
                    y.tofile(f)
                    blanked_total += nbl
                    done += i1 - i0
                    if progress:
                        progress(done / total)
                segments.append(dict(label=label, source=str(rec.path), format=rec.fmt,
                                     stream=st.name, start_sample=start,
                                     n_samples=int(st.n_samples),
                                     start_s=start / st0.fs, duration_s=st.duration))
                start += st.n_samples
    except InterruptedError:
        pool.shutdown(wait=False, cancel_futures=True)
        return None
    pool.shutdown(wait=True)

    # TTL events on the concatenated time axis (each stream on its own clock)
    ttl = {}
    for seg, (label, rec) in zip(segments, sources):
        for e in rec.ttl:
            key = (e["stream"], e["name"], int(e["line"]))
            d = ttl.setdefault(key, dict(stream=e["stream"], name=e["name"], line=int(e["line"]),
                                         rise=[], fall=[]))
            d["rise"] += (np.asarray(e["rise"]) + seg["start_s"]).round(6).tolist()
            d["fall"] += (np.asarray(e["fall"]) + seg["start_s"]).round(6).tolist()

    # analog/aux stream (photodiode, triggers) concatenated unchanged
    aux_info = None
    if opts.get("aux"):
        auxs = [aux_stream(rec) for _, rec in sources]
        if all(a is not None for a in auxs) and len({(a.nch, a.fs) for a in auxs}) == 1:
            log("Copying analog inputs (aux.bin)…")
            aux_segs, a_start = [], 0
            with open(out / "aux.bin", "wb") as f:
                for a in auxs:
                    for i in range(0, a.n_samples, int(20 * a.fs)):
                        np.asarray(a.data[i:i + int(20 * a.fs)]).astype("<i2").tofile(f)
                    aux_segs.append(dict(start_sample=a_start, n_samples=int(a.n_samples)))
                    a_start += a.n_samples
            a = auxs[0]
            aux_info = dict(file="aux.bin", name=a.name, fs=a.fs, n_channels=a.nch,
                            names=list(a.ch_names), bit_volts=[float(v) for v in a.bit_volts],
                            units=a.units, segments=aux_segs)
        else:
            log("Analog inputs not copied (missing or different in some recordings).")

    xp = st0.xpos if st0.xpos is not None else (st0.eidx % 2) * 32.0
    info = {
        PREP_MARK: 1,
        "name": out.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_file": "continuous.bin", "dtype": "int16",
        "fs": st0.fs, "n_channels": int(len(keep)), "units": st0.units,
        "probe_gen": nv.probe_generation(st0),
        "channels": [dict(name=st0.ch_names[c], source_index=int(c), shank=int(st0.shank[c]),
                          x=float(xp[c]), y=float(st0.ypos[c]), eidx=int(st0.eidx[c]),
                          readout=int(st0.readout[c]) if st0.readout is not None else int(c),
                          bit_volts=float(st0.bit_volts[c])) for c in keep],
        "excluded": [dict(name=st0.ch_names[c], source_index=int(c))
                     for c in sorted(set(range(st0.nch)) - set(keep.tolist()))],
        "segments": segments,
        "ttl": list(ttl.values()),
        "aux": aux_info,
        "preprocessing": dict(highpass_hz=opts["highpass"], reference=opts["car"] or "off",
                              artefact_blanking_uv=opts["artefact_uv"],
                              artefact_window_ms=opts["artefact_ms"],
                              samples_blanked=blanked_total),
        "kilosort": dict(nblocks=opts["nblocks"], Th_universal=opts["th_universal"],
                         Th_learned=opts["th_learned"]),
    }
    (out / "recording.json").write_text(json.dumps(info, indent=1))
    (out / "probe_ks.json").write_text(json.dumps(kilosort_probe(st0, keep)))
    write_colab_notebook(out / "run_kilosort4.ipynb", info, opts)
    log(f"Done in {time.time() - t_start:.0f} s: {total / st0.fs:.1f} s, {len(keep)} channels, "
        f"{(out / 'continuous.bin').stat().st_size / 1e9:.2f} GB"
        + (f", {blanked_total / st0.fs * 1000:.0f} ms blanked as artefact" if blanked_total else ""))
    return info


def write_colab_notebook(path, info, opts):
    name = info["name"]
    settings = {"n_chan_bin": info["n_channels"], "fs": info["fs"], "batch_size": 60000,
                "nblocks": opts["nblocks"], "Th_universal": opts["th_universal"],
                "Th_learned": opts["th_learned"]}

    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s}

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s}

    cells = [
        md(f"# Kilosort4 for `{name}`\n\n"
           "Made by Neuropixels Viewer. Steps:\n"
           f"1. Upload the whole `{name}` folder to Google Drive, e.g. to "
           f"`MyDrive/kilosort/{name}` (if it is somewhere else, change `DATA_DIR` below).\n"
           "2. *Runtime → Change runtime type → GPU* (T4 is fine).\n"
           "3. *Runtime → Run all*. Results are written to `kilosort4/` inside the folder.\n"
           "4. Download the `kilosort4` folder (or sync Drive) next to `continuous.bin` and "
           "open the folder in Neuropixels Viewer to curate."),
        code("!nvidia-smi -L"),
        code("from google.colab import drive\ndrive.mount('/content/drive')"),
        code("!pip install -q kilosort"),
        code(f"DATA_DIR = '/content/drive/MyDrive/kilosort/{name}'   # <- change if needed\n"
             "COPY_TO_LOCAL_DISK = True   # faster: copy the .bin to the Colab VM first\n"
             f"SETTINGS = {json.dumps(settings)}\n"
             f"DO_CAR = {not opts['car']}   # median reference already applied: "
             f"{bool(opts['car'])}"),
        code("import shutil, time\nfrom pathlib import Path\nfrom kilosort import run_kilosort, io\n"
             "d = Path(DATA_DIR)\nassert (d / 'continuous.bin').exists(), f'continuous.bin not found in {d}'\n"
             "probe = io.load_probe(d / 'probe_ks.json')\n"
             "work = Path('/content/ks_work'); work.mkdir(exist_ok=True)\n"
             "if COPY_TO_LOCAL_DISK:\n"
             "    t = time.time(); shutil.copy(d / 'continuous.bin', work / 'continuous.bin')\n"
             "    print(f'copied in {time.time() - t:.0f} s'); fn = work / 'continuous.bin'\n"
             "else:\n    fn = d / 'continuous.bin'\n"
             "res_local = work / 'kilosort4'\n"
             "run_kilosort(settings=SETTINGS, probe=probe, filename=fn, results_dir=res_local,\n"
             "             do_CAR=DO_CAR)\n"),
        code("# write the results next to continuous.bin on Drive, with a relative dat_path for Phy\n"
             "import re\nout = d / 'kilosort4'\nif out.exists(): shutil.rmtree(out)\n"
             "shutil.copytree(res_local, out)\n"
             "p = out / 'params.py'\n"
             "p.write_text(re.sub(r\"dat_path = .*\", \"dat_path = '../continuous.bin'\", p.read_text()))\n"
             "import numpy as np, pandas as pd\n"
             "lab = pd.read_csv(out / 'cluster_KSLabel.tsv', sep='\\t')\n"
             "print(len(lab), 'units,', (lab.KSLabel == 'good').sum(), 'labelled good by Kilosort')\n"
             "print('Results in', out)"),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    Path(path).write_text(json.dumps(nb, indent=1))


# --------------------------------------------------------------------------
# 2. Opening prepared folders and Kilosort output
# --------------------------------------------------------------------------
def is_prepared(path):
    p = Path(path) / "recording.json"
    if not p.exists():
        return False
    try:
        return PREP_MARK in json.loads(p.read_text())
    except Exception:
        return False


def find_sorting_dir(folder):
    folder = Path(folder)
    for cand in [folder / "kilosort4", *sorted(folder.glob("*")), folder]:
        if cand.is_dir() and (cand / "spike_times.npy").exists():
            return cand
    return None


def load_prepared(folder):
    folder = Path(folder)
    info = json.loads((folder / "recording.json").read_text())
    n = int(info["n_channels"])
    path = folder / info.get("data_file", "continuous.bin")
    ns = path.stat().st_size // (2 * n)
    data = np.memmap(path, dtype="<i2", mode="r", shape=(ns, n))
    ch = info["channels"]
    st = nv.Stream(name="probe (prepared)", fs=float(info["fs"]), data=data, first_sample=0,
                   ch_names=[c["name"] for c in ch],
                   bit_volts=np.array([c["bit_volts"] for c in ch], np.float32),
                   units=info.get("units", "µV"),
                   ypos=np.array([c["y"] for c in ch], float),
                   eidx=np.array([c["eidx"] for c in ch], int),
                   shank=np.array([c["shank"] for c in ch], int),
                   xpos=np.array([c["x"] for c in ch], float),
                   readout=np.array([c.get("readout", c["source_index"]) for c in ch], int),
                   probe_gen=info.get("probe_gen", ""))
    rec = nv.Recording(path=folder, fmt="Prepared")
    rec.streams.append(st)
    aux = info.get("aux")
    if aux and (folder / aux["file"]).exists():
        na = int(aux["n_channels"])
        nsa = (folder / aux["file"]).stat().st_size // (2 * na)
        rec.streams.append(nv.Stream(
            name=aux["name"], fs=float(aux["fs"]),
            data=np.memmap(folder / aux["file"], dtype="<i2", mode="r", shape=(nsa, na)),
            first_sample=0, ch_names=aux["names"],
            bit_volts=np.array(aux["bit_volts"], np.float32), units=aux.get("units", "V")))
    for e in info.get("ttl", []):
        rec.ttl.append(dict(stream=e["stream"], name=e["name"], line=e["line"],
                            rise=np.array(e["rise"]), fall=np.array(e["fall"])))
    rec.segments = info.get("segments", [])
    rec.prep_info = info
    rec.sorting_dir = find_sorting_dir(folder)
    return rec


def read_params(ks_dir):
    params = {}
    p = Path(ks_dir) / "params.py"
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"\s*(\w+)\s*=\s*(.+)", line)
            if m:
                v = m.group(2).strip()
                try:
                    params[m.group(1)] = eval(v, {"__builtins__": {}}, {"True": True, "False": False})
                except Exception:
                    params[m.group(1)] = v.strip("'\"")
    return params


def load_kilosort_folder(ks_dir):
    """Open an existing Kilosort output folder (e.g. from the CatGT + Kilosort pipeline):
    the raw data comes from params.py dat_path (SpikeGLX .bin with .meta when available)."""
    ks_dir = Path(ks_dir)
    if is_prepared(ks_dir.parent):
        return load_prepared(ks_dir.parent)
    params = read_params(ks_dir)
    dat = params.get("dat_path")
    if isinstance(dat, (list, tuple)):
        dat = dat[0] if dat else None
    cands = []
    if dat:
        dp = Path(dat)
        cands += [dp if dp.is_absolute() else ks_dir / dp, ks_dir / dp.name, ks_dir.parent / dp.name]
    cands += sorted(ks_dir.parent.glob("*.ap.bin")) + sorted(ks_dir.glob("*.ap.bin"))
    bin_path = next((c for c in cands if c.exists()), None)
    if bin_path is None:
        raise FileNotFoundError(
            f"The raw data file of this sorting was not found (params.py dat_path = {dat}).\n"
            "Put the .bin (and .meta) next to the Kilosort folder.")
    if bin_path.with_suffix(".meta").exists() and nv._sglx_kind(bin_path.with_suffix(".meta")):
        rec = nv.load_spikeglx([bin_path.with_suffix(".meta")])
    else:
        n = int(params.get("n_channels_dat", 0))
        fs = float(params.get("sample_rate", 30000))
        ns = bin_path.stat().st_size // (2 * n)
        data = np.memmap(bin_path, dtype="<i2", mode="r", shape=(ns, n))
        cm = np.load(ks_dir / "channel_map.npy").ravel()
        pos = np.load(ks_dir / "channel_positions.npy")
        sh_f = ks_dir / "channel_shanks.npy"
        sh = np.load(sh_f).astype(int) if sh_f.exists() else np.zeros(len(cm), int)
        ypos, xpos, shank = np.zeros(n), np.zeros(n), np.zeros(n, int)
        ypos[cm], shank[cm] = pos[:, 1], sh
        xpos[cm] = pos[:, 0] - sh * nv.SHANK_PITCH_UM
        st = nv.Stream(name=bin_path.stem, fs=fs, data=data, first_sample=0,
                       ch_names=[f"CH{i}" for i in range(n)], bit_volts=np.ones(n, np.float32),
                       units="bits", ypos=ypos, eidx=np.arange(n), shank=shank, xpos=xpos)
        rec = nv.Recording(path=ks_dir.parent, fmt="Kilosort")
        rec.streams.append(st)
    rec.sorting_dir = ks_dir
    return rec


# --------------------------------------------------------------------------
# 3. Sorting model (Phy-compatible files)
# --------------------------------------------------------------------------
def read_tsv(path, col):
    out = {}
    path = Path(path)
    if path.exists():
        lines = path.read_text().splitlines()
        if lines:
            hdr = lines[0].split("\t")
            j = hdr.index(col) if col in hdr else 1
            for line in lines[1:]:
                parts = line.split("\t")
                if len(parts) > j:
                    try:
                        out[int(parts[0])] = parts[j].strip()
                    except ValueError:
                        pass
    return out


class Sorting:
    def __init__(self, ks_dir, st):
        self.dir = Path(ks_dir)
        self.st = st
        params = read_params(ks_dir)
        self.fs = float(params.get("sample_rate", st.fs))
        self.times = np.load(self.dir / "spike_times.npy").ravel().astype(np.int64)
        f = self.dir / "spike_clusters.npy"
        self.clusters = np.load(f if f.exists() else self.dir / "spike_templates.npy").ravel()
        self.clusters = self.clusters.astype(np.int64)
        tf = self.dir / "spike_detection_templates.npy"
        self.templ_of = np.load(tf if tf.exists() else self.dir / "spike_templates.npy").ravel()
        f = self.dir / "amplitudes.npy"
        self.amps = (np.load(f).ravel().astype(np.float32) if f.exists()
                     else np.ones(len(self.times), np.float32))
        self.templates = np.load(self.dir / "templates.npy", mmap_mode="r")
        self.chan_map = np.load(self.dir / "channel_map.npy").ravel().astype(int)
        self.labels = {k: v for k, v in read_tsv(self.dir / "cluster_group.tsv", "group").items()}
        if not self.labels:
            self.labels = read_tsv(self.dir / "cluster_KSLabel.tsv", "KSLabel")
        self.ks_labels = read_tsv(self.dir / "cluster_KSLabel.tsv", "KSLabel")
        self.contam = {k: float(v) for k, v in
                       read_tsv(self.dir / "cluster_ContamPct.tsv", "ContamPct").items()
                       if _isfloat(v)}
        order = np.argsort(self.clusters, kind="stable")
        ids, starts = np.unique(self.clusters[order], return_index=True)
        self.members = {int(c): np.sort(idx) for c, idx in zip(ids, np.split(order, starts[1:]))}
        self.duration = max(st.n_samples / st.fs, (self.times.max() + 1) / self.fs if len(self.times) else 0)
        self.undo_stack = []
        self.dirty = False
        self._peak_cache = {}
        self.colors = {}
        cf = self.dir / "unit_colors.json"
        if cf.exists():
            try:
                self.colors = {int(k): v for k, v in json.loads(cf.read_text()).items()}
            except Exception:
                self.colors = {}
        self.next_id = int(self.clusters.max()) + 1 if len(self.clusters) else 0

    # ---- per-unit properties
    def ids(self):
        return sorted(self.members)

    def spike_times_s(self, cid):
        return self.times[self.members[cid]] / self.fs

    def peak_channel(self, cid):
        """Recording channel with the largest template amplitude (dominant template)."""
        if cid in self._peak_cache:
            return self._peak_cache[cid]
        t = self.templ_of[self.members[cid]]
        tid = int(np.bincount(t).argmax()) if len(t) else 0
        tid = min(tid, self.templates.shape[0] - 1)
        w = np.asarray(self.templates[tid])
        ptp = w.max(axis=0) - w.min(axis=0)
        ch = int(self.chan_map[int(np.argmax(ptp))])
        self._peak_cache[cid] = ch
        return ch

    def isi_violation(self, cid, ms=1.5):
        t = self.times[self.members[cid]]
        if len(t) < 2:
            return 0.0
        return 100.0 * float(np.mean(np.diff(t) < ms * 1e-3 * self.fs))

    def row(self, cid):
        idx = self.members[cid]
        ch = self.peak_channel(cid)
        st = self.st
        return dict(id=cid, label=self.labels.get(cid, ""), n=len(idx),
                    rate=len(idx) / max(self.duration, 1e-9),
                    amp=float(np.median(self.amps[idx])) if len(idx) else 0.0,
                    ch=ch, shank=int(st.shank[ch]) if st.shank is not None else 0,
                    depth=float(st.ypos[ch]) if st.ypos is not None else 0.0,
                    isi=self.isi_violation(cid), ks=self.ks_labels.get(cid, ""),
                    contam=self.contam.get(cid, float("nan")))

    def set_colors(self, cids, color):
        for c in cids:
            if color:
                self.colors[int(c)] = color
            else:
                self.colors.pop(int(c), None)
        try:
            (self.dir / "unit_colors.json").write_text(json.dumps(
                {str(k): v for k, v in sorted(self.colors.items())}, indent=1))
        except OSError:
            pass

    # ---- edits (with undo)
    def set_label(self, cids, label):
        old = {c: self.labels.get(c, "") for c in cids}
        for c in cids:
            if label:
                self.labels[c] = label
            else:
                self.labels.pop(c, None)
        self.undo_stack.append(("label", old))
        self.dirty = True

    def merge(self, cids):
        cids = [c for c in cids if c in self.members]
        if len(cids) < 2:
            return None
        new = self.next_id
        self.next_id += 1
        parts = {c: self.members.pop(c) for c in cids}
        self.members[new] = np.sort(np.concatenate(list(parts.values())))
        self.clusters[self.members[new]] = new
        old_labels = {c: self.labels.pop(c, "") for c in cids}
        self.undo_stack.append(("merge", new, parts, old_labels))
        self.dirty = True
        return new

    def split(self, cid, spike_idx):
        """Move spikes (global spike indices) of cluster cid into a new cluster."""
        idx = self.members[cid]
        moved = np.intersect1d(idx, spike_idx)
        if len(moved) == 0 or len(moved) == len(idx):
            return None
        new = self.next_id
        self.next_id += 1
        self.members[cid] = np.setdiff1d(idx, moved)
        self.members[new] = moved
        self.clusters[moved] = new
        self._peak_cache.pop(cid, None)
        self.undo_stack.append(("split", cid, new, moved))
        self.dirty = True
        return new

    def undo(self):
        if not self.undo_stack:
            return None
        op = self.undo_stack.pop()
        if op[0] == "label":
            for c, lab in op[1].items():
                if lab:
                    self.labels[c] = lab
                else:
                    self.labels.pop(c, None)
            touched = list(op[1])
        elif op[0] == "merge":
            _, new, parts, old_labels = op
            self.members.pop(new, None)
            self.labels.pop(new, None)
            for c, idx in parts.items():
                self.members[c] = idx
                self.clusters[idx] = c
                if old_labels.get(c):
                    self.labels[c] = old_labels[c]
            touched = list(parts)
        else:
            _, cid, new, moved = op
            self.members[cid] = np.sort(np.concatenate([self.members[cid], moved]))
            self.members.pop(new, None)
            self.labels.pop(new, None)
            self.clusters[moved] = cid
            self._peak_cache.pop(cid, None)
            touched = [cid]
        self.dirty = True
        return touched

    def save(self):
        orig = self.dir / "spike_clusters_original.npy"
        cur = self.dir / "spike_clusters.npy"
        if not orig.exists() and cur.exists():
            shutil.copy(cur, orig)
        np.save(cur, self.clusters.astype(np.int32))
        with open(self.dir / "cluster_group.tsv", "w") as f:
            f.write("cluster_id\tgroup\n")
            for c in self.ids():
                if self.labels.get(c):
                    f.write(f"{c}\t{self.labels[c]}\n")
        self.dirty = False

    def fix_params_for_phy(self, bin_path):
        """Point params.py dat_path at the local binary so Phy can open this folder."""
        p = self.dir / "params.py"
        if not p.exists() or bin_path is None:
            return False
        txt = p.read_text()
        dat = read_params(self.dir).get("dat_path")
        dat = dat[0] if isinstance(dat, (list, tuple)) and dat else dat
        if dat and ((self.dir / str(dat)).exists() or Path(str(dat)).exists()):
            return False
        try:
            rel = Path(bin_path).resolve().relative_to(self.dir.resolve().parent)
            new = f"../{rel.as_posix()}"
        except ValueError:
            new = Path(bin_path).resolve().as_posix()
        bak = self.dir / "params_original.py"
        if not bak.exists():
            bak.write_text(txt)
        p.write_text(re.sub(r"dat_path\s*=.*", f"dat_path = r'{new}'", txt))
        return True

    # ---- data for views
    def waveforms(self, cid, chans, n=80, pre=30, post=50, seed=0):
        """Snippets (n, pre+post, len(chans)) in µV from the recording, AP band."""
        st = self.st
        idx = self.members[cid]
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(idx, size=min(n, len(idx)), replace=False)) if len(idx) else idx
        t = self.times[pick]
        t = t[(t - pre - 60 >= 0) & (t + post + 60 < st.n_samples)]
        if len(t) == 0:
            return np.zeros((0, pre + post, len(chans)), np.float32)
        sos = nv._sos(300.0, min(6000.0, 0.45 * st.fs), st.fs)
        out = np.empty((len(t), pre + post, len(chans)), np.float32)
        off = nv.stream_offsets(st)
        for i, s in enumerate(t):
            x = (np.asarray(st.data[s - pre - 60:s + post + 60])[:, chans].astype(np.float32)
                 - off[chans]) * st.bit_volts[chans]
            x = signal.sosfiltfilt(sos, x, axis=0)
            out[i] = x[60:60 + pre + post]
        return out

    def correlogram(self, a, b, win_ms=50.0, bin_ms=1.0, max_spikes=30000):
        ta = self.times[self.members[a]] / self.fs * 1000.0
        tb = self.times[self.members[b]] / self.fs * 1000.0
        if len(ta) > max_spikes:
            ta = np.sort(np.random.default_rng(0).choice(ta, max_spikes, replace=False))
        edges = np.arange(-win_ms, win_ms + bin_ms / 2, bin_ms)
        cnt = np.searchsorted(tb, ta[:, None] + edges[None, :])
        h = np.diff(cnt, axis=1).sum(axis=0).astype(float)
        if a == b:
            h[np.argmin(np.abs(edges[:-1] + bin_ms / 2))] = 0   # remove self-pairs at 0 lag
        return edges, h


def _isfloat(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def export_units(sorting, rec, path, labels=("good",)):
    """Spike times per unit for analysis: .npz (+ units.csv summary)."""
    path = Path(path)
    ids = [c for c in sorting.ids() if not labels or sorting.labels.get(c, "") in labels]
    rows = [sorting.row(c) for c in ids]
    sel = np.concatenate([sorting.members[c] for c in ids]) if ids else np.zeros(0, int)
    sel = np.sort(sel)
    t = sorting.times[sel] / sorting.fs
    clu = sorting.clusters[sel]
    segs = getattr(rec, "segments", []) or []
    seg_idx = np.zeros(len(t), int)
    t_in_seg = t.copy()
    if segs:
        starts = np.array([s["start_s"] for s in segs])
        seg_idx = np.searchsorted(starts, t, side="right") - 1
        t_in_seg = t - starts[seg_idx]
    np.savez(path, spike_times_s=t, spike_clusters=clu, segment=seg_idx,
             spike_times_in_segment_s=t_in_seg,
             unit_ids=np.array(ids), unit_labels=np.array([r["label"] for r in rows]),
             unit_depth_um=np.array([r["depth"] for r in rows]),
             unit_shank=np.array([r["shank"] for r in rows]),
             unit_peak_channel=np.array([r["ch"] for r in rows]),
             segment_labels=np.array([s.get("label", "") for s in segs]),
             segment_start_s=np.array([s["start_s"] for s in segs]) if segs else np.zeros(0),
             fs=sorting.fs)
    with open(path.with_name(path.stem + "_units.csv"), "w") as f:
        f.write("unit_id,label,n_spikes,rate_hz,amplitude,peak_channel,shank,depth_um,isi_viol_pct\n")
        for r in rows:
            f.write(f"{r['id']},{r['label']},{r['n']},{r['rate']:.3f},{r['amp']:.2f},"
                    f"{r['ch']},{r['shank']},{r['depth']:.0f},{r['isi']:.2f}\n")
    return len(ids), len(t)


# --------------------------------------------------------------------------
# GUI: preparation dialog
# --------------------------------------------------------------------------
class PrepareDialog(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Prepare for spike sorting (Kilosort4 on Colab)")
        self.resize(640, 640)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "<b>Recordings to concatenate</b> (in this order; drag to reorder). "
            "All must use the same probe settings."))
        self.list = QtWidgets.QListWidget()
        self.list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        v.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Add recordings from folders…")
        b_add.clicked.connect(self._add_folder)
        b_rm = QtWidgets.QPushButton("Remove")
        b_rm.clicked.connect(lambda: [self.list.takeItem(self.list.row(i))
                                      for i in self.list.selectedItems()])
        row.addWidget(b_add)
        row.addWidget(b_rm)
        row.addStretch(1)
        v.addLayout(row)
        for label, loader in win.recordings:
            if "[Prepared]" in label:
                continue
            self._add_item(label, loader, checked=True)

        form = QtWidgets.QFormLayout()
        self.hp_spin = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=1000, value=300,
                                                suffix=" Hz")
        self.hp_spin.setToolTip("High-pass filter (0 = off). Kilosort high-passes again anyway.")
        self.car_check = QtWidgets.QComboBox()
        self.car_check.addItem("Median per shank (like CatGT -gblcar)", "shank")
        self.car_check.addItem("Global demux (like CatGT -gbldmx)", "demux")
        self.car_check.addItem("No reference", "off")
        self.art_spin = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=100000,
                                                 value=500, suffix=" µV")
        self.art_spin.setToolTip("Zero all channels where the median absolute signal across "
                                 "channels exceeds this (licking/movement artefacts, like "
                                 "CatGT -gfix). 0 = off.")
        self.art_ms = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0.1, maximum=50, value=2.0,
                                               suffix=" ms")
        art = QtWidgets.QHBoxLayout()
        art.addWidget(self.art_spin)
        art.addWidget(QtWidgets.QLabel("± window"))
        art.addWidget(self.art_ms)
        nsel = len(win.selection)
        self.excl_check = QtWidgets.QCheckBox(
            f"Leave out the {nsel} channels selected on the probe map (bad channels)")
        self.excl_check.setEnabled(nsel > 0)
        self.aux_check = QtWidgets.QCheckBox("Also copy the analog inputs (photodiode, triggers)")
        self.aux_check.setChecked(True)
        multi = win.st is not None and win.st.shank is not None and len(np.unique(win.st.shank)) > 1
        self.nblocks = QtWidgets.QSpinBox(minimum=0, maximum=20, value=1 if multi else 5)
        self.nblocks.setToolTip("Kilosort drift correction blocks (0 = none). 1 is usual for "
                                "multi-shank probes, 5 for long single shanks.")
        self.th_u = QtWidgets.QDoubleSpinBox(decimals=1, minimum=1, maximum=30, value=9)
        self.th_l = QtWidgets.QDoubleSpinBox(decimals=1, minimum=1, maximum=30, value=8)
        th = QtWidgets.QHBoxLayout()
        th.addWidget(QtWidgets.QLabel("universal"))
        th.addWidget(self.th_u)
        th.addWidget(QtWidgets.QLabel("learned"))
        th.addWidget(self.th_l)
        default_dir = win.settings.value("sort_dir", str(Path.home() / "Documents"))
        base = re.sub(r"[^\w\-]+", "_", win.rec.path.name if win.rec else "recording")
        self.out_edit = QtWidgets.QLineEdit(str(Path(default_dir) / f"{base}_sort"))
        b_out = QtWidgets.QPushButton("Browse…")
        b_out.clicked.connect(self._browse)
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(self.out_edit, 1)
        orow.addWidget(b_out)
        form.addRow("High-pass", self.hp_spin)
        form.addRow("Reference", self.car_check)
        form.addRow("Artefact blanking", art)
        form.addRow("", self.excl_check)
        form.addRow("", self.aux_check)
        form.addRow("Kilosort nblocks", self.nblocks)
        form.addRow("Kilosort thresholds", th)
        form.addRow("Output folder", orow)
        v.addLayout(form)
        self.note = QtWidgets.QLabel(
            "Writes <i>continuous.bin</i> (Kilosort input), <i>probe_ks.json</i>, "
            "<i>recording.json</i> (recording boundaries, TTL events, channel map) and "
            "<i>run_kilosort4.ipynb</i> for Google Colab. Upload the folder to Drive, run the "
            "notebook, then open the folder here to curate.")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Prepare")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _add_item(self, label, loader, checked=True):
        it = QtWidgets.QListWidgetItem(label)
        it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
        it.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
        it.setData(QtCore.Qt.UserRole, loader)
        self.list.addItem(it)

    def _add_folder(self):
        for d in nv.pick_folders(self.win, "Folders with more recordings (several allowed)"):
            for label, loader in nv.find_recordings(d):
                if "[Prepared]" not in label and "[Kilosort]" not in label:
                    self._add_item(f"{Path(d).name} / {label}", loader)

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder",
                                                       str(Path(self.out_edit.text()).parent))
        if d:
            self.out_edit.setText(str(Path(d) / Path(self.out_edit.text()).name))

    def sources(self):
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == QtCore.Qt.Checked:
                out.append((it.text(), it.data(QtCore.Qt.UserRole)))
        return out

    def options(self):
        return dict(stream=self.win.st.name if self.win.st is not None else None,
                    exclude=sorted(self.win.selection) if self.excl_check.isChecked() else [],
                    highpass=self.hp_spin.value(),
                    car=False if self.car_check.currentData() == "off" else self.car_check.currentData(),
                    artefact_uv=self.art_spin.value(), artefact_ms=self.art_ms.value(),
                    aux=self.aux_check.isChecked(), nblocks=self.nblocks.value(),
                    th_universal=self.th_u.value(), th_learned=self.th_l.value())


def run_prepare(win):
    if win.st is None or not win.st.is_probe:
        QtWidgets.QMessageBox.information(win, nv.APP_NAME, "Open a probe recording first.")
        return
    dlg = PrepareDialog(win)
    if dlg.exec() != QtWidgets.QDialog.Accepted:
        return
    srcs = dlg.sources()
    if not srcs:
        return
    out = Path(dlg.out_edit.text())
    if out.exists() and any(out.iterdir()):
        if QtWidgets.QMessageBox.question(
                win, nv.APP_NAME, f"{out}\nalready exists. Overwrite its contents?") != \
                QtWidgets.QMessageBox.Yes:
            return
    win.settings.setValue("sort_dir", str(out.parent))
    opts = dlg.options()
    try:
        loaded = []
        for label, loader in srcs:
            rec = loader()
            for job in rec.scans:                 # SpikeGLX digital lines
                rec.ttl.extend(nv.run_scan(job))
            rec.scans = []
            loaded.append((label, rec))
    except Exception as ex:
        QtWidgets.QMessageBox.critical(win, nv.APP_NAME, f"Could not read a recording:\n{ex}")
        return
    total = sum(probe_stream(r, opts["stream"]).n_samples for _, r in loaded
                if probe_stream(r, opts["stream"]) is not None)
    nkeep = win.st.nch - len(opts["exclude"])
    try:
        free = shutil.disk_usage(out.parent if out.parent.exists() else Path.home()).free
        need = total * nkeep * 2
        if need > free:
            QtWidgets.QMessageBox.critical(win, nv.APP_NAME,
                                           f"Not enough disk space: needs {need / 1e9:.1f} GB, "
                                           f"{free / 1e9:.1f} GB free.")
            return
    except OSError:
        pass
    prog = QtWidgets.QProgressDialog("Preparing for spike sorting…", "Cancel", 0, 1000, win)
    prog.setWindowModality(QtCore.Qt.WindowModal)
    prog.setMinimumDuration(0)
    prog.setMinimumWidth(460)
    state = {"cancel": False, "frac": 0.0, "msg": ""}
    prog.canceled.connect(lambda: state.__setitem__("cancel", True))
    pool = ThreadPoolExecutor(1)
    fut = pool.submit(prepare_for_sorting, loaded, out, opts,
                      progress=lambda f: state.__setitem__("frac", f),
                      cancelled=lambda: state["cancel"],
                      log=lambda m: state.__setitem__("msg", m))
    while not fut.done():
        prog.setValue(int(1000 * state["frac"]))
        if state["msg"]:
            prog.setLabelText(f"Preparing for spike sorting…\n{state['msg']}")
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
        QtCore.QThread.msleep(30)
    prog.close()
    pool.shutdown()
    try:
        info = fut.result()
    except Exception as ex:
        QtWidgets.QMessageBox.critical(win, nv.APP_NAME, f"Preparation failed:\n{ex}")
        return
    if info is None:
        win.status.setText("Preparation cancelled.")
        return
    size = (out / "continuous.bin").stat().st_size / 1e9
    QtWidgets.QMessageBox.information(
        win, nv.APP_NAME,
        f"Ready for Kilosort: {len(info['segments'])} recording(s), "
        f"{sum(s['duration_s'] for s in info['segments']):.1f} s, {info['n_channels']} channels, "
        f"{size:.2f} GB\n\n{out}\n\n"
        "1. Upload this folder to Google Drive (e.g. MyDrive/kilosort/).\n"
        "2. Open run_kilosort4.ipynb in Colab (GPU runtime) and run all cells.\n"
        "3. Put the resulting kilosort4 folder back inside this folder and open the folder "
        "in Neuropixels Viewer to curate.")
    win.open_path(out)


# --------------------------------------------------------------------------
# GUI: curation
# --------------------------------------------------------------------------
class NumItem(QtWidgets.QTableWidgetItem):
    """Table item that sorts numerically."""
    def __init__(self, value, fmt="{:g}"):
        super().__init__("" if value != value else fmt.format(value))
        self.value = value if value == value else -1e18

    def __lt__(self, other):
        return self.value < getattr(other, "value", 0)


class AmpViewBox(pg.ViewBox):
    """Amplitude-vs-time plot: drag a rectangle to select spikes for a split."""
    sigRect = QtCore.Signal(object)

    def __init__(self):
        super().__init__(enableMenu=False)
        self.band = QtWidgets.QGraphicsRectItem()
        self.band.setPen(pg.mkPen("w", style=QtCore.Qt.DashLine))
        self.band.setBrush(pg.mkBrush(255, 255, 255, 30))
        self.band.hide()
        self.addItem(self.band, ignoreBounds=True)
        self._start = None

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != QtCore.Qt.LeftButton:
            super().mouseDragEvent(ev, axis)
            return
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
            self._start = None
            self.sigRect.emit(rect)

    def clear_band(self):
        self.band.hide()


class CurationPanel(QtWidgets.QWidget):
    waves_ready = QtCore.Signal(object)
    selection_changed = QtCore.Signal()
    goto_time = QtCore.Signal(float, int)       # time, channel
    edited = QtCore.Signal()

    COLS = ["ID", "Label", "Spikes", "Rate (Hz)", "Amp", "Ch", "Shank", "Depth (µm)",
            "ISI<1.5ms (%)", "KS", "Contam (%)"]

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.sorting = None
        self.split_idx = None
        self._spike_pos = 0
        self.pool = ThreadPoolExecutor(1)
        self._wf_job = 0
        self.waves_ready.connect(self._waves_ready)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        self.title = QtWidgets.QLabel("<b>No sorting loaded</b>")
        self.title.setWordWrap(True)
        v.addWidget(self.title)

        filt = QtWidgets.QHBoxLayout()
        self.filter_combo = QtWidgets.QComboBox()
        self.filter_combo.addItems(["All units", "good", "mua", "noise", "unlabelled"])
        self.filter_combo.currentIndexChanged.connect(self.refresh_table)
        self.shank_only = QtWidgets.QCheckBox("Visible shanks only")
        self.shank_only.toggled.connect(self.refresh_table)
        self.all_marks = QtWidgets.QCheckBox("Mark all units on traces")
        self.all_marks.toggled.connect(lambda *_: self.selection_changed.emit())
        filt.addWidget(self.filter_combo)
        filt.addWidget(self.shank_only)
        filt.addStretch(1)
        filt.addWidget(self.all_marks)
        v.addLayout(filt)

        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.cellDoubleClicked.connect(lambda *_: self.step_spike(0))
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        v.addWidget(self.table, 3)

        acts = QtWidgets.QGridLayout()
        self.btns = {}
        specs = [("Good", "Alt+G", lambda: self.label("good")),
                 ("MUA", "Alt+M", lambda: self.label("mua")),
                 ("Noise", "Alt+N", lambda: self.label("noise")),
                 ("Merge", "G", self.merge),
                 ("Split", "K", self.split),
                 ("Undo", "Ctrl+Z", self.undo),
                 ("◀ spike", "Shift+Tab", lambda: self.step_spike(-1)),
                 ("spike ▶", "Tab", lambda: self.step_spike(1)),
                 ("Save", "Ctrl+S", self.save)]
        for i, (name, key, fn) in enumerate(specs):
            b = QtWidgets.QPushButton(name)
            b.setToolTip(f"{name} ({key})")
            b.clicked.connect(fn)
            acts.addWidget(b, i // 5, i % 5)
            self.btns[name] = b
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), win)
            sc.setContext(QtCore.Qt.WindowShortcut)
            sc.activated.connect(lambda fn=fn: fn() if self.sorting is not None and self.isVisible()
                                 else None)
        b_exp = QtWidgets.QPushButton("Export spike times…")
        b_exp.clicked.connect(self.export)
        acts.addWidget(b_exp, 1, 4)
        v.addLayout(acts)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: gray; font-size: 11px")
        v.addWidget(self.info)

        tabs = QtWidgets.QTabWidget()
        self.wave_plot = pg.PlotWidget()
        self.wave_plot.setMenuEnabled(False)
        self.wave_plot.hideAxis("bottom")
        self.wave_plot.setLabel("left", "depth (µm)")
        tabs.addTab(self.wave_plot, "Waveforms")
        self.ccg = pg.GraphicsLayoutWidget()
        tabs.addTab(self.ccg, "Correlograms")
        self.amp_vb = AmpViewBox()
        self.amp_plot = pg.PlotWidget(viewBox=self.amp_vb)
        self.amp_plot.setMenuEnabled(False)
        self.amp_plot.setLabel("bottom", "time (s)")
        self.amp_plot.setLabel("left", "amplitude")
        self.amp_vb.sigRect.connect(self._amp_rect)
        self.amp_scatters = []
        tabs.addTab(self.amp_plot, "Amplitudes (drag to select for split)")
        v.addWidget(tabs, 4)
        self.tabs = tabs
        self._update_buttons()

    # ---- loading
    def set_sorting(self, sorting):
        self.sorting = sorting
        self.split_idx = None
        if sorting is None:
            self.title.setText("<b>No sorting loaded</b>")
            self.table.setRowCount(0)
            return
        n = len(sorting.ids())
        self.title.setText(f"<b>{n} units</b> · {len(sorting.times):,} spikes · "
                           f"{sorting.dir}")
        self.refresh_table()
        self.table.sortItems(0, QtCore.Qt.AscendingOrder)

    def refresh_table(self, *_):
        s = self.sorting
        if s is None:
            return
        keep_sel = self.selected()
        flt = self.filter_combo.currentText()
        vis = self.win.visible_shanks() if self.shank_only.isChecked() else None
        rows = []
        for c in s.ids():
            lab = s.labels.get(c, "")
            if flt == "unlabelled" and lab:
                continue
            if flt in ("good", "mua", "noise") and lab != flt:
                continue
            r = s.row(c)
            if vis is not None and r["shank"] not in vis:
                continue
            rows.append(r)
        t = self.table
        t.setSortingEnabled(False)
        t.blockSignals(True)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [NumItem(r["id"], "{:d}"), QtWidgets.QTableWidgetItem(r["label"]),
                    NumItem(r["n"], "{:d}"), NumItem(r["rate"], "{:.2f}"),
                    NumItem(r["amp"], "{:.1f}"), NumItem(r["ch"], "{:d}"),
                    NumItem(r["shank"], "{:d}"), NumItem(r["depth"], "{:.0f}"),
                    NumItem(r["isi"], "{:.2f}"), QtWidgets.QTableWidgetItem(r["ks"]),
                    NumItem(r["contam"], "{:.1f}")]
            col = QtGui.QColor(LABEL_COLORS.get(r["label"], LABEL_COLORS[""]))
            if r["id"] in s.colors:
                pm = QtGui.QPixmap(10, 10)
                pm.fill(QtGui.QColor(s.colors[r["id"]]))
                vals[0].setIcon(QtGui.QIcon(pm))
            for j, it in enumerate(vals):
                if j == 1:
                    it.setForeground(QtGui.QBrush(col))
                t.setItem(i, j, it)
        t.setSortingEnabled(True)
        t.blockSignals(False)
        if keep_sel:
            self.select(keep_sel)
        self._update_buttons()

    def selected(self):
        ids = []
        for idx in self.table.selectionModel().selectedRows():
            it = self.table.item(idx.row(), 0)
            if it is not None:
                ids.append(int(it.value))
        return ids

    def select(self, ids):
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        mode = t.selectionMode()
        t.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        first = None
        for i in range(t.rowCount()):
            if int(t.item(i, 0).value) in ids:
                t.selectRow(i)
                first = i if first is None else first
        t.setSelectionMode(mode)
        t.blockSignals(False)
        if first is not None:
            t.scrollToItem(t.item(first, 0))
        self._sel_changed()

    def color_for(self, cid, k=0):
        """Unit colour: the one set by the user, else by position in the selection."""
        if self.sorting is not None and cid in self.sorting.colors:
            return self.sorting.colors[cid]
        return UNIT_COLORS[k % len(UNIT_COLORS)]

    def _table_menu(self, pos):
        sel = self.selected()
        if not sel:
            return
        m = QtWidgets.QMenu(self)
        m.addAction(f"Colour of unit{'s' if len(sel) > 1 else ''} {', '.join(map(str, sel[:6]))}"
                    f"{'…' if len(sel) > 6 else ''}…", lambda: self.pick_unit_color(sel))
        m.addAction("Colour by shank (shank colours)", lambda: self.color_by_shank(sel))
        m.addAction("Reset colour", lambda: self.set_unit_color(sel, None))
        m.addSeparator()
        m.addAction("Label good  (Alt+G)", lambda: self.label("good"))
        m.addAction("Label mua  (Alt+M)", lambda: self.label("mua"))
        m.addAction("Label noise  (Alt+N)", lambda: self.label("noise"))
        if len(sel) >= 2:
            m.addAction("Merge  (G)", self.merge)
        m.exec(self.table.viewport().mapToGlobal(pos))

    def pick_unit_color(self, cids):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color_for(cids[0])), self,
                                            "Unit colour")
        if c.isValid():
            self.set_unit_color(cids, c.name())

    def color_by_shank(self, cids):
        s = self.sorting
        for c in cids:
            s.set_colors([c], nv.SHANK_COLORS[s.row(c)["shank"] % len(nv.SHANK_COLORS)])
        self.refresh_table()
        self._sel_changed()

    def set_unit_color(self, cids, color):
        self.sorting.set_colors(cids, color)
        self.refresh_table()
        self._sel_changed()

    def _update_buttons(self):
        sel = self.selected() if self.sorting else []
        for k in ("Good", "MUA", "Noise", "◀ spike", "spike ▶"):
            self.btns[k].setEnabled(bool(sel))
        self.btns["Merge"].setEnabled(len(sel) >= 2)
        self.btns["Split"].setEnabled(len(sel) == 1 and self.split_idx is not None
                                      and len(self.split_idx) > 0)
        self.btns["Undo"].setEnabled(bool(self.sorting and self.sorting.undo_stack))
        self.btns["Save"].setEnabled(bool(self.sorting and self.sorting.dirty))
        if self.sorting is not None:
            self.btns["Save"].setText("Save *" if self.sorting.dirty else "Save")

    # ---- selection -> views
    def _sel_changed(self):
        self.split_idx = None
        self.amp_vb.clear_band()
        self._spike_pos = 0
        sel = self.selected()
        self._update_buttons()
        self._draw_amp(sel)
        self._draw_ccg(sel)
        self._draw_waves(sel)
        if sel:
            s = self.sorting
            r = s.row(sel[0])
            self.info.setText(
                f"Unit {r['id']}: {r['n']} spikes, {r['rate']:.2f} Hz, peak channel "
                f"{s.st.ch_names[r['ch']]} (shank {r['shank']}, {r['depth']:.0f} µm). "
                "Double-click or Tab jumps to its spikes.")
        self.selection_changed.emit()

    def _draw_amp(self, sel):
        for sc in self.amp_scatters:
            self.amp_plot.removeItem(sc)
        self.amp_scatters = []
        s = self.sorting
        for k, c in enumerate(sel[:4]):
            idx = s.members[c]
            if len(idx) > 30000:
                idx = np.sort(np.random.default_rng(0).choice(idx, 30000, replace=False))
            sc = pg.ScatterPlotItem(s.times[idx] / s.fs, s.amps[idx], size=3, pen=None,
                                    brush=pg.mkBrush(self.color_for(c, k)))
            self.amp_plot.addItem(sc)
            self.amp_scatters.append(sc)
        if sel:
            self.amp_plot.enableAutoRange()

    def _draw_ccg(self, sel):
        self.ccg.clear()
        s = self.sorting
        sel = sel[:3]
        n = len(sel)
        for i, a in enumerate(sel):
            for j, b in enumerate(sel):
                p = self.ccg.addPlot(row=i, col=j)
                p.setMenuEnabled(False)
                p.hideButtons()
                edges, h = s.correlogram(a, b)
                col = self.color_for(a, i) if a == b else "#BBBBBB"
                p.addItem(pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], height=h,
                                          brush=col, pen=None))
                for x in (-1.5, 1.5):
                    p.addItem(pg.InfiniteLine(pos=x, angle=90,
                                              pen=pg.mkPen("r", style=QtCore.Qt.DotLine)))
                p.setTitle(f"{a}" if a == b else f"{a} × {b}", size="8pt")
                if i < n - 1:
                    p.hideAxis("bottom")

    def _draw_waves(self, sel):
        self.wave_plot.clear()
        s = self.sorting
        if not sel:
            return
        st = s.st
        pk = s.peak_channel(sel[0])
        same = np.where(st.shank == st.shank[pk])[0] if st.shank is not None else np.arange(st.nch)
        d = np.abs(st.ypos[same] - st.ypos[pk])
        chans = same[np.argsort(d)][:16]
        self._wf_job += 1
        job = self._wf_job
        units = sel[:3]

        def work():
            return [s.waveforms(c, chans) for c in units]

        fut = self.pool.submit(work)
        fut.add_done_callback(lambda f: self.waves_ready.emit(
            (job, units, chans, f.result() if not f.exception() else None)))

    def _waves_ready(self, payload):
        job, units, chans, data = payload
        if job != self._wf_job or data is None:
            return
        st = self.sorting.st
        self.wave_plot.clear()
        xp = st.xpos if st.xpos is not None else np.zeros(st.nch)
        amp = max(1e-3, max((np.abs(w.mean(axis=0)).max() if len(w) else 0) for w in data))
        yscale = 25.0 / amp                         # µV -> µm on screen
        npt = data[0].shape[1] if len(data[0]) else 80
        tx = np.linspace(0, 26, npt)
        for k, (c, w) in enumerate(zip(units, data)):
            if len(w) == 0:
                continue
            col = QtGui.QColor(self.color_for(c, k))
            if k == 0:
                faint = QtGui.QColor(col)
                faint.setAlpha(22)
                xs, ys = [], []
                for sn in w[:20]:
                    for j, ch in enumerate(chans):
                        xs.append(np.append(xp[ch] * 1.3 + tx, np.nan))
                        ys.append(np.append(st.ypos[ch] + sn[:, j] * yscale, np.nan))
                self.wave_plot.addItem(pg.PlotCurveItem(np.concatenate(xs), np.concatenate(ys),
                                                        pen=pg.mkPen(faint), connect="finite"))
            m = w.mean(axis=0)
            xs = np.concatenate([np.append(xp[ch] * 1.3 + tx, np.nan) for ch in chans])
            ys = np.concatenate([np.append(st.ypos[ch] + m[:, j] * yscale, np.nan)
                                 for j, ch in enumerate(chans)])
            self.wave_plot.addItem(pg.PlotCurveItem(xs, ys, pen=pg.mkPen(col, width=2),
                                                    connect="finite"))
        for ch in chans:
            t = pg.TextItem(st.ch_names[ch], color="#777", anchor=(1, 0.5))
            t.setPos(xp[ch] * 1.3 - 2, st.ypos[ch])
            self.wave_plot.addItem(t)

    # ---- edits
    def label(self, lab):
        sel = self.selected()
        if not sel:
            return
        self.sorting.set_label(sel, lab)
        self.after_edit(sel, advance=True)

    def merge(self):
        sel = self.selected()
        new = self.sorting.merge(sel)
        if new is not None:
            self.after_edit([new])
            self.win.status.setText(f"Merged {', '.join(map(str, sel))} → unit {new}")

    def split(self):
        sel = self.selected()
        if len(sel) != 1 or self.split_idx is None:
            return
        n_moved = len(self.split_idx)
        new = self.sorting.split(sel[0], self.split_idx)
        if new is not None:
            self.after_edit([sel[0], new])
            self.win.status.setText(f"Split {n_moved} spikes of unit {sel[0]} "
                                    f"→ new unit {new}")

    def undo(self):
        touched = self.sorting.undo()
        if touched is not None:
            self.after_edit(touched)

    def after_edit(self, select, advance=False):
        self.refresh_table()
        if advance and len(select) == 1:
            # like Phy: move on to the next unit in the table
            rows = [int(self.table.item(i, 0).value) for i in range(self.table.rowCount())]
            if select[0] in rows:
                i = rows.index(select[0])
                if i + 1 < len(rows):
                    select = [rows[i + 1]]
        self.select([c for c in select if c in self.sorting.members])
        self._update_buttons()
        self.edited.emit()

    def save(self):
        if self.sorting is None:
            return
        try:
            self.sorting.save()
            fixed = self.sorting.fix_params_for_phy(getattr(self.win, "_sorting_bin", None))
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self.win, nv.APP_NAME, f"Saving failed:\n{ex}")
            return
        self._update_buttons()
        self.win.status.setText(f"Saved curation to {self.sorting.dir} "
                                "(spike_clusters.npy, cluster_group.tsv – Phy compatible)"
                                + (" · params.py now points to the local data" if fixed else ""))

    def _amp_rect(self, rect):
        sel = self.selected()
        if len(sel) != 1:
            self.split_idx = None
            self.amp_vb.clear_band()
            self.win.status.setText("Select exactly one unit to split.")
            return
        s = self.sorting
        idx = s.members[sel[0]]
        t = s.times[idx] / s.fs
        a = s.amps[idx]
        m = (t >= rect.left()) & (t <= rect.right()) & (a >= rect.top()) & (a <= rect.bottom())
        self.split_idx = idx[m]
        self._update_buttons()
        self.win.status.setText(f"{m.sum()} of {len(idx)} spikes selected — press Split (K) "
                                "to make them a new unit")

    def step_spike(self, d):
        sel = self.selected()
        if not sel:
            return
        s = self.sorting
        t = s.spike_times_s(sel[0])
        if len(t) == 0:
            return
        self._spike_pos = (self._spike_pos + d) % len(t)
        self.goto_time.emit(float(t[self._spike_pos]), s.peak_channel(sel[0]))

    def export(self):
        s = self.sorting
        if s is None:
            return
        default_dir = self.win.settings.value("export_dir", str(Path.home() / "Documents"))
        name = re.sub(r"[^\w\-]+", "_", f"{self.win.rec.path.name}_units")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.win, "Export spike times (good units)", str(Path(default_dir) / f"{name}.npz"),
            "NumPy archive (*.npz)")
        if not fn:
            return
        labs = ("good",)
        if not any(v == "good" for v in s.labels.values()):
            labs = ()
        nu, ns = export_units(s, self.win.rec, fn, labs)
        self.win.settings.setValue("export_dir", str(Path(fn).parent))
        self.win.status.setText(f"Exported {nu} units ({ns:,} spikes) to {fn}"
                                + ("" if labs else " (no units labelled good: exported all)"))
