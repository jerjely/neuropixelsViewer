"""Read Toothy's results back into Neuropixels Viewer.

Toothy (Hippocampal LFP analysis, eLife reviewed preprint 112308) writes into its output
folder, per probe and shank:
    DS_DF_probe<p>-shank<s>     dentate spikes (CSV without extension): time (s from the
                                start of the analysed file), amp, half_width, asym, prom, idx,
                                ..., and after DS classification also type (1 = DS1,
                                2 = DS2), pc1/pc2
    SWR_DF_probe<p>-shank<s>    sharp-wave ripples (time, amp, start, stop, ...)
    theta_ripple_hil_chan.npy   {probe: {shank: [theta channel, ripple channel, hilus channel]}}
Older versions write one DS_DF_<p> / SWR_DF_<p> per probe with a 'shank' column.

The times are seconds from the start of the file that was analysed, i.e. the file made by
"Send to Toothy"; its <name>_info.json gives the stream, start time and which recording
channel is in which column, so the events can be put back on the recording's time axis.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

TYPES = {
    "DS1": dict(color="#FF5BD1", label="DS1 (dentate spike type 1)"),
    "DS2": dict(color="#FFE14D", label="DS2 (dentate spike type 2)"),
    "DS": dict(color="#C8C8C8", label="Dentate spike (not classified)"),
    "SWR": dict(color="#B388FF", label="Sharp-wave ripple"),
}
CHANNEL_ROLES = ("theta", "ripple", "hilus")


def read_table(path):
    """Read a pandas to_csv table (also the variant where the index was written without a
    header label). Returns {column: list of strings}."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {}
    head = [h.strip() for h in rows[0]]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        if not r:
            continue
        if len(r) == len(head) + 1:            # index column without a label
            r = r[1:]
        for h, v in zip(head, r):
            cols[h].append(v)
    return cols


def _floats(vals):
    out = np.full(len(vals), np.nan)
    for i, v in enumerate(vals):
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def find_info(folder):
    """The Send-to-Toothy *_info.json files in or above Toothy's output folder."""
    folder = Path(folder)
    found = []
    for d in (folder, folder.parent, folder.parent.parent):
        found += sorted(d.glob("*_info.json"))
        if found:
            break
    return found


def load_results(folder, info_path=None):
    """Read Toothy's output folder. Returns a dict:
        events:   list of dict(kind, t (s in the recording), t_file (s in the analysed file),
                  probe, shank (recording's shank id or None), amp, half_width)
        channels: {role: [recording channel indices]}  (theta / ripple / hilus)
        info:     the export info (or {}), folder, info_path
    """
    folder = Path(folder)
    info = {}
    if info_path is None:
        cands = find_info(folder)
        info_path = cands[0] if len(cands) == 1 else None
    if info_path is not None:
        info = json.loads(Path(info_path).read_text())
    t0 = float(info.get("t_start", 0.0))
    chans = info.get("channels", [])
    col_to_ch = {int(c["column"]): int(c["index"]) for c in chans}
    col_to_shank = {int(c["column"]): int(c["shank"]) for c in chans}
    shank_ids = sorted(set(col_to_shank.values()))      # Toothy's shank index -> our shank

    def our_shank(ishank):
        if ishank is None:
            return None
        return shank_ids[ishank] if 0 <= ishank < len(shank_ids) else None

    events = []
    pat = re.compile(r"^(DS|SWR)_DF_(?:probe)?(\d+)(?:-shank(\d+))?$")
    files = [p for p in folder.iterdir() if p.is_file() and pat.match(p.name)]
    if not files:
        raise FileNotFoundError(
            f"No Toothy results (DS_DF_… / SWR_DF_… files) in {folder}. Choose the folder "
            "Toothy saved its output in, after 'Save' in its channel selection window.")
    for f in sorted(files):
        m = pat.match(f.name)
        kind, iprb = m.group(1), int(m.group(2))
        ishank = int(m.group(3)) if m.group(3) is not None else None
        tab = read_table(f)
        if not tab or "time" not in tab:
            continue
        t = _floats(tab["time"])
        n = len(t)
        valid = np.ones(n, bool)
        if "is_valid" in tab:
            valid = _floats(tab["is_valid"]) == 1
        types = _floats(tab["type"]) if (kind == "DS" and "type" in tab) else np.zeros(n)
        shanks = (_floats(tab["shank"]) if (ishank is None and "shank" in tab)
                  else np.full(n, np.nan if ishank is None else ishank))
        amp = _floats(tab.get("amp", [""] * n))
        hw = _floats(tab.get("half_width", [""] * n))
        for i in range(n):
            if not valid[i] or not np.isfinite(t[i]):
                continue
            if kind == "SWR":
                k = "SWR"
            else:
                k = {1: "DS1", 2: "DS2"}.get(int(types[i]) if np.isfinite(types[i]) else 0, "DS")
            ish = int(shanks[i]) if np.isfinite(shanks[i]) else None
            events.append(dict(kind=k, t=t0 + float(t[i]), t_file=float(t[i]), probe=iprb,
                               shank=our_shank(ish), amp=float(amp[i]), half_width=float(hw[i])))
    events.sort(key=lambda e: e["t"])

    channels = {r: [] for r in CHANNEL_ROLES}
    npy = folder / "theta_ripple_hil_chan.npy"
    if npy.exists():
        try:
            d = np.load(npy, allow_pickle=True).item()
            for iprb, per in d.items():
                for ishank, trio in dict(per).items():
                    for role, col in zip(CHANNEL_ROLES, list(trio)[:3]):
                        ch = col_to_ch.get(int(col))
                        if ch is not None and ch not in channels[role]:
                            channels[role].append(ch)
        except Exception:
            pass
    return dict(events=events, channels=channels, info=info, folder=str(folder),
                info_path=str(info_path) if info_path else None)


def summary(res):
    """Counts and rates per event kind, as text lines."""
    ev = res["events"]
    info = res.get("info", {})
    dur = float(info.get("t_end", 0)) - float(info.get("t_start", 0))
    lines = []
    for k in TYPES:
        n = sum(1 for e in ev if e["kind"] == k)
        if n:
            rate = f", {n / dur * 60:.1f} per min" if dur > 0 else ""
            lines.append(f"{k}: {n}{rate}")
    return lines


def write_fake(folder, info, n_ds=40, n_swr=20, seed=0, classified=True):
    """Write a small Toothy-like output folder (for the self-test)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dur = float(info["t_end"]) - float(info["t_start"])
    t = np.sort(rng.uniform(0.1, dur - 0.1, n_ds))
    typ = rng.integers(1, 3, n_ds)
    with open(folder / "DS_DF_probe0-shank0", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "amp", "half_width", "asym", "prom", "idx", "is_valid", "status"]
                   + (["pc1", "pc2", "k_type", "db_type", "type"] if classified else []))
        for i in range(n_ds):
            w.writerow([i, f"{t[i]:.4f}", 500 + i, 4.5, 10, 300, int(t[i] * 1000), 1, 1]
                       + ([0.1, 0.2, typ[i], typ[i], typ[i]] if classified else []))
    ts = np.sort(rng.uniform(0.1, dur - 0.1, n_swr))
    with open(folder / "SWR_DF_probe0-shank0", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "amp", "dur", "freq", "start", "stop", "idx", "is_valid"])
        for i in range(n_swr):
            w.writerow([i, f"{ts[i]:.4f}", 80, 40, 150, ts[i] - 0.02, ts[i] + 0.02,
                        int(ts[i] * 1000), 1])
    np.save(folder / "theta_ripple_hil_chan.npy", {0: {0: [0, 1, 2]}}, allow_pickle=True)
    return dict(ds1=int((typ == 1).sum()), ds2=int((typ == 2).sum()), swr=n_swr, t=t, typ=typ)
