#!/usr/bin/env python3
"""
Make a synthetic Neuropixels recording for testing Neuropixels Viewer (also used by the
built-in self-test: NeuropixelsViewer --selftest).

4-shank NP2.0 probe, 384 channels (96 per shank from the tip, or the channel map of a
structure.oebin given with --oebin); writes the same data in Open Ephys binary format
and/or SpikeGLX format.

Open Ephys:

  <out>/Record Node 101/experiment1/recording1/
      structure.oebin
      continuous/OneBox-100.ProbeA/      continuous.dat, sample_numbers.npy, timestamps.npy
      continuous/OneBox-100.OneBox-ADC/  continuous.dat, sample_numbers.npy, timestamps.npy
      events/.../TTL/                    states.npy, sample_numbers.npy, timestamps.npy

SpikeGLX (NP2.0, so wideband AP file only, no LF file):
  <out>/NPX_test_g0/NPX_test_g0_imec0/NPX_test_g0_t0.imec0.ap.bin/.meta  (384 + sync channel)
  <out>/NPX_test_g0/NPX_test_g0_t0.obx0.obx.bin/.meta  (12 analog XA, 1 digital word, sync)

What is in the signal (all made up):
  * ~10 uV background noise per channel + a per-channel DC offset
  * 50 Hz mains hum and occasional movement artefacts common to each shank (CAR removes them)
  * LFP: 4-8 Hz oscillation whose polarity reverses half way up each shank
  * Light flashes every second (0.5 s on): flash-evoked LFP response (~40 ms latency,
    strongest in the upper part of the shank) and units that fire more after the flash
  * ~70 units with spatially spread waveforms (spikes appear on neighbouring sites)
  * TTL: 1 Hz sync on the probe's TTL line, flash trigger on ADC digital line 2
  * ADC0 = photodiode (analog, 0-3 V, 8 ms delay), ADC1 = flash trigger (0/5 V)

Usage:
  python npx_testdata.py                      (12 s, both formats, into ./NPX_test_recording)
  python npx_testdata.py --format spikeglx
  python npx_testdata.py --seconds 60 --out D:/test_npx
  python npx_testdata.py --oebin path/to/structure.oebin
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

FS = 30000.0
FS_ADC = 30300.5
UV_PER_BIT = 0.195
V_PER_BIT_ADC = 0.00030517578125   # 10 V / 32768
FIRST_SAMPLE = 1_234_560
FLASH_PERIOD = 1.0
FLASH_ON = 0.5
FLASH_START = 0.3
SGLX_UV_PER_BIT = 0.5 / 8192 / 80 * 1e6     # NP2.0: 0.763 uV
SGLX_SYNC_BIT = 6


def channel_map(oebin):
    if oebin and Path(oebin).exists():
        meta = json.loads(Path(oebin).read_text())
        chans = meta["continuous"][0]["channels"]
        md = [{m["name"]: m["value"][0] for m in c["channel_metadata"]} for c in chans]
        y = np.array([m["ypos"] for m in md], float)
        e = np.array([m["electrode_index"] for m in md], int)
        return meta, y, e
    # fallback: 96 channels per shank from the tip, 15 um pitch, 2 columns
    e = np.concatenate([s * 1280 + np.arange(96) for s in range(4)])
    y = (e % 1280 // 2) * 15.0
    return None, y, e


def build_oebin(template, nch, y, e):
    def probe_ch(i):
        return {"channel_name": f"CH{i}", "description": "Neuropixels electrode",
                "identifier": "", "history": "", "bit_volts": UV_PER_BIT, "units": "uV",
                "channel_metadata": [
                    {"name": "ypos", "description": "", "identifier": "", "history": "",
                     "type": "INT32", "length": 1, "value": [int(y[i])]},
                    {"name": "electrode_index", "description": "", "identifier": "",
                     "history": "", "type": "INT32", "length": 1, "value": [int(e[i])]}]}

    def adc_ch(i):
        return {"channel_name": f"ADC{i}", "description": "OneBox analog input",
                "identifier": "", "history": "", "bit_volts": V_PER_BIT_ADC, "units": "V"}

    if template is not None:
        meta = json.loads(json.dumps(template))
        for c in meta["continuous"]:
            if c.get("num_channels") == nch:
                c["sample_rate"] = FS
            else:
                c["sample_rate"] = FS_ADC
        return meta
    return {
        "GUI version": "1.0.1",
        "continuous": [
            {"folder_name": "OneBox-100.ProbeA/", "sample_rate": FS, "source_processor_name": "OneBox",
             "source_processor_id": 100, "stream_name": "ProbeA", "recorded_processor": "OneBox",
             "recorded_processor_id": 100, "num_channels": nch,
             "channels": [probe_ch(i) for i in range(nch)]},
            {"folder_name": "OneBox-100.OneBox-ADC/", "sample_rate": FS_ADC,
             "source_processor_name": "OneBox", "source_processor_id": 100,
             "stream_name": "OneBox-ADC", "recorded_processor": "OneBox",
             "recorded_processor_id": 100, "num_channels": 12,
             "channels": [adc_ch(i) for i in range(12)]}],
        "events": [
            {"folder_name": "OneBox-100.ProbeA/TTL/", "channel_name": "Neuropixels PXI Sync",
             "description": "", "identifier": "", "sample_rate": FS, "type": "int16",
             "source_processor": "OneBox", "stream_name": "ProbeA", "initial_state": 0},
            {"folder_name": "OneBox-100.OneBox-ADC/TTL/", "channel_name": "OneBox ADC Digital Lines",
             "description": "", "identifier": "", "sample_rate": FS_ADC, "type": "int16",
             "source_processor": "OneBox", "stream_name": "OneBox-ADC", "initial_state": 0}],
        "spikes": []}


def _write_meta(bin_path, items):
    lines = [f"{k}={v}" for k, v in items]
    bin_path.with_suffix(".meta").write_text("\n".join(lines) + "\n")


def write_sglx_ap_meta(bin_path, n, nch, y, e, dur):
    shank, elec = e // 1280, e % 1280
    imro = f"(24,{nch})" + "".join(
        f"({c} {shank[c]} {elec[c] // 384} 0 {elec[c]})" for c in range(nch))
    chmap = f"({nch},0,1)" + "".join(f"(AP{c};{c}:{c})" for c in range(nch)) + f"(SY0;{nch}:{nch})"
    geom = "(NP2014,4,250,70)" + "".join(
        f"({shank[c]}:{27 if elec[c] % 2 == 0 else 59}:{int(y[c])}:1)" for c in range(nch))
    _write_meta(bin_path, [
        ("acqApLfSy", f"{nch},0,1"), ("appVersion", "20240129"),
        ("fileCreateTime", "2026-10-29T09:00:00"), ("fileName", str(bin_path)),
        ("fileSizeBytes", n * (nch + 1) * 2), ("fileTimeSecs", f"{dur:.6f}"),
        ("firstSample", FIRST_SAMPLE), ("imAiRangeMax", 0.5), ("imAiRangeMin", -0.5),
        ("imDatPrb_pn", "NP2014"), ("imDatPrb_sn", "12345678"), ("imDatPrb_type", 24),
        ("imMaxInt", 8192), ("imSampRate", f"{FS:.6f}"), ("nSavedChans", nch + 1),
        ("snsApLfSy", f"{nch},0,1"), ("snsSaveChanSubset", "all"), ("typeThis", "imec"),
        ("~imroTbl", imro), ("~snsChanMap", chmap), ("~snsGeomMap", geom)])


def write_sglx_obx_meta(bin_path, n, dur):
    chmap = "(12,1,1)" + "".join(f"(XA{i};{i}:{i})" for i in range(12)) + "(XD0;12:12)(SY0;13:13)"
    _write_meta(bin_path, [
        ("acqXaDwSy", "12,1,1"), ("appVersion", "20240129"), ("fileSizeBytes", n * 14 * 2),
        ("fileTimeSecs", f"{dur:.6f}"), ("firstSample", FIRST_SAMPLE), ("nSavedChans", 14),
        ("obAiRangeMax", 10), ("obAiRangeMin", -10), ("obMaxInt", 32768),
        ("obSampRate", f"{FS_ADC:.6f}"), ("snsSaveChanSubset", "all"), ("snsXaDwSy", "12,1,1"),
        ("typeThis", "obx"), ("~snsChanMap", chmap)])


def make_units(rng, y, shank, n_units):
    units = []
    shanks = np.unique(shank)
    for _ in range(n_units):
        s = rng.choice(shanks)
        ys = y[shank == s]
        depth = rng.uniform(ys.min(), ys.max())
        t = np.arange(-15, 30) / FS * 1000.0          # ms
        width = rng.uniform(0.12, 0.35)               # narrow / broad spikes
        amp = rng.lognormal(np.log(90), 0.45)         # uV at the closest site
        wav = (-np.exp(-0.5 * (t / width) ** 2)
               + 0.35 * np.exp(-0.5 * ((t - 3.0 * width - 0.25) / (2.2 * width)) ** 2))
        wav = (wav / -wav.min()).astype(np.float32)
        units.append(dict(shank=s, depth=depth, amp=amp, wav=wav,
                          rate=rng.lognormal(np.log(4), 0.8),
                          visual=rng.random() < 0.55,
                          latency=rng.uniform(0.035, 0.08),
                          off_cell=rng.random() < 0.3))
    return units


def flash_times(duration):
    return np.arange(FLASH_START, duration - 0.05, FLASH_PERIOD)


def unit_spike_times(rng, u, duration, flashes):
    """Inhomogeneous Poisson: baseline rate + transient increase after flash on/off."""
    dt = 0.001
    t = np.arange(0, duration, dt)
    rate = np.full_like(t, u["rate"])
    if u["visual"]:
        events = flashes + (FLASH_ON if u["off_cell"] else 0.0)
        for f in events:
            m = (t > f + u["latency"]) & (t < f + u["latency"] + 0.15)
            rate[m] += 60.0 * np.exp(-(t[m] - f - u["latency"]) / 0.04)
    spikes = t[rng.random(len(t)) < rate * dt] + rng.uniform(0, dt, size=1)
    isi_ok = np.diff(np.concatenate([[-1.0], spikes])) > 0.002   # refractory period
    return spikes[isi_ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--out", default="NPX_test_recording")
    ap.add_argument("--oebin", default=None, help="structure.oebin to copy the channel map from")
    ap.add_argument("--units", type=int, default=70)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--format", choices=["both", "openephys", "spikeglx"], default="both")
    a = ap.parse_args()
    make(a.out, a.seconds, a.units, a.seed, a.format, a.oebin)


def make(out, seconds=12.0, units=70, seed=1, fmt="both", oebin=None, quiet=False):
    """Write the test recording(s) into the folder out. Returns (Record Node folder or None,
    SpikeGLX run folder or None)."""
    class _A:
        pass
    args = _A()
    args.out, args.seconds, args.units, args.seed, args.format, args.oebin = (
        str(out), float(seconds), int(units), int(seed), fmt, oebin)
    say = (lambda *a, **k: None) if quiet else print
    do_oe = args.format in ("both", "openephys")
    do_sg = args.format in ("both", "spikeglx")
    rng = np.random.default_rng(args.seed)

    template, y, e = channel_map(args.oebin)
    nch = len(y)
    shank = e // 1280
    dur = args.seconds
    n = int(dur * FS)
    n_adc = int(dur * FS_ADC)
    root = Path(args.out) / "Record Node 101"
    rec = root / "experiment1" / "recording1"
    sg_root = Path(args.out) / "NPX_test_g0"
    sg_ap = sg_root / "NPX_test_g0_imec0" / "NPX_test_g0_t0.imec0.ap.bin"
    sg_obx = sg_root / "NPX_test_g0_t0.obx0.obx.bin"
    meta = build_oebin(template, nch, y, e)
    probe_dir = rec / "continuous" / meta["continuous"][0]["folder_name"].strip("/")
    adc_dir = rec / "continuous" / meta["continuous"][1]["folder_name"].strip("/")
    if do_oe:
        if root.exists():
            shutil.rmtree(root)
        probe_dir.mkdir(parents=True)
        adc_dir.mkdir(parents=True)
        (rec / "structure.oebin").write_text(json.dumps(meta, indent=4))
    if do_sg:
        if sg_root.exists():
            shutil.rmtree(sg_root)
        sg_ap.parent.mkdir(parents=True)

    flashes = flash_times(dur)
    units = make_units(rng, y, shank, args.units)
    for u in units:
        u["spikes"] = (unit_spike_times(rng, u, dur, flashes) * FS).astype(np.int64)
        d = np.abs(y - u["depth"])
        same = shank == u["shank"]
        u["chans"] = np.where(same & (d < 120))[0]
        u["gain"] = (u["amp"] * np.exp(-d[u["chans"]] / 28.0)).astype(np.float32)

    # depth profile of the LFP, per shank: polarity reversal half way up
    rel = np.zeros(nch)
    for s in np.unique(shank):
        m = shank == s
        rel[m] = (y[m] - y[m].min()) / max(np.ptp(y[m]), 1)
    osc_profile = np.cos(np.pi * rel) * 60.0                      # uV
    vep_profile = (0.3 + rel) * 180.0                             # uV, stronger at the top
    offsets = rng.normal(0, 400, nch)                             # uV DC offsets
    theta_f = 5.5 + 0.8 * shank                                   # Hz per shank

    # movement artefacts: a few big common-mode bumps
    artefacts = rng.uniform(0.5, dur - 0.5, size=max(1, int(dur / 6)))

    chunk = int(FS)
    f_oe = open(probe_dir / "continuous.dat", "wb") if do_oe else None
    f_sg = open(sg_ap, "wb") if do_sg else None
    try:
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            t = np.arange(c0, c1) / FS
            x = rng.normal(0, 10.0, (c1 - c0, nch)).astype(np.float32)
            x += offsets.astype(np.float32)
            # common-mode per shank: mains + artefacts
            cm = 18.0 * np.sin(2 * np.pi * 50 * t) + 6.0 * np.sin(2 * np.pi * 150 * t + 1)
            for a in artefacts:
                cm += 900.0 * np.exp(-0.5 * ((t - a) / 0.03) ** 2)
            x += cm[:, None].astype(np.float32)
            # LFP oscillation (slowly varying amplitude) + flash-evoked potential
            env = 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t)
            x += (env[:, None] * np.sin(2 * np.pi * theta_f[None, :] * t[:, None] + rel[None, :] * 0.6)
                  * osc_profile[None, :]).astype(np.float32)
            vep = np.zeros_like(t)
            for f in flashes:
                tt = t - f - 0.04
                m = (tt > -0.02) & (tt < 0.4)
                vep[m] += -np.exp(-0.5 * (tt[m] / 0.012) ** 2) + 0.5 * np.exp(-0.5 * ((tt[m] - 0.06) / 0.04) ** 2)
                tt = t - f - FLASH_ON - 0.05
                m = (tt > -0.02) & (tt < 0.3)
                vep[m] += -0.4 * np.exp(-0.5 * (tt[m] / 0.015) ** 2)
            x += (vep[:, None] * vep_profile[None, :]).astype(np.float32)
            # spikes
            for u in units:
                s = u["spikes"]
                s = s[(s >= c0 - 15) & (s < c1 - 30)]
                for sp in s:
                    i = sp - c0 - 15
                    lo = max(0, i)
                    w = u["wav"][lo - i:]
                    hi = min(c1 - c0, lo + len(w))
                    x[lo:hi, u["chans"]] += np.outer(w[:hi - lo], u["gain"])
            if f_oe:
                np.clip(np.round(x / UV_PER_BIT), -32768, 32767).astype("<i2").tofile(f_oe)
            if f_sg:
                out = np.empty((c1 - c0, nch + 1), "<i2")
                out[:, :nch] = np.clip(np.round(x / SGLX_UV_PER_BIT), -32768, 32767)
                out[:, nch] = np.where((t % 1.0) < 0.5, 1 << SGLX_SYNC_BIT, 0)
                out.tofile(f_sg)
    finally:
        for f in (f_oe, f_sg):
            if f:
                f.close()
    if do_oe:
        samp = FIRST_SAMPLE + np.arange(n, dtype=np.int64)
        np.save(probe_dir / "sample_numbers.npy", samp)
        np.save(probe_dir / "timestamps.npy", samp / FS)
    if do_sg:
        write_sglx_ap_meta(sg_ap, n, nch, y, e, dur)

    # ADC: photodiode on ADC0, trigger on ADC1, small noise elsewhere
    t_adc = np.arange(n_adc) / FS_ADC
    on = np.zeros(n_adc, bool)
    for f in flashes:
        on |= (t_adc >= f) & (t_adc < f + FLASH_ON)
    pd = np.zeros(n_adc)
    lag = int(0.008 * FS_ADC)
    pd[lag:] = on[:-lag] * 3.0
    k = np.exp(-np.arange(int(0.003 * FS_ADC)) / (0.0008 * FS_ADC))
    pd = np.convolve(pd, k / k.sum())[:n_adc] + rng.normal(0, 0.01, n_adc)
    adc = rng.normal(0, 0.003, (n_adc, 12))
    adc[:, 0] = pd
    adc[:, 1] = on * 5.0
    adc_i = np.clip(np.round(adc / V_PER_BIT_ADC), -32768, 32767).astype("<i2")
    if do_sg:
        word = (on * (1 << 1)).astype(np.uint16)                 # flash trigger on bit 1
        sync = np.where((t_adc % 1.0) < 0.5, 1 << SGLX_SYNC_BIT, 0).astype(np.uint16)
        obx = np.column_stack([adc_i, word.view("<i2"), sync.view("<i2")])
        obx.astype("<i2").tofile(sg_obx)
        write_sglx_obx_meta(sg_obx, n_adc, dur)
    if not do_oe:
        say(f"Wrote {dur:g} s SpikeGLX test run to\n  {sg_root}")
        return None, sg_root
    adc_i.tofile(adc_dir / "continuous.dat")
    samp_adc = FIRST_SAMPLE + np.arange(n_adc, dtype=np.int64)
    np.save(adc_dir / "sample_numbers.npy", samp_adc)
    np.save(adc_dir / "timestamps.npy", samp_adc / FS_ADC)

    # TTL events
    for ev in meta["events"]:
        if "TTL" not in ev["folder_name"]:
            continue
        d = rec / "events" / ev["folder_name"].strip("/")
        d.mkdir(parents=True, exist_ok=True)
        if ev["stream_name"] == "OneBox-ADC":
            fs, line = FS_ADC, 2
            rises, falls = flashes, flashes + FLASH_ON
        else:
            fs, line = FS, 1
            rises = np.arange(0.0, dur, 1.0)
            falls = rises + 0.5
            falls = falls[falls < dur]
        times = np.sort(np.concatenate([rises, falls]))
        states = np.where(np.isin(times, rises), line, -line).astype(np.int16)
        samples = (FIRST_SAMPLE + np.round(times * fs)).astype(np.int64)
        np.save(d / "states.npy", states)
        np.save(d / "sample_numbers.npy", samples)
        np.save(d / "timestamps.npy", samples / fs)
        np.save(d / "full_words.npy", np.where(states > 0, 1 << (line - 1), 0).astype(np.uint64))

    total = sum(len(u["spikes"]) for u in units)
    say(f"Wrote {dur:g} s, {nch} channels, {len(units)} units ({total} spikes), "
          f"{len(flashes)} flashes to\n  {root}" + (f"\n  {sg_root}" if do_sg else ""))

    return root, (sg_root if do_sg else None)


if __name__ == "__main__":
    main()
