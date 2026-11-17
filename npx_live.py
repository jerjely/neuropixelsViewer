"""Live traces from a running Open Ephys GUI.

Data come from the "ZMQ Interface" plugin (Open Ephys Plugin Installer, Ctrl-P), placed after
the OneBox / Neuropix-PXI source in the signal chain. One plugin instance sends one stream:
  * instance 1 - probe stream (e.g. ProbeA), data port 5556 (default)
  * instance 2 - optional, OneBox-ADC stream, data port e.g. 5558 (TTL marks from the ADC)

Wire format (ZmqInterface.cpp): PUB socket; each continuous block is sent as one multipart
message per channel: [b"DATA\\0", JSON header, float32 samples]. Events: [b"EVENT\\0", JSON
header, payload] - for TTL events payload[0] = line, payload[1] = state.
The plugin keeps a client list alive through JSON heartbeats on data_port + 1 (REQ/REP).
"""
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

import npx_viewer as nv

try:
    import zmq
except ImportError:          # the viewer still runs; live view tells the user what is missing
    zmq = None

ZMQ_PORT = 5556
APP_UUID = str(uuid.uuid4())    # one id for this viewer (receivers and searches alike)
PROBE_SECONDS = nv.PROBE_LIVE_S   # probe history (int16): ~280 MB for 384 ch at 30 kHz
AUX_SECONDS = 30.0


# --------------------------------------------------------------------------
# Ring buffers that look like a (samples x channels) array for the viewer
# --------------------------------------------------------------------------
class LiveBuffer:
    """Absolute-indexed ring buffer. data[a:b] returns samples a..b (zeros for samples that
    are older than the buffer). shape[0] grows as data arrive."""

    def __init__(self, nch, fs, seconds, dtype=np.int16):
        self.cap = max(1024, int(fs * seconds))
        self.nch = nch
        self.buf = np.zeros((self.cap, nch), dtype)
        self.dtype = self.buf.dtype
        self.n = 0
        self.lock = threading.Lock()

    @property
    def shape(self):
        return (self.n, self.nch)

    def __len__(self):
        return self.n

    def oldest(self):
        return max(0, self.n - self.cap + 1)

    def read(self, a, b, n_valid=None):
        n = self.n if n_valid is None else n_valid
        a, b = max(0, a), min(b, n)
        out = np.zeros((max(0, b - a), self.nch), self.dtype)
        with self.lock:
            lo = max(a, self.n - self.cap)
            if b > lo:
                i0, i1 = lo % self.cap, (b - 1) % self.cap + 1
                if i1 > i0:
                    out[lo - a:] = self.buf[i0:i1]
                else:
                    k = self.cap - i0
                    out[lo - a:lo - a + k] = self.buf[i0:]
                    out[lo - a + k:] = self.buf[:i1]
        return out

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, None)
        if isinstance(rows, (int, np.integer)):
            r = self.read(int(rows), int(rows) + 1)[0]
            return r if cols is None else r[cols]
        a, b, step = rows.indices(self.n)
        out = self.read(a, b)
        if step != 1:
            out = out[::step]
        return out if cols is None else out[:, cols]

    def write(self, start, block):
        """Write block (ns x nch) at absolute sample index start."""
        ns = block.shape[0]
        if ns == 0:
            return
        with self.lock:
            if start > self.n:                       # gap (dropped data): zero it
                idx = np.arange(max(self.n, start - self.cap), start) % self.cap
                self.buf[idx] = 0
            if ns > self.cap:
                block, start, ns = block[-self.cap:], start + ns - self.cap, self.cap
            i0 = start % self.cap
            k = min(ns, self.cap - i0)
            self.buf[i0:i0 + k] = block[:k]
            if k < ns:
                self.buf[:ns - k] = block[k:]
            self.n = max(self.n, start + ns)


class FrozenView:
    """A paused snapshot of a LiveBuffer (no copy; writing is stopped while paused)."""

    def __init__(self, live):
        self.live = live
        self.n = live.n
        self.nch = live.nch
        self.dtype = live.dtype

    @property
    def shape(self):
        return (self.n, self.nch)

    def oldest(self):
        return self.live.oldest()

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, None)
        if isinstance(rows, (int, np.integer)):
            r = self.live.read(int(rows), int(rows) + 1, self.n)[0]
            return r if cols is None else r[cols]
        a, b, step = rows.indices(self.n)
        out = self.live.read(a, b, self.n)
        if step != 1:
            out = out[::step]
        return out if cols is None else out[:, cols]


# --------------------------------------------------------------------------
# ZMQ receiver (one per plugin instance / stream)
# --------------------------------------------------------------------------
@dataclass
class StreamInfo:
    name: str = ""
    fs: float = 0.0
    nch: int = 0
    ch_names: list = field(default_factory=list)
    bit_volts: float = 1.0


def estimate_bit_volts(block):
    """Open Ephys sends int16 x bit_volts as float; recover the step so we can store int16."""
    steps = []
    for c in range(0, block.shape[1], max(1, block.shape[1] // 24)):
        u = np.unique(block[:, c])
        if len(u) > 8:
            d = np.diff(u)
            d = d[d > 0]
            if len(d):
                steps.append(float(d.min()))
    if not steps:
        return None
    d = float(np.min(steps))
    rng = float(np.max(np.abs(block))) if block.size else 0.0
    if d < rng / 30000.0:                     # not quantised (filtered upstream?)
        return max(rng / 30000.0, 1e-9)
    v = block.astype(np.float64).ravel()
    for lim in (40, 400, 4000, None):             # refine the step on growing ranges
        sel = v if lim is None else v[np.abs(v) < lim * d]
        k = np.round(sel / d)
        nz = k != 0
        if nz.any():
            d = float(np.dot(sel[nz], k[nz]) / np.dot(k[nz], k[nz]))
    if np.max(np.abs(v - np.round(v / d) * d)) > 0.25 * d:   # not a common step
        return max(rng / 30000.0, 1e-9)
    return d


class ZmqReceiver(threading.Thread):
    """Receives one stream from a ZMQ Interface plugin, assembles the per-channel messages
    into blocks and writes them into a LiveBuffer (created when the format is known)."""

    def __init__(self, host, port, seconds, on_ready, on_event, role="probe"):
        super().__init__(daemon=True)
        self.host, self.port, self.seconds, self.role = host, int(port), seconds, role
        self.on_ready, self.on_event = on_ready, on_event
        self.stop_flag = threading.Event()
        self.paused = False
        self.info = None
        self.buffer = None
        self.origin = 0             # buffer index = Open Ephys sample number (all OneBox
                                    # streams count from acquisition start: shared time axis)
        self.cur_sn = None
        self.cur = {}               # channel -> samples of the block being assembled
        self.cur_ns = 0
        self.probe_blocks = []      # blocks seen before the format is known
        self.blocks = 0
        self.dropped = 0
        self.samples = 0
        self.last_data = 0.0
        self.error = None
        self.restarts = 0
        self.hb_last = 0.0
        self.listeners = []         # callables(block_float, start_index) e.g. analog TTL
        self.uuid = APP_UUID
        self._nseen = []            # channels per block recently (the plugin may send a subset)

    # ---- thread
    def run(self):
        try:
            self._loop()
        except Exception as ex:      # pragma: no cover - reported in the GUI
            self.error = str(ex)

    def stop(self):
        self.stop_flag.set()

    def _heartbeat_socket(self, ctx):
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        for opt in ("REQ_RELAXED", "REQ_CORRELATE"):
            if hasattr(zmq, opt):
                s.setsockopt(getattr(zmq, opt), 1)
        s.connect(f"tcp://{self.host}:{self.port + 1}")
        return s

    def _loop(self):
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RCVHWM, 0)
        sub.setsockopt(zmq.RCVBUF, 32 * 1024 * 1024)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(f"tcp://{self.host}:{self.port}")
        hb = self._heartbeat_socket(ctx)
        poller = zmq.Poller()
        poller.register(sub, zmq.POLLIN)
        poller.register(hb, zmq.POLLIN)
        beat = json.dumps({"application": "NeuropixelsViewer", "uuid": self.uuid,
                           "type": "heartbeat"}).encode()
        next_beat = 0.0
        try:
            while not self.stop_flag.is_set():
                now = time.monotonic()
                if now >= next_beat:
                    try:
                        hb.send(beat, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        poller.unregister(hb)
                        hb.close()
                        hb = self._heartbeat_socket(ctx)
                        poller.register(hb, zmq.POLLIN)
                    next_beat = now + 2.0
                ev = dict(poller.poll(100))
                if hb in ev:
                    try:
                        hb.recv(zmq.NOBLOCK)
                        self.hb_last = time.monotonic()      # the plugin answered
                    except zmq.ZMQError:
                        pass
                if sub not in ev:
                    if self.cur and time.monotonic() - self.last_data > 0.2:
                        self._flush()            # stream stopped: commit the last block
                    continue
                for _ in range(20000):
                    try:
                        parts = sub.recv_multipart(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if len(parts) < 2:
                        continue
                    kind = parts[0][:4]
                    if kind == b"DATA" and len(parts) >= 3:
                        self._data(parts[1], parts[2])
                    elif kind == b"EVEN":
                        self._event(parts[1], parts[2] if len(parts) > 2 else b"")
        finally:
            sub.close()
            hb.close()

    # ---- messages
    _re_sn = re.compile(rb'"sample_num":\s*(-?\d+)')
    _re_ch = re.compile(rb'"channel_num":\s*(\d+)')
    _re_ns = re.compile(rb'"num_samples":\s*(\d+)')

    def _data(self, header, payload):
        now = time.monotonic()
        if self.info is not None and self.last_data and now - self.last_data > 1.0:
            self._new_run = True          # data resume after a pause: stream was restarted
        self.last_data = now
        if self.info is not None:                 # fast path (~16k messages/s)
            try:
                sn = int(self._re_sn.search(header).group(1))
                ch = int(self._re_ch.search(header).group(1))
            except AttributeError:
                return
            if sn != self.cur_sn:
                self._flush()
                self.cur_sn = sn
                m = self._re_ns.search(header)
                self.cur_ns = int(m.group(1)) if m else 0
            self.cur[ch] = np.frombuffer(payload, np.float32)
            return
        h = json.loads(header)
        c = h["content"]
        sn = int(c["sample_num"])
        if sn != self.cur_sn:
            self._flush()
            self.cur_sn = sn
            self.cur_ns = int(c.get("num_samples", 0))
            if self.info is None:
                self._fs = float(c.get("sample_rate", 30000.0))
                self._stream = c.get("stream", "")
        x = np.frombuffer(payload, np.float32)
        ch = int(c["channel_num"])
        self.cur[ch] = x
        if self.info is None:
            names = getattr(self, "_names", {})
            names[ch] = c.get("channel_name", f"CH{ch}")
            self._names = names

    def _event(self, header, payload):
        try:
            h = json.loads(header)
        except ValueError:
            return
        c = h.get("content", {})
        if h.get("type") != "event" or len(payload) < 2 or "sample_num" not in c:
            return
        line, state = int(payload[0]), int(payload[1])
        self.on_event(self, c.get("stream", ""), line, bool(state), int(c["sample_num"]))

    def _flush(self):
        if not self.cur:
            return
        sn, cur, ns = self.cur_sn, self.cur, self.cur_ns
        self.cur = {}
        ns = ns or max(len(v) for v in cur.values())
        if self.info is None:
            self.probe_blocks.append((sn, cur, ns))
            if len(self.probe_blocks) < 3:
                return
            self._make_info()
            pending, self.probe_blocks = self.probe_blocks, []
            for item in pending:
                self._commit(*item)
            self.dropped = 0              # first blocks are partial (late subscriber)
            return
        self._commit(sn, cur, ns)

    def _make_info(self):
        nch = max(max(b[1]) for b in self.probe_blocks) + 1
        if self.role.startswith("probe") and nch <= 384:
            nch = 384          # Neuropixels: keep all channels even if the plugin sends fewer
        names = [self._names.get(i, f"CH{i}") for i in range(nch)]
        blk = self._assemble(self.probe_blocks[-1][1], self.probe_blocks[-1][2], nch)
        bv = estimate_bit_volts(blk) or 1.0
        self.info = StreamInfo(name=self._stream, fs=self._fs, nch=nch, ch_names=names,
                               bit_volts=bv)
        self.buffer = LiveBuffer(nch, self._fs, self.seconds)
        self.on_ready(self)

    @staticmethod
    def _assemble(cur, ns, nch):
        blk = np.zeros((ns, nch), np.float32)
        for ch, x in cur.items():
            if ch < nch:
                m = min(ns, len(x))
                blk[:m, ch] = x[:m]
        return blk

    def _commit(self, sn, cur, ns):
        info = self.info
        expected = max(self._nseen) if self._nseen else len(cur)
        if len(cur) < expected:
            self.dropped += expected - len(cur)
        self._nseen = (self._nseen + [len(cur)])[-50:]
        blk = self._assemble(cur, ns, info.nch)
        self.blocks += 1
        self.samples += ns
        if self.paused:
            return
        start = sn - self.origin
        new_run, self._new_run = getattr(self, "_new_run", False), False
        if new_run or start < self.buffer.n - self.info.fs:      # stream restarted
            with self.buffer.lock:
                self.buffer.n = 0
            self.restarts += 1
            self.dropped = 0
        q = np.clip(np.round(blk / info.bit_volts), -32768, 32767).astype(np.int16)
        self.buffer.write(start, q)
        for fn in self.listeners:
            try:
                fn(blk, start)
            except Exception:
                pass


# --------------------------------------------------------------------------
# Analog ADC -> TTL marks, online (photodiode, triggers on the OneBox ADC)
# --------------------------------------------------------------------------
class OnlineAnalogTTL:
    """Hysteresis threshold per ADC channel; threshold = middle of the recent 1-99 % range.
    Channels whose range is below min_swing (unconnected) are ignored."""

    def __init__(self, nch, fs, on_edge, min_swing=0.05, history_s=5.0):
        self.nch, self.fs, self.on_edge, self.min_swing = nch, fs, on_edge, min_swing
        self.hist = LiveBuffer(nch, fs, history_s, np.float32)
        self.state = np.full(nch, -1)
        self.thr = None
        self.next_update = 0
        self.manual = {}            # channel -> (threshold, hysteresis) set by the user
        self.invert = set()

    def __call__(self, blk, start):
        self.hist.write(start, blk)
        if self.thr is None or start >= self.next_update:
            h = self.hist[self.hist.oldest():self.hist.n]
            lo, hi = np.percentile(h, [1, 99], axis=0)
            self.thr = (lo + hi) / 2
            self.hyst = 0.1 * (hi - lo)
            self.active = (hi - lo) > self.min_swing
            self.next_update = start + int(self.fs)
        for ch in range(self.nch):
            if ch in self.manual:
                thr, hy = self.manual[ch]
            elif self.active[ch]:
                thr, hy = self.thr[ch], self.hyst[ch]
            else:
                continue
            x = blk[:, ch]
            s = np.where(x > thr + hy, 1, np.where(x < thr - hy, 0, -1))
            known = np.where(s >= 0)[0]
            if len(known) == 0:
                continue
            vals = s[known]
            prev = self.state[ch]
            if prev < 0:
                prev = vals[0]
            seq = np.concatenate([[prev], vals])
            chg = np.where(np.diff(seq) != 0)[0]
            for i in chg:
                up = bool(seq[i + 1] == 1) ^ (ch in self.invert)
                self.on_edge(ch, up, start + int(known[i]))
            self.state[ch] = vals[-1]


# --------------------------------------------------------------------------
# Incremental (causal) processing of the newest data for the live display
# --------------------------------------------------------------------------
class LiveProcessor:
    """Filters (+ reference) only the samples that arrived since the last call and keeps the
    display bins (min/max/mean per k processed samples) in a ring. Causal filters, like the
    SpikeGLX live view; the paused view and recordings use zero-phase filtering."""

    def __init__(self, st):
        self.st = st
        self.cfg = None
        self.lock = threading.Lock()
        self.sd = None
        self.pool = ThreadPoolExecutor(nv.N_WORKERS)   # numpy/scipy release the GIL

    def _car(self, x, groups):
        def one(cols):
            blk = x[:, cols]
            m = len(cols) // 2
            kth = [m - 1, m] if len(cols) % 2 == 0 else [m]
            ref = np.partition(blk, kth, axis=1)[:, kth].mean(axis=1, keepdims=True)
            x[:, cols] = blk - ref
        sets = [np.where(groups == g)[0] for g in np.unique(groups)]
        list(self.pool.map(one, [c for c in sets if len(c) > 1]))

    def _filter(self, x):
        nch = x.shape[1]
        step = max(16, -(-nch // nv.N_WORKERS))
        parts = [slice(c, min(nch, c + step)) for c in range(0, nch, step)]
        sos, zi = self.sos, self.zi

        def one(sl):
            y, z = signal.sosfilt(sos, x[:, sl], axis=0, zi=zi[:, :, sl])
            zi[:, :, sl] = z
            return sl, y
        out = np.empty_like(x)
        for sl, y in self.pool.map(one, parts):
            out[:, sl] = y
        return out

    def reset(self):
        self.cfg = None

    def step(self, mode, car, q, k, ncols, max_s=1.0):
        st, buf = self.st, self.st.data
        fs = st.fs
        band = nv.FILTERS[mode]
        cfg = (mode, car, q, k, ncols)
        n = buf.n
        qk = q * k
        if cfg != self.cfg:
            warm = 0.0 if band is None else (1.5 if band[0] < 10 else 0.03)
            start = n - int(ncols * qk + warm * fs)
            start = max(start, buf.oldest())
            start = -(-start // qk) * qk
            cap = 4 * ncols + 64           # room to line up several probes in time
            with self.lock:
                self.cfg = cfg
                self.p = start
                self.processed = 0
                self.B = start // qk
                self.B_start = self.B
                self.cap = cap
                self.bins = {f: np.full((cap, st.nch), np.nan, np.float32)
                             for f in ("mn", "mx", "mean")}
                self.carry = np.zeros((0, st.nch), np.float32)
                self.zi = None
                self.sos = (None if band is None else
                            nv._sos(band[0], band[1], fs / q).astype(np.float32))
        groups = nv.reference_groups(st, car)
        offsets = nv.stream_offsets(st)
        n = buf.n                       # process what is here now (never chase the head)
        if self.p > n:                  # stream restarted
            self.cfg = None
            return self.step(mode, car, q, k, ncols, max_s)
        while True:
            if self.p < buf.oldest() or n - self.p > 2 * fs + ncols * qk:   # behind: skip
                self.cfg = None
                return self.step(mode, car, q, k, ncols, max_s)
            end = min(n, self.p + int(max_s * fs))
            end -= (end - self.p) % q
            if end - self.p < q:
                return
            raw = buf[self.p:end]
            x = (raw.astype(np.float32) - offsets) * st.bit_volts
            if q > 1:
                x = x.reshape(-1, q, st.nch).mean(axis=1)
            if groups is not None:
                self._car(x, groups)
            if self.sos is not None:
                if self.zi is None:
                    self.zi = (signal.sosfilt_zi(self.sos)[:, :, None]
                               * x[:1][None, :, :]).astype(np.float32)
                x = self._filter(x)
            xs = x[::max(1, x.shape[0] // 4000)]
            if xs.shape[0] > 8:
                self.sd = (np.median(np.abs(xs - np.median(xs, axis=0)), axis=0)
                           / 0.6745).astype(np.float32)
            y = np.concatenate([self.carry, x]) if self.carry.shape[0] else x
            full = (y.shape[0] // k) * k
            if full:
                yr = y[:full].reshape(-1, k, st.nch)
                nb = yr.shape[0]
                with self.lock:
                    idx = (self.B + np.arange(nb)) % self.cap
                    self.bins["mn"][idx] = yr.min(axis=1)
                    self.bins["mx"][idx] = yr.max(axis=1)
                    self.bins["mean"][idx] = yr.mean(axis=1)
                    self.B += nb
            self.carry = y[full:]
            self.processed = getattr(self, "processed", 0) + (end - self.p)
            self.p = end

    def head_time(self):
        """Time (s) of the newest processed bin, or None."""
        r = self.time_range()
        return None if r is None else r[1]

    def time_range(self):
        """(oldest, newest) time (s) of the processed bins that are kept, or None."""
        with self.lock:
            if self.cfg is None:
                return None
            q, k = self.cfg[2], self.cfg[3]
            f = k * q / self.st.fs
            return max(self.B_start, self.B - self.cap) * f, self.B * f

    def window(self, ncols, fields, t_end=None):
        """ncols bins ending at the newest one (or at time t_end, if given and still kept):
        (arrays, index of the first bin)."""
        with self.lock:
            if self.cfg is None:
                return None, 0
            B = self.B
            if t_end is not None:
                q, k = self.cfg[2], self.cfg[3]
                B = int(min(B, max(B - self.cap + ncols, round(t_end * self.st.fs / (q * k)))))
            b0 = B - ncols
            idx = np.arange(b0, B) % self.cap
            out = {f: self.bins[f][idx].copy() for f in fields}
            if b0 < B - self.cap:
                for f in fields:
                    out[f][:B - self.cap - b0] = np.nan
        return out, b0


# --------------------------------------------------------------------------
# Live session: receivers + Recording/Stream objects the viewer can show
# --------------------------------------------------------------------------
def geometry_from_layout(st, probe_type, electrodes):
    """Probe geometry for the live stream from the electrode list sent with Probe setup."""
    import npx_recorder
    model = npx_recorder.probe_model(probe_type)
    el = npx_recorder.resolve_selection(model, electrodes)
    by_chan = {int(model["channel"][e]): e for e in el}
    if not by_chan:
        return False
    if len(by_chan) < st.nch:
        # channels not in the list keep their previous electrode (as in Open Ephys), or the
        # first electrode of that channel
        prev = getattr(st, "eidx", None)
        n_el = len(model["channel"])
        for c in range(st.nch):
            if c in by_chan:
                continue
            if prev is not None and c < len(prev) and 0 <= int(prev[c]) < n_el \
                    and int(model["channel"][int(prev[c])]) == c:
                by_chan[c] = int(prev[c])
            else:
                cand = np.where(model["channel"] == c)[0]
                if len(cand):
                    by_chan[c] = int(cand[0])
    if len(by_chan) < st.nch:
        return False
    e = np.array([by_chan[c] for c in range(st.nch)])
    st.eidx = e
    st.shank = model["shank"][e].astype(int)
    st.ypos = model["y"][e].astype(float)
    st.xpos = (model["x"][e] - model["x"].min()).astype(float)
    st.readout = np.arange(st.nch)
    st.probe_gen = "NP1" if model["kind"] == "NP1" else "NP2"
    return True


def geometry_from_recording(st, oebin):
    """Copy geometry from the newest recording of the same stream (Open Ephys saves the
    electrode positions)."""
    rec = nv.load_recording(oebin)
    base = st.name.replace(" (live)", "")
    cands = [s for s in rec.streams if s.is_probe and s.nch == st.nch]
    src = next((s for s in cands if s.name == base), None)
    if src is None and len({s.name for s in cands}) == 1:
        src = cands[0]
    if src is None:
        return False
    for a in ("ypos", "eidx", "shank", "xpos", "readout", "probe_gen"):
        setattr(st, a, getattr(src, a))
    return True


def discover(host="127.0.0.1", ports=range(5556, 5590, 2), timeout=0.8):
    """Find running ZMQ Interface plugins: ask each data port + 1 for a heartbeat answer,
    then listen briefly on the data port to learn which stream it sends (only while the
    stream runs). Returns [(data_port, stream_name or None)]."""
    if zmq is None:
        return []
    ctx = zmq.Context.instance()
    found = []
    lock = threading.Lock()

    def probe(port):
        req = ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(f"tcp://{host}:{port + 1}")
        try:
            req.send(json.dumps({"application": "NeuropixelsViewer",
                                 "uuid": APP_UUID, "type": "heartbeat"}).encode())
            if not req.poll(int(timeout * 1000)):
                return
            req.recv()
        finally:
            req.close()
        name = None
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.SUBSCRIBE, b"DATA")
        sub.connect(f"tcp://{host}:{port}")
        try:
            t_end = time.monotonic() + 1.5
            while time.monotonic() < t_end and name is None:
                if sub.poll(200):
                    parts = sub.recv_multipart()
                    try:
                        name = json.loads(parts[1])["content"].get("stream")
                    except (ValueError, KeyError, IndexError):
                        pass
        finally:
            sub.close()
        with lock:
            found.append((port, name))
    threads = [threading.Thread(target=probe, args=(p,), daemon=True) for p in ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 3)
    return sorted(found)


def pick_ports(found):
    """([probe ports], adc_port) from discover() results, probes sorted by stream name."""
    probes, seen = [], set()
    for p, n in sorted(found):
        if n and "adc" not in n.lower() and n not in seen:     # one port per stream
            seen.add(n)
            probes.append((n, p))
    probes.sort()
    adc = next((p for p, n in found if n and "adc" in n.lower()), None)
    ports = [p for _, p in probes]
    if not ports:
        ports = [p for p, n in found if not n][:1]
    return ports, adc


class LiveSession:
    """Owns the receivers. Calls on_ready(rec) from a background thread when the probe stream
    format is known; the viewer then shows rec like a recording."""

    def __init__(self, host="127.0.0.1", port=ZMQ_PORT, adc_port=None, geometry=None,
                 on_ready=None):
        """port: data port of the probe stream, or a list of ports (one per probe)."""
        if zmq is None:
            raise RuntimeError("The pyzmq package is missing - reinstall the viewer.")
        self.host = host
        self.geometry = geometry            # callable(st) -> fills probe geometry
        self.on_ready_cb = on_ready
        self.rec = nv.Recording(path=Path("Live"), fmt="Live (Open Ephys)")
        ports = list(port) if isinstance(port, (list, tuple)) else [port]
        self.probes = [ZmqReceiver(host, p, PROBE_SECONDS, self._ready, self._event,
                                   f"probe{i}") for i, p in enumerate(ports)]
        self.probe = self.probes[0]          # primary probe: time axis, status
        self.aux = (ZmqReceiver(host, adc_port, AUX_SECONDS, self._ready, self._event, "aux")
                    if adc_port else None)
        self.streams = {}
        self.ttl = {}
        self.ttl_version = 0
        self.lock = threading.Lock()
        self.paused = False
        self.proc = None            # processor of the probe stream
        self.procs = {}
        self.analog = None
        self.pending_events = []
        self.started = time.monotonic()
        for r in self.receivers:
            r.start()

    @property
    def receivers(self):
        return self.probes + ([self.aux] if self.aux is not None else [])

    def probe_streams(self):
        return [self.streams[r.role] for r in self.probes if r.role in self.streams]

    @property
    def primary(self):
        return self.streams.get("probe0")

    def stop(self):
        for r in self.receivers:
            r.stop()

    # ---- stream objects
    def _make_stream(self, r):
        info = r.info
        is_probe = r.role.startswith("probe")
        units = "µV" if is_probe else "V"
        st = nv.Stream(name=f"{info.name or r.role} (live)", fs=info.fs, data=r.buffer,
                       first_sample=r.origin, ch_names=info.ch_names,
                       bit_volts=np.full(info.nch, info.bit_volts, np.float32), units=units)
        st._offsets = np.zeros(info.nch, np.float32)
        st._live = r
        if is_probe:
            ok = False
            if self.geometry is not None:
                try:
                    ok = self.geometry(st)
                except Exception:
                    ok = False
            if not ok and info.nch == 384 and st.ypos is None:
                geometry_from_layout(st, "Neuropixels 2.0 - Multishank", list(range(384)))
            st._geometry_ok = ok
        return st

    def _ready(self, r):
        st = self._make_stream(r)
        with self.lock:
            self.streams[r.role] = st
            self.procs[id(st)] = LiveProcessor(st)
            if r.role == "probe0":
                self.proc = self.procs[id(st)]
            if r.role == "aux":
                self.analog = OnlineAnalogTTL(r.info.nch, r.info.fs, self._analog_edge)
                r.listeners.append(self.analog)
            self.rec.streams = [s for k, s in sorted(
                self.streams.items(), key=lambda kv: (not kv[0].startswith("probe"), kv[0]))]
            pend, self.pending_events = self.pending_events, []
        for args in pend:
            self._event(*args)
        if self.on_ready_cb:
            self.on_ready_cb(self.rec, r.role)

    # ---- offsets for the raw view (DC per channel, refreshed from the newest data)
    def update_offsets(self):
        for st in self.probe_streams():
            if st.data.n < 100:
                continue
            b = st.data.n
            snip = st.data[max(0, b - int(0.3 * st.fs)):b].astype(np.float32)
            st._offsets = np.median(snip, axis=0).astype(np.float32)
        aux = self.streams.get("aux")
        if aux is not None and aux.data.n > 100:
            b = aux.data.n
            snip = aux.data[max(0, b - int(2 * aux.fs)):b].astype(np.float32)
            lo, hi = np.percentile(snip, [1, 99], axis=0)
            aux._offsets = ((lo + hi) / 2).astype(np.float32)

    # ---- TTL marks
    def _time(self, r, sample_num):
        """Seconds on the probe time axis (both OneBox streams count from acquisition start)."""
        p = self.probe
        if p.info is None:
            return None
        return sample_num / r.info.fs - p.origin / p.info.fs

    def _add_edge(self, key, stream, name, line, up, t, analog=False):
        with self.lock:
            e = self.ttl.get(key)
            if e is None:
                e = dict(stream=stream, name=name, line=line, rise=np.zeros(0), fall=np.zeros(0),
                         analog=analog)
                self.ttl[key] = e
                self.rec.ttl = list(self.ttl.values())
                self.ttl_version += 1
            k = "rise" if up else "fall"
            e[k] = np.append(e[k][-5000:], t)

    def _event(self, r, stream, line, state, sample_num):
        if r.info is None or self.probe.info is None:
            with self.lock:
                self.pending_events.append((r, stream, line, state, sample_num))
            return
        if r.paused:
            return
        t = self._time(r, sample_num)
        name = "Sync / digital" if r.role.startswith("probe") else "ADC digital"
        self._add_edge((stream, "ev", line), stream, name, int(line), state, t)

    def _analog_edge(self, ch, up, start_index):
        r = self.aux
        if r is None or r.info is None or self.probe.info is None:
            return
        t = (start_index + r.origin) / r.info.fs - self.probe.origin / self.probe.info.fs
        nm = r.info.ch_names[ch] if ch < len(r.info.ch_names) else f"ADC{ch}"
        self._add_edge((r.info.name, "adc", ch), r.info.name, f"{nm} (threshold)", ch, up, t,
                       analog=True)

    def reset_ttl(self):
        with self.lock:
            self.ttl = {}
            self.rec.ttl = []
            self.ttl_version += 1
        if self.analog is not None:
            self.analog.state[:] = -1
            self.analog.thr = None
            self.analog.next_update = 0
            with self.analog.hist.lock:
                self.analog.hist.n = 0

    # ---- pause / resume
    def set_paused(self, on):
        self.paused = on
        for r in self.receivers:
            r.paused = on
            st = self.streams.get(r.role)
            if st is None:
                continue
            st.data = FrozenView(r.buffer) if on else r.buffer
        if not on:
            for pr in self.procs.values():
                pr.reset()

    def proc_for(self, st):
        return self.procs.get(id(st))

    # ---- status
    def status(self):
        p = self.probe
        if p.error:
            return f"Live: error - {p.error}"
        if p.info is None:
            age = time.monotonic() - self.started
            if age < 3:
                return f"Live: connecting to the ZMQ Interface at {self.host}:{p.port}…"
            if p.hb_last:
                return (f"Live: the ZMQ Interface on port {p.port} answers, but sends no data - "
                        "start the stream, and check that the plugin is set to the probe "
                        "stream (e.g. ProbeA)")
            return (f"Live: no ZMQ Interface answers at {self.host}:{p.port} - check the "
                    "data port shown in the plugin (◉ Live ▸ Live settings ▸ Find), and that "
                    "the plugin is in the signal chain")
        quiet = time.monotonic() - p.last_data
        s = f"LIVE {p.info.name} · {p.info.nch} ch · {p.info.fs:g} Hz"
        if quiet > 1.0:
            s += " · no data (stream stopped?)"
        if p.dropped:
            s += f" · {p.dropped} channel blocks dropped"
        more = [r.info.name for r in self.probes[1:] if r.info is not None]
        if more:
            s += " · also " + ", ".join(more)
        return s
