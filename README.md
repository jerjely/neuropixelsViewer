# Neuropixels Viewer

Viewer, live display and recording control for **Neuropixels** recordings made with
**Open Ephys** (binary format) or **SpikeGLX** – one window for looking at the traces
(channels grouped and coloured by shank, ordered by depth, switchable filters and
reference like SpikeGLX), live traces from a running Open Ephys, starting/stopping
recordings with two timers, choosing electrodes, TTL marks, quick spike detection,
export for Toothy and preparation/curation for Kilosort 4.

## Screenshots

![Open Ephys recording of a 4-shank NP2.0 probe, AP band with median reference per shank, channels coloured by shank and ordered by depth, TTL marks from the probe and the OneBox ADC.](docs/screenshots/01_traces_by_shank.jpg)

![Shanks side by side with channels selected on the probe map and threshold spike detection on one channel (waveforms and ISI histogram on the right).](docs/screenshots/02_shanks_side_by_side.jpg)

![Spike detection on all channels: one tick per detected spike, per channel and shank, instead of the traces.](docs/screenshots/03_spikes_all_channels.jpg)

![Live traces from a running Open Ephys (two probes side by side) with the recording panel: stream and recording timers, folder naming and markers.](docs/screenshots/04_live_two_probes.jpg)

![Probe setup: choosing electrodes on a 4-shank probe and sending them to Open Ephys; grey sites are still free, dark red ones would take a channel already in use.](docs/screenshots/05_probe_setup.jpg)

![Toothy's results brought back: dentate spikes DS1 and DS2 and sharp-wave ripples marked on the exported shank, with the events table for jumping between them.](docs/screenshots/06_toothy_dentate_spikes.jpg)

## Download and install

Take the installer for your computer from the
[latest release](https://github.com/jerjely/NeuropixelsViewer/releases/latest):

| Computer | File | Installs to |
|---|---|---|
| Windows 10/11, 64-bit | `NeuropixelsViewer-<version>-Windows-setup.exe` | your user folder (no administrator rights), Start menu entry, optional desktop shortcut |
| Mac with Apple silicon (M1–M4) | `NeuropixelsViewer-<version>-macOS-AppleSilicon.pkg` | /Applications |
| Mac with an Intel processor | `NeuropixelsViewer-<version>-macOS-Intel.pkg` | /Applications |

Nothing else is needed to view recordings: Python and all packages are inside.

**The installers are not signed**, so the first time:

- **Windows:** "Windows protected your PC" → **More info** → **Run anyway**.
- **Mac:** if macOS refuses to open the package, open **System Settings → Privacy &
  Security**, scroll down to the message about the package and click **Open Anyway**,
  then open the package again.

The version is shown in the window title and under **Help → About**.

### Install alongside, if you use these parts

These need their own programs or drivers, so they are not inside the installer; the
viewer works without them and only those buttons need them:

| Part of the viewer | Needs |
|---|---|
| Recording control (● Recording), Probe setup | [Open Ephys GUI](https://open-ephys.org/gui) 1.0 or newer with the **Neuropix-PXI** (OneBox) plugin, HTTP server on (default) |
| Live traces (◉ Live) | the **ZMQ Interface** plugin in Open Ephys (Plugin Installer, Ctrl-P), one per probe – see *Live traces* below |
| Send to Toothy | [Toothy](https://elifesciences.org/reviewed-preprints/112308) in its own Python environment (it needs Python 3.11 and PyQt5); point the viewer to it the first time you press *Send to Toothy* |
| Spike sorting | Kilosort 4 runs on Google Colab from the notebook that *Prepare for sorting* writes (no GPU or install needed here) |

SpikeGLX itself is not needed to open SpikeGLX recordings.

## Opening recordings

Open a folder (Open… button, Ctrl+O, or drag it onto the window). Everything inside is
found automatically and listed under *Recording*. The **Open…** menu also has *Open several
folders…* (Ctrl/Cmd- or Shift-click folders in the dialog) and *Add folders to the list…*
(Ctrl+Shift+O); dropping several folders opens them all (hold Shift to add instead).

- **Open Ephys:** a Record Node folder, a recording folder or a `structure.oebin`.
- **SpikeGLX:** a run folder (e.g. `myrun_g0`), or drag in any `.bin`/`.meta` file of the run.
  Each probe's AP (and LF, for NP1.0) file shows up as a stream (`imec0.ap`, `imec0.lf`),
  plus the NIDQ / OneBox (`obx`) analog inputs. Gains, shank and site positions come from
  the `.meta` files (`~snsGeomMap`, or `~snsShankMap` for older SpikeGLX versions).
  Digital lines (imec sync channel, NIDQ/OneBox digital words) are decoded in the
  background and appear as TTL lines when done; for long AP files this can take a minute.
  Each SpikeGLX file is shown on its own clock starting at 0 (probe and NIDQ/OneBox can
  drift by a few ms over long recordings, as with any unsynchronised streams).

## What it shows

- **Shank colours / order:** shank = electrode_index // 1280 (NP2.0 multi-shank layout),
  taken from `structure.oebin`. Single-shank probes show as one shank. Within a shank,
  channels run from the top of the shank (top of the plot) to the tip.
- **Tip on top:** reverses the depth order (probe tip at the top) in both the traces and
  the probe map. The choice is remembered.
- **Probe map** (left): electrode positions per shank; hovering a trace highlights its site.
- **Filters:** Raw, AP (300–6000 Hz) or LFP (1–300 Hz, computed at 2.5 kHz).
- **Reference:** none, median per shank (CAR), or **global demux** – the median of the
  channels the probe digitises at the same moment (same ADC time slot; like SpikeGLX/CatGT
  `-gbldmx`). Also available in spike detection and Prepare for sorting.
- **Analog → TTL…** finds edges on analog inputs (photodiode, triggers on the OneBox/NIDQ
  ADC): automatic or fixed threshold with hysteresis, minimum pulse width, falling-edge
  onset option. The edges are drawn as TTL lines on all traces.
- **Traces / Heatmap** view. Heatmap works best for LFP.
- **TTL lines** from all streams: solid = rising edge, dashed = falling edge. Times of
  the ADC stream are relative to its own first sample, so they can be off from the
  probe by a few ms across a long recording (separate clocks).
- **Stream** list also lets you look at the 12 OneBox ADC inputs (photodiode, triggers...).

## Controls

| | |
|---|---|
| Drag on the traces | scrub through time (left/right) and channels (up/down) |
| Mouse wheel on traces | zoom channels |
| Ctrl/Cmd + wheel | trace amplitude (Gain ×) - taller / smaller traces, rows stay put |
| Shift + wheel | shorter / longer time window (keeps the centre) |
| ← / → | previous / next window (Shift: quarter window) |
| ↑ / ↓ | smaller / larger trace spacing |
| Space | play / pause (smooth scrolling; speed 0.1x–8x next to Play) |
| 1 – 8 / 0 | show only shank 1–8 / all shanks (or Ctrl/Cmd-click a shank box) |
| Side by side | one panel per shank, next to each other, same time axis |
| Right-click a shank box | change that shank's colour (traces, probe map; remembered) |
| Click a trace | threshold spike detection on that channel (Esc closes) |
| Auto | rescale spacing (10× median noise) |
| Save PNG | screenshot of the current view |

## Picking electrodes shank by shank (Save for recording)

Look at one shank (e.g. live, with a survey layout), select the good channels on the probe
map and press **Save for recording** (under the probe map). This keeps those electrodes as
the pick for that shank and probe; saving the same shank again replaces its pick. Do it for
every shank. In **Probe setup ▸ Picked in the viewer**, the ticked picks are outlined in
yellow on the probe as a guide; select around them by hand (Ctrl-drag adds), then **Send
to Open Ephys**. Dark red sites show channels that are already taken.

## Two probes (Probes side by side)

With more than one probe in a recording or in the live view (e.g. ProbeA and ProbeB),
tick **Probes side by side**: each probe gets its own panel on the same time axis, with
the same filter, reference and spacing. The current probe (Stream menu) is marked; its
shank checkboxes, probe map, spike detection and selection apply to it. Click a trace of
the other probe to make that probe the current one. Live, both panels show the same
moment. In the live view, time is seconds since the Open Ephys stream started.

**Side by side** (next to the shank checkboxes) is different: it puts the shanks of the
current probe next to each other.

## Colours

**Colour…** (under the probe map): give the selected electrodes their own colour (in
the traces, the probe map and the spike view), set them back to their shank colour, or
change a shank's colour (also: right-click a shank checkbox). Colours are remembered
per electrode, so the same electrodes keep their colour in other recordings.

## Spike detection (click a trace)

The clicked channel is drawn in white and a panel opens on the right. Spikes are
threshold crossings of the AP-band signal (300–6000 Hz, with the CAR setting of the main
view) at *k* × noise SD (noise = median absolute deviation / 0.6745, estimated from
snippets across the whole recording), negative / positive / both, with a dead time.
Peaks are marked with ▼ on the trace and the threshold is drawn as a dashed line (in AP
view). "Visible window" updates as you move; "Run on whole recording" scans the entire
file in the background. Shows waveforms (mean in yellow), rate, ISI histogram and the
fraction of ISIs < 2 ms; "Export spike times…" saves a CSV. This is a quick
threshold detector for checking activity, not spike sorting.

## Selecting channels and exporting for Toothy

Drag a rectangle on the probe map (left) to select sites (only the sites inside it, e.g.
half a shank). **Alt/Option-drag** selects only the electrode column where the drag
starts (over the depth range you drag); **double-click** selects a whole column.
Ctrl/Cmd or Shift adds another region to the selection (doing it again over a region that
is already selected removes it; works with all of these); clicking a site
toggles it; right-drag scrolls and Ctrl/Cmd-wheel zooms the map sideways. On the map the
columns are drawn further apart than in reality so they are easy to hit; the exported
probe file uses the real positions. **Send to Toothy…**
writes the selected channels as LFP (low-pass + resampled, default 1000 Hz = Toothy's
default; µV; optional shank-median subtraction, off by default for CSD work):

- `<name>.mat` – `data` (samples × channels), `fs`, `units` = 'uV', channel names, shank and
  site positions. Toothy reads fs and units from it automatically. Files over ~1.9 GB are
  written as `.npy` instead (then enter the sampling rate and units in Toothy).
- `<name>_probe.json` – probeinterface probe file with the site positions, shank IDs and
  channel mapping (column *i* of the data = device channel *i*). Load it as the probe in
  Toothy's data ingestion window.
- `<name>_info.json` – source recording, time range and which channel is in which column.

With Toothy installed separately (it needs its own Python 3.11 with PyQt5 and older
packages, so it cannot run inside the viewer – install it in its own conda environment as
its authors describe), *Open in Toothy after exporting* starts Toothy with its file dialogs in the export folder and the exported probe
preselected as Toothy's preferred probe. The first time, use *Locate Toothy…* in the same
window and pick that environment's python (or the `toothy` program).

### Bringing Toothy's results back (dentate spikes DS1 / DS2)

After Toothy has analysed the exported file (event channels saved, and DS1/DS2
classified in its DS classification window), choose **Toothy results ▾ → Import Toothy
results…** and pick Toothy's output folder (the one with the `DS_DF_probe…-shank…` files).
The viewer reads the `_info.json` that *Send to Toothy* wrote next to the export (it asks for
it if it can't find it), so the events land at the right time of the recording and on the
right shank:

- **DS1** (magenta ▼), **DS2** (yellow ▼), dentate spikes not yet classified (grey) and
  **sharp-wave ripples** (violet ▼) are marked on the traces, spanning the exported
  channels of that shank; each type can be hidden in the menu.
- The hilus (DS), ripple and theta channels Toothy used are labelled on their traces.
- **Events table…** lists every event (type, time, shank, amplitude, half-width); click a
  row, or use ◀ Prev / Next ▶, to jump to it. **Summary…** shows counts and rates.
- The import is remembered: opening the recording again shows the results again.
  *Forget these results* removes them.

## Spikes on all channels (Detect spikes → Show spikes)

**Detect spikes (all channels)…** runs the same threshold detection as clicking a trace,
on every channel: AP band 300-6000 Hz (zero-phase), the current reference (CAR per shank
or global demux), threshold in × robust noise SD per channel, polarity and dead time.
"Count a spike seen on neighbouring sites once" keeps only the largest of events within
0.4 ms and 40 µm on the same shank (both adjustable). Range: whole stream, the shown
window, or from-to. It runs in the background; you can keep browsing.

**Show spikes** then replaces the traces with one tick per spike per channel (shank
colours, same layout, side by side, TTL marks, playback). Hovering a channel shows its
spike rate. Right-click **Show spikes** to save the spikes (.npz or .csv: time, sample,
channel, shank, depth, amplitude, plus per-channel noise and rate) or to forget them.
This is threshold detection per channel, not spike sorting into units.

## Recording with Open Ephys (● Recording)

Open Ephys (v0.6 or newer, e.g. 1.0 with the Neuropix-PXI / OneBox plugin) keeps driving
the hardware; this panel controls it through Open Ephys's built-in HTTP server (port
37497, on by default; *File ▸ Enable HTTP server*). Start Open Ephys with your saved signal
chain (OneBox + Record Node), then press **● Recording** in the viewer.

- **Start/Stop stream** and **Record/Stop recording** are separate: stopping a recording
  keeps the stream running. Two timers (stream / recording) like SpikeGLX.
- **Next recording:** folder, animal, condition and run number (counts up). The folder is
  `<animal>_<date_time>_<condition>_runNN`, a new one for every recording.
- **Mark** sends a text marker into the recording (saved by the Record Node).
- **This session:** every recording with start, duration, folder and notes; double-click
  opens it in the viewer, right-click renames the folder, adds notes (also written to
  `notes.txt` in the folder) or shows it in Explorer/Finder.
- **Probe setup…:** asks Open Ephys for the connected probes and shows the whole probe.
  Select electrodes by dragging (Ctrl/Cmd or Shift adds more spots, again over a selected
  spot removes it, Alt/Option = one column, double-click = column), presets (e.g. 96 per shank from a depth), the layout of an
  earlier recording, or SpikeGLX IMRO files (load and save). Electrodes that share a
  channel replace each other with the same rules as Open Ephys. **Send to Open Ephys**
  applies the electrodes and reference; a running stream is stopped and started again
  automatically. With fewer than 384 electrodes, **Record and show only these channels**
  makes the Record Node save only them, the ZMQ Interface send only them, and the live
  view show only them (the probe always delivers 384 channels; the rest are not used).
  Selecting all 384 again switches everything back to all channels.

## Live traces (◉ Live)

The viewer shows the running Open Ephys stream in the same trace display as recordings,
with the same filters (Raw / AP / LFP), reference (median per shank or global demux),
shank colours, side-by-side shanks, heatmap and TTL marks - so you do not need the LFP
Viewer or Probe Viewer in Open Ephys.

One-time setup in Open Ephys (also under *◉ Live ▸ How to set up…*):

1. *File ▸ Plugin Installer* (Ctrl-P) → install **ZMQ Interface**.
2. Put **ZMQ Interface** (Sinks) in the signal chain after the OneBox source and choose
   the probe stream (e.g. ProbeA). Keep its data port at **5556**.
3. Optional, for TTL marks from the OneBox ADC: a second ZMQ Interface on the
   **OneBox-ADC** stream with data port **5558**. Then tick the ADC in
   *◉ Live ▸ Live settings*. ADC channels that swing (photodiode, trigger) are
   thresholded automatically, and lines set to digital in the OneBox panel arrive as
   TTL events. The OneBox sync line on the probe stream is shown too.
4. Save the signal chain (*File ▸ Save*).

Then press **◉ Live** (or tick *Show live traces while the stream runs* in the Recording
panel, so it starts with the stream). "● LIVE - Open Ephys" appears in the Recording list.

- The live view uses causal filters, like SpikeGLX. **Pause live** (Space) freezes the
  view; while paused you can scroll back through the last 12 s with zero-phase filters,
  click a channel for spike detection, or select channels. **Resume live** goes back to now.
- The probe map is taken from the electrodes you last sent with *Probe setup*, or from
  the newest recording in the *Save in* folder, whichever is newer. If you changed the
  electrodes in Open Ephys itself, use *◉ Live ▸ Probe map from a recording…*.
- Live view only reads the data; what is saved is still decided by Open Ephys's Record
  Node.
- It needs a few CPU cores. Every 384-channel block arrives as 384 small messages, which
  costs about half a core; filtering costs about another 0.2-0.4 cores. If the status
  line reports dropped blocks, close other programs or choose fewer channels in the ZMQ
  Interface plugin.

## Spike sorting: prepare → Kilosort4 on Colab → curate here

**1. Prepare for sorting…** (toolbar). Replaces the CatGT step and works for Open Ephys
and SpikeGLX recordings alike:
- tick the recordings to concatenate (drag to reorder; *Add recordings from folder…* for
  other sessions with the same probe settings);
- high-pass (300 Hz), median subtraction per shank (like CatGT `-gblcar`), artefact
  blanking (all channels zeroed where the median signal across channels exceeds the
  threshold, like `-gfix`), optionally leaving out the channels selected on the probe map;
- writes a folder with `continuous.bin` (Kilosort input, int16), `probe_ks.json`,
  `recording.json` (where each recording starts, TTL events on the joined time axis,
  channel map), `aux.bin` (analog inputs, unchanged) and **`run_kilosort4.ipynb`**.

**2. Colab:** upload the folder to Google Drive (e.g. `MyDrive/kilosort/<name>`), open
`run_kilosort4.ipynb`, choose a GPU runtime and *Run all*. The results land in
`kilosort4/` inside the folder (with `params.py` already pointing to `../continuous.bin`).
Bring the folder back (or sync Drive) and open it in the viewer.

**3. Curate** (Units panel, opens automatically with the folder). Existing Kilosort
output folders from the CatGT pipeline can be opened too (the raw `.ap.bin` is found via
`params.py` or next to the folder).

| | |
|---|---|
| Unit table | label, spikes, rate, amplitude, peak channel, shank, depth, ISI violations, Kilosort label and contamination; click headers to sort, filter by label or visible shanks |
| Select units | spikes appear as coloured dots on their peak channel in the traces; waveforms (on the probe layout), auto/cross-correlograms and amplitude-vs-time update |
| Alt+G / Alt+M / Alt+N | label good / mua / noise (then moves to the next unit) |
| G | merge the selected units |
| Drag on the amplitude plot, then K | split the spikes inside the rectangle into a new unit |
| Tab / Shift+Tab, double-click | jump the traces to the next / previous spike of the unit |
| Ctrl+Z | undo · **Ctrl+S** save |
| Right-click units in the table | set their colour, colour by shank, reset (saved in `unit_colors.json`) |
| Export spike times… | `.npz` with spike times of good units (joined time and time within each original recording, recording index) + `_units.csv` summary |

Saving writes Phy's files (`spike_clusters.npy`, `cluster_group.tsv`; the originals are
kept as `spike_clusters_original.npy`), so Phy can still open the same folder.

Data is processed in small blocks on background threads and cached, so the window stays
responsive, stepping back is instant and playback scrolls smoothly. During playback the
blocks ahead are prepared in advance; if processing can't keep up (e.g. 8x on a slow PC)
it shows "Buffering…" briefly and continues. Hover over a trace for channel name, shank,
depth and electrode index in the status bar.

## Install from source (for development)

Needs Python 3.10 or newer.

```bash
git clone https://github.com/jerjely/NeuropixelsViewer.git
cd NeuropixelsViewer
python -m pip install -r requirements.txt
python npx_viewer.py [recording folder]
```

Or use the scripts in the repository folder, which make a separate environment and a
shortcut:

- **Windows:** `Install.bat` (finds Miniconda/Anaconda, makes its own environment in
  `%LOCALAPPDATA%\NeuropixelsViewer`, Desktop and Start-menu shortcuts; `Uninstall.bat`
  there removes it).
- **macOS:** `Install.command` (uses Python 3.10+ from conda, python.org or Homebrew, own
  environment in `~/Library/Application Support/NeuropixelsViewer`, app in
  `~/Applications`; `Uninstall.command` removes it).

A synthetic recording for trying things out (Open Ephys and SpikeGLX format, 384
channels, units, LFP, TTLs, photodiode on the ADC):

```bash
python npx_testdata.py --seconds 12 --out NPX_test_recording
```

### Self-test

```bash
python npx_viewer.py --selftest report.txt          # from source
NeuropixelsViewer --selftest report.txt             # built app
```

It makes a small synthetic recording and runs loading (both formats), filters and
references, TTLs, analog → TTL, spike detection, exports, sorting preparation and
curation, the electrode model, the live-data path (a local stand-in for the ZMQ
Interface plugin) and the main window. Exit code 0 = all passed. Every release build runs
it on the built app before packaging, so a broken installer is not released.

## Making a release

The installers are built by GitHub Actions (`.github/workflows/build-installers.yml`) on
Windows, macOS 15 Apple silicon and macOS 15 Intel machines.

- **With a tag:** in GitHub Desktop, *History* → right-click the commit → *Create Tag…* →
  `v1.0.0` → *Push origin*. (Command line: `git tag v1.0.0 && git push origin v1.0.0`.)
- **From the Actions tab:** *Actions → Build installers → Run workflow*, type the version
  (e.g. `1.0.0`) – the workflow creates the tag and the release itself. With the box
  empty it only builds and tests; the installers are then kept as artifacts of the run.

About 15–25 minutes later the release **Neuropixels Viewer 1.0.0** appears under
*Releases* with the three installers. The version shown in the app comes from the tag.

Repository layout:

| Path | What |
|---|---|
| `npx_viewer.py` | the app (viewer, live view, main window) |
| `npx_live.py`, `npx_recorder.py`, `npx_sorting.py`, `npx_toothy.py` | live data, Open Ephys control / probe setup, sorting, Toothy results |
| `npx_selftest.py`, `npx_testdata.py` | self-test and synthetic recordings |
| `version.py` | version (written from the tag by the build) |
| `assets/` | app icon (PNG, .ico, .icns) |
| `install/` | PyInstaller recipe, Inno Setup script, macOS package script, CI helpers |
| `Install.bat`, `Install.command`, … | install from source |

## License

MIT – see [LICENSE](LICENSE). © Gergely Szarka
