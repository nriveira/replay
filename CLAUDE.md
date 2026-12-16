# replay

Offline backtesting of the **Ripple Detector** Open Ephys plugin (nriveira/ripple-detector) against
sharp-wave ripples verified by hand in ephys-core (nriveira/ephys-core). The three repositories form
one loop: the plugin's parameters are simulated here, scored against ephys-core's labels, the results
rank which plugin feature to build next, and recordings are rerun through Open Ephys to check the
simulation against the real plugin and measure real latency.

**Read `MANIFEST.md` first.** It holds the loop, the locked decisions, the scoring rules and the
methodological hazards. Do not re-litigate decisions recorded there without saying so explicitly.

## What done looks like

For a target precision / recall / latency budget: the plugin configuration that meets it, measured on
hand-verified ripples, with its latency decomposed (filter, Hilbert, smoothing, time threshold, block
wait) and confirmed by a rerun through the GUI — plus a ranked backlog of plugin features that would
move it further.

## Structure

```
src/replay/
  params.py        PluginParams: the plugin's parameters under its own names; from settings.xml
  plugin_sim.py    the plugin's online path in Python (filter, methods, calibration, vetoes, blocks)
  data.py          Inputs: the plugin's channels from a recording, via ephys-core
  groundtruth.py   LabelSet: ephys-core review exports (yes / no / unsure), several raters
  scoring.py       matching, two precisions, latency, fraction remaining, veto attribution
  backtest.py      simulate + prototype vetoes + score
  prototypes.py    candidate features not in the plugin (sharp-wave conjunction, coincidence)
  gaps.py          miss reasons, veto curves, one-at-a-time ranking (the plugin backlog)
  review_queue.py  unreviewed triggers, for the next review round in ephys-core
  sweep.py         declared sweep (TOML) -> tidy tables under results/
  openephys.py     GUI HTTP API, rerun, decision-log / TTL readers, sim-vs-plugin comparison, baseline from log
  session.py       a session folder -> how the loop ran (Record Node, streams, channels, block size, warnings)
  export.py        a session -> one stream the File Reader plays through the real plugin, + original clock
  versus.py        plugin as run vs rerun vs simulation, scored side by side, onset agreement
  designs.py       detector design space (IIR/FIR, RMS/Hilbert/wavelet/TKEO/band ratio, decision hop) + cost
                   model: MACs, latency parts, and whether it runs on the PC, needs an FPGA, or is offline only
  filterstudy.py   one-at-a-time filter changes, each across thresholds, read at a fixed false-trigger rate,
                   with paired block-bootstrap intervals
  space.py         every parameter the plugin registers, with its role (tuned / threshold / channel / output ...),
                   search grid and when it applies; tests/test_plugin_space.py parses the plugin and fails on a gap
  tune.py          replay-tune: coordinate search over the plugin's own parameters at a fixed trigger rate, a
                   categorical value judged with its dependent settings tuned, profile around the optimum,
                   candidate movement gates on top, paired bootstrap against the start
  _kernels.py      numba-compiled adaptive-baseline loops (optional extra "fast"), held equal to the Python loops
  catalog.py       every recording session of an animal and its pipeline stage, read from the drive; context metadata
  performance.py   per session: the plugin as run vs the other detectors (evaluation.json, causal variants, replay
                   runs on hand or proxy labels), and links to view the individual ripples
  dashboard.py     the session status page (local server, Save writes metadata/sessions.toml)
  cli.py           replay-sessions / replay-init / -backtest / -sweep / -gaps / -export / -rerun / -compare / -versus / -designs / -filters / -tune
tools/plugin_harness.cpp   drives the plugin's own C++ detection code for the parity test
configs/           sweep files (one per session / question)
labels/            hand-verified label exports (committed: they are the ground truth)
metadata/          sessions.toml: what the animal was doing per session (sleep box, linear track, open field ...)
data/              gitignored — never committed
results/           gitignored — sweep outputs
```

## Commands

```
uv sync
uv run replay-sessions U1                       # status page of every session: stage + behavioural context
uv run replay-init U1/20261210RecordWVideo/2026-12-10_17-27-41 --labels ../labels/20261210_swr_v1_labels.csv --out configs/u1_20261210_as_run.toml
uv run pytest                                   # all tests; the parity test needs ../ripple-detector and g++
RIPPLE_DETECTOR_DIR=/path/to/ripple-detector uv run pytest tests/test_plugin_parity.py
uv run replay-backtest configs/example_1210.toml    # base parameters: metrics, misses, veto curves
uv run replay-sweep configs/example_1210.toml       # the [sweep] grid -> results/<name>/<date>/
uv run replay-gaps configs/example_1210.toml --radiatum A_CH12   # ranked backlog of changes
uv run replay-rerun configs/example_1210.toml --chain chain.xml --record-to /path --seconds 600   # GUI running
uv run replay-compare configs/example_1210.toml /path/to/rerun/recording
uv run replay-compare configs/u1_20261210_as_run.toml --ttl          # older plugin builds: against its TTL output
uv run replay-export configs/u1_20261210_as_run.toml /path/to/export   # one stream for the File Reader
uv run replay-versus /path/to/export/<name>_export.toml --plugin <session folder> --rerun <rerun folder>
uv run replay-designs configs/u1_20261210_designs.toml --no-plugin     # design grid with cost and platform
uv run replay-filters configs/u1_20261210_designs.toml                 # what each filter parameter is worth
uv sync --extra fast                                                   # numba: ~10x faster adaptive-baseline simulation
uv run replay-tune configs/u1_20261210_tune.toml                       # best plugin settings at the [tune] rate
uv run --with matplotlib --with pandas python tools/plot_tune.py figs results/<name>/tune/<stamp>
```

## Keeping the simulation faithful

`plugin_sim.py` mirrors `ripple-detector/Source/DetectionMethods` and `RippleDetector::processRipples`.
When the plugin changes there (a method, the filter, the noise veto, calibration, a new parameter),
change `plugin_sim.py` and `tools/plugin_harness.cpp` to match and run `tests/test_plugin_parity.py`
against that plugin checkout: every onset must land on the same sample with the same decision. Never
loosen that test to make it pass; a mismatch is a bug on one side. Details the parity test pins down
(do not "simplify" them away): float32 between stages, `ceil(float fs * ms / 1000)` sample counts,
`(float)` casts of SD parameters, RMS windows restarting at every block, calibration ending on a block
boundary, z in the log computed with the baseline as it stands after the block, the baseline state in double
(NumPy 2 keeps `np.float32 - float` in float32: cast the feature value before adapting).

When the plugin gains a parameter, `tests/test_plugin_space.py` fails until it is added to `replay.space.SPACE`
with a role (and, when it changes detections, to `PluginParams`, `plugin_sim.py` and a search grid). Mov. Detect
ACC / EMG (`plugin_sim.legacy_movement`) lives in RippleDetector.cpp, outside the parity harness: keep it in step
by reading `processMovement` / `evalMovement`.

## Data

Recordings are read through ephys-core and named relative to its data root (`ephys-paths`); no
absolute data paths in code, configs or tests. Tests use synthetic inputs only (`tests/conftest.py`).

| What | Where |
|---|---|
| Hand-labelled SWRs, 2026-12-10 (U1) | label CSVs exported from ephys-core review pages; copy into `labels/` |
| The recordings | the data root (external drive), via ephys-core |
| cnn-ripple, CRCNS hc-11 (later stage) | `data/`, gitignored; see MANIFEST §7 |

Gotchas that have already cost time:

- cnn-ripple's `.dat` is **30 kHz, not 1250 Hz**; mean labelled ripple duration must come out near 50 ms.
- `ripples.csv` contains events sharing an onset; loaders must not assume disjoint intervals.
- GLANCE broadband streams skip sample numbers (19 times, 0.37 s, on 2026-12-10): the plugin processes the samples
  it gets, so decisions are simulated gap-free and timed through `Inputs.t` (do not assume `t0 + i / fs`).
- The plugin calibrates at acquisition start, usually before Record: the recording does not hold its calibration.
  `replay-compare --baseline-from-log` backs the plugin's baseline out of the decision log (fidelity only).
- On 2026-12-10 an older plugin build ran (RMS, Adaptive, no decision log, no in-plugin filter) behind an Open Ephys
  Bandpass Filter; Record Node 121 recorded after both, so its BroadbandStream-B is the plugin's input.
- GLANCE LFP streams time by `sample_numbers / fs`; the decision log's `sample_number` is that stream's
  clock, which is what `replay-compare` aligns on.

## Running and testing

Sweeps over long recordings and reruns through the GUI run **locally**, where the data drive and the
Open Ephys GUI are. Cloud sessions can edit code and run the tests (synthetic data, and the parity test
against a ripple-detector clone).

Two tests are mandatory for anything in the streaming path, prototypes included (`tests/test_causality.py`):

1. **Causality test.** Feed an impulse; assert the output is identically zero before t=0. `filtfilt` and
   any whole-recording statistic are disqualifying in an online detector.
2. **Baseline-leakage test.** Assert that running statistics are computed from trailing samples only
   (the calibration blocks), and that the warm-up window is excluded from scoring.

These exist because the easiest way for this project to produce a confident wrong answer is an online
detector that quietly sees the future.

## Conventions

- All dates YYYY-MM-DD.
- Never commit anything under `data/` or `results/`. Label exports in `labels/` are committed.
- Credentials (CRCNS and any other) come from environment variables, never from a file in the repo.
- Results are written as tidy long-format tables; a sweep is a declared configuration file, not logic
  accumulated across scripts.
- Compare configurations on the same scored span (`backtest.score_sim(..., scored_from=...)`; `rank` and
  `run_sweep` do this) — calibration length differs between configurations.
- Report `fp_unreviewed` beside every precision: with candidate-review labels it is what is unmeasured.
- Do not rank by `f1_reviewed` alone across thresholds: unreviewed triggers cost it nothing, so it always
  prefers firing more. Compare at a fixed false-or-unreviewed trigger rate (`replay-filters`, `rate_per_min`).

## Status reporting (required — keep this section)

This project sits inside a managed portfolio. A separate manager instance
reads exactly one file here: `STATUS.md` at the project root. It reads
nothing else, so STATUS.md is this project's entire voice.

- Update `STATUS.md` at the end of every working session, and whenever
  state, blockers, or dates change. Set the `Updated:` line each time.
- Keep the template's structure: `Updated:`, State, Blockers, Next,
  References. The manager parses those headings.
- All dates are YYYY-MM-DD. No update for 21+ days reads as stalled; a past
  due date under Next reads as overdue.
- Blockers are quoted verbatim in the digest — write each one to stand on
  its own.
- Work only inside this project directory. Never edit the portfolio root,
  other projects, or anything under `Organization/`.
