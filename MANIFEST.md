# replay — project manifest

2026-12-15 · supersedes the 2026-07-31 draft (a cross-algorithm benchmark on public datasets, which
is now the last stage below rather than the whole project)

## 1. Goal

Backtest the **Ripple Detector** Open Ephys plugin offline, against sharp-wave ripples verified by hand,
so that every change to the plugin is decided by measured precision, recall and latency rather than by
argument — and so that the backtest itself says which plugin feature to build next.

`replay` is one of three repositories that close one loop:

```
                    parameters (settings.xml, decision-log header)
   ripple-detector ───────────────────────────────────────────────▶ replay.plugin_sim
   (Open Ephys plugin,                                               (the same online path, Python,
    C++, runs online)                                                 checked sample-for-sample
          ▲                                                           against the plugin's C++)
          │ backlog: which feature / parameter                              │ decisions
          │ moves the objective most                                        ▼
   replay.gaps ◀───────────────────────────────────────────────────  replay.scoring
   (miss reasons, veto curves,      scores                           (precision, recall, FP/min,
    one-at-a-time ranking)                                            latency, fraction remaining)
          │                                                                 ▲
          │ unreviewed triggers (queue.csv)                                 │ hand-verified ripples
          ▼                                                                 │
   ephys-core  ─────────────── review pages, exported labels ───────────────┘
   (loaders, causal_swr, review)

   replay.openephys: rerun the recording through Open Ephys + the real plugin with the same
   parameters → the plugin's decision log must equal the simulation (fidelity), and with the
   stimulus looped back to a digital input, the real trigger latency next to the simulated one.
```

| Repository | Role in the loop |
|---|---|
| [ripple-detector](https://github.com/nriveira/ripple-detector) | The thing being backtested. Its `Source/DetectionMethods` are JUCE-free, which is what lets replay compile them into a parity test. It writes a decision log of every candidate onset. |
| [ephys-core](https://github.com/nriveira/ephys-core) | Loads the recordings (memory-mapped Open Ephys, data root, settings.xml parameters), and makes the ground truth: `causal_swr` proposes candidates, `review` pages let a person label them, their CSV export is what replay scores against. |
| replay (this repo) | Simulates the plugin, scores it, explains the misses, ranks the changes, queues events for review, and drives reruns through the GUI. |

## 2. The loop, step by step

1. **Parameters in.** `PluginParams` uses the plugin's own parameter names (`ripple_std`, `time_thresh`,
   `smooth_ms` ...). It is read from a recording's settings.xml (what the plugin actually ran with) or
   written in a sweep file.
2. **Simulate.** `plugin_sim.simulate` reproduces the online path in the plugin's order: noise subtraction,
   in-plugin notch + Butterworth filter, the four methods (RMS, Envelope, TKEO, Hilbert all-pass or FIR),
   block-wise calibration (Fixed interval, or Immobility from ripple-detector PR 2), the dual-threshold
   state machine with refractory and max duration, Fixed or Adaptive baseline, the noise-channel veto,
   the accelerometer veto (`ACC m/s2`), and Stim. Lockout. Output: one row per onset, with the decision
   log's columns.
3. **Score.** Against hand-verified ripples from ephys-core (`groundtruth.LabelSet.from_review_csv`), with
   the rules in §4.
4. **Explain and rank.** `gaps.explain_misses` gives each missed ripple a reason; `gaps.veto_curve` reads
   what a veto on an existing column would remove; `gaps.rank` re-simulates one change at a time and ranks
   them. Each change is a `parameter` (the plugin has it: tune it), a `feature` (a Python prototype in
   `replay.prototypes` the plugin does not have: build it) or `system` (block size, i.e. the GUI's buffer).
4b. **Design space** (added 2026-12-15, within the "other algorithms enter as prototypes" decision, not a
   change of it). `replay.designs` scores causal detectors the plugin does not have: IIR vs FIR (linear or
   minimum phase) filters, RMS / envelope / TKEO / FIR-Hilbert / causal Morlet wavelet / band-ratio features,
   and the decision hop (1 sample = sliding window, as an FPGA would run it; a GUI block = the PC). Each gets
   a cost model (MACs per sample, latency parts) and a platform: `pc`, `fpga` or `offline`, from budgets set
   in the config. Real time stays the priority: a design is only interesting offline if it says what an
   FPGA would buy. Scored exactly like the plugin, on the same span.
5. **Review.** Triggers that fall on no reviewed candidate are *unreviewed*; `queue.csv` lists them across a
   sweep, most-disputed first, for an ephys-core review page. The exported labels join the label set.
6. **Rerun.** `replay-export` writes the session as one stream the File Reader can play (the plugin's channels
   and the accelerometer held at the detection rate, with the original clock in a manifest). `openephys.rerun` loads a saved chain (File Reader → Ripple Detector → Record Node), sets the
   parameters over the GUI's HTTP API, records, stops. `replay-compare` checks the plugin's decision log
   against the simulation on the rerun's own samples. With a stimulus looped back to an acquisition board's
   digital input, the recording also holds measured trigger latency.
7. **Build.** A prototype that wins in step 4 is ported to `Source/DetectionMethods`, and the parity test
   (`tests/test_plugin_parity.py`) extends to it. The new plugin build goes back to step 1.

## 3. Locked decisions

| Decision | Choice |
|---|---|
| What is backtested | The ripple-detector plugin as built, not a family of textbook detectors. Other algorithms enter as prototypes the plugin could adopt. |
| Fidelity contract | The simulation must give the plugin's onsets on the same samples. Enforced by compiling the plugin's C++ detection code (`tools/plugin_harness.cpp`) against a ripple-detector checkout and comparing (`tests/test_plugin_parity.py`). Any plugin change to `Source/DetectionMethods` or `processRipples` needs a matching change here, and the parity test re-run. |
| Ground truth | Hand-verified labels from ephys-core review pages, read straight from their CSV export. Several raters combine by majority (configurable). |
| Headline objective | F1 on reviewed decisions, reported with recall, both precisions, FP/min and latency; `gaps.rank` takes any objective function. |
| Scoring span | After calibration only, and the *same* span for every configuration compared (the latest calibration end), because block size and Calibrate On change how long calibration takes. |
| Latency | Per onset, against the labelled start, peak, and the candidate detector's time; decomposed into filter group delay, Hilbert delay, smoothing, time threshold, RMS window and block wait; real latency from reruns. |
| Prototypes | Python, causal, impulse-tested; scored exactly like a parameter change. |
| Data | Through ephys-core: recordings named relative to the data root, never absolute paths. `data/` and `results/` are never committed; hand labels (`labels/`) are. |
| Language | Python ≥ 3.11 (numpy, scipy, ephys-core). C++ only in the parity harness. |

## 4. Metrics and scoring rules

**Matching.** A decision belongs to a labelled event when it falls in `[start − pre_ms, end + post_ms]`
(defaults 20 and 0 ms: the labelled start is itself a detector's estimate, and a trigger after the ripple
has ended is useless). An event is claimed by its first fired decision; later ones are `duplicate` (extra
stimuli, reported apart). Vetoed decisions are matched but claim nothing; that is the veto attribution
(what each veto removed: real ripples, false events, unreviewed).

**Two precisions.** The labels are a *candidate review*: a detector proposed candidates and a person said
yes or no. Ripples that detector never proposed are absent, so

- `precision_reviewed` = TP / (TP + confirmed FP), decisions on reviewed candidates only;
- `precision_lower` = TP / (TP + confirmed FP + unreviewed), every unreviewed decision counted wrong;
- recall is recall *of the reviewed ripples*.

With exhaustive labels (`exhaustive = true`, e.g. cnn-ripple's expert labels) the two precisions agree.

**Latency** = trigger − labelled start (also − peak, − candidate time). **Fraction of ripple remaining at
trigger** = (end − trigger) / (end − start), and `useful_recall` = share of labelled ripples caught with
more than half remaining. FP per minute is reported beside precision, because precision depends on the
base rate.

## 5. Methodological hazards

1. **Candidate-review bias.** The 1210 candidates came from `causal_swr`, a causal Hilbert detector.
   Configurations close to it will look better on recall than ones that fire on different events, simply
   because their events were reviewed. Watch `fp_unreviewed`: a configuration with many is not wrong, it is
   unmeasured. The review queue is the fix, and the reason it exists.
2. **Normalization leakage.** Baselines come only from the calibration blocks; the warm-up is never scored.
   `tests/test_causality.py` enforces both, and that no decision changes when later samples change.
3. **`filtfilt` is disqualifying.** Every filter in the streaming path and in prototypes is single-pass
   causal, checked with an impulse.
4. **Calibration contamination.** The plugin's baseline is whatever the first 20 s held, ripples and movement
   included. A configuration whose calibration happens to end after a burst of ripples gets a higher
   threshold (seen in synthetic tests: a 4096-sample block let calibration include a ripple and cut false
   positives by three quarters). This is real plugin behaviour, not a simulation artefact, and it is a
   candidate feature (robust or immobility-only calibration), but it makes single-session rankings fragile:
   confirm a winner on more than one session or start time.
5. **Block size is part of the algorithm.** RMS windows restart at every block, calibration ends on a block
   boundary, movement is applied per block, and Stim. Lockout runs on block arrival. Simulate with the GUI's
   real buffer size (`/api/audio/device` reports it).
6. **Accelerometer timing is approximate.** The simulation applies the accelerometer samples whose time is
   before a block's end; the GUI applies those that arrived with the block. Expect movement vetoes to differ
   by up to one IMU buffer near movement onsets.
7. **Anchor bias.** The labelled start comes from a detector's threshold crossing, not the physiology; report
   latency against start, peak and candidate time.
8. **Matching tolerance.** Report results across `pre_ms`, never one value, before quoting a precision.
9. **n is small.** One labelled session so far. Any parameter chosen on it is fitted to it.

## 6. What is not simulated (yet)

- Movement modes `ACC` and `EMG` (the SD-based ones) and Pulse (test).
- Detection on another stream's channel: give the simulator the LFP stream's samples directly; the
  plugin's rate conversion of `rms_samples` and TTL placement are not reproduced.
- The laser and Stim. Output paths beyond Stim. Lockout; their latency comes from reruns.
- The movement veto is parity-tested only at the `AccelerometerVeto` level (score per IMU sample); the block
  application lives in JUCE code the harness cannot compile.

## 7. Stages

1. **Now:** the loop on the 1210 session — simulator, parity test, scoring, gaps ranking, sweeps, review queue.
2. **Reruns:** fidelity rerun on 1210 through the GUI (set-up A in `replay/openephys.py`), then a looped-back
   stimulus (set-up B) for real latency. Needs the local machine.
3. **More labelled sessions**, so rankings stop being single-session.
4. **Generalisation** (the 2026-07-31 scope, kept): the public datasets with exhaustive expert labels —
   cnn-ripple (mouse, 8 ch @ 30 kHz, 1064 labels) and CRCNS hc-11 (rat, 134 ch, spike-derived population
   bursts as ground truth) — through the same simulator, to see whether the plugin's best configuration on
   our recordings holds elsewhere, and to answer the channel-count question hc-11 can answer.

## 8. Open questions

- (Answered 2026-12-15) 1210 is `U1/20261210RecordWVideo/2026-12-10_17-27-41`, Record Node 121, BroadbandStream-B,
  input A_CH6; labels in `labels/20261210_swr_v1_labels.csv`, extents in `labels/20261210_swr_v1_extents.csv`.
- What block size the GUI really delivered on 1210: the audio buffer (64 at 96 kHz) gives 20 samples, but a
  GLANCE packet may be larger. With 20, 904 of 1 502 plugin TTLs fall within 2 ms of a simulated onset; the
  rerun through the File Reader (`replay-export`) is the way to settle it.
- Can the File Reader start mid-file, and does its playback keep the export's sample numbers or count from 0?
  `replay-versus --rerun-offset auto` handles both, but check on the first rerun.
- Does the plugin's ACC m/s2 veto take movement channels from its own (30 kHz) stream? `replay-export` puts the
  held accelerometer there because the File Reader plays one stream.
- Whether the GUI build in use has Calibrate On (ripple-detector PR 2 is still open); `rerun` reports
  parameters the plugin refuses.
- The objective for ranking: F1 on reviewed events, or precision at a recall floor with a latency ceiling?
- Should the parity test run in CI? It needs read access to ripple-detector from replay's workflow.

## References

- Open Ephys remote control API — https://open-ephys.github.io/gui-docs/User-Manual/Remote-control.html
- Analysis of an open-source closed-loop realtime SWR disruption system — https://www.biorxiv.org/content/10.1101/298661v1.full
- rippl-AI toolbox — https://github.com/PridaLab/rippl-AI
- cnn-ripple data (Figshare, CC BY 4.0) — https://figshare.com/projects/cnn-ripple-data/117897
