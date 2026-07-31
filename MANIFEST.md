# replay — project manifest

Draft for review · 2026-07-31

## 1. Goal

Determine empirically what it takes to detect hippocampal sharp-wave ripples
(SWRs) in real time well enough to drive closed-loop disruption — and deliver
that as measured evidence rather than assertion.

The end product is a **decision table**: for a target precision / recall /
latency budget, here is the algorithm, here is how many channels it needs, and
here is how to choose them. Enough for someone to build the rig from.

## 2. Why this is not already done

| Prior work | Has | Missing |
|---|---|---|
| **rippl-AI** (PridaLab) — 5 ML detectors, human-annotated mouse + macaque data | precision / recall / F1, expert labels | no latency, no causal evaluation |
| **Hu, Kemere et al.** — analysis of an open-source closed-loop system | real latency decomposition (~20–66 ms detection, ~10.2 ms algorithmic, 1.4–13.8 ms hardware) | one algorithm, one system, no comparison |
| **Campbell & Murphy 2025** — 967k events, 210 mice, Neuropixels | scale, probe diversity, a channel-selection method | auto-labeled only, offline, no timing |

**The gap:** nobody has run a *cross-algorithm* causal backtest with decomposed
latency. The ML side has labels and detectors but no clock; the closed-loop side
has a clock but only one pipeline. This project is the join.

## 3. Locked scope decisions

| Decision | Choice |
|---|---|
| Ground truth | **Consensus of offline definitions is the headline**; full per-definition matrix reported behind it as sensitivity analysis |
| Expert labels | One column in the matrix, alongside algorithmic definitions |
| ML detectors (CNN/LSTM/SVM/XGBoost) | **Offline only** — they contribute to consensus ground truth, they are not backtested for real-time |
| Latency | **Decomposed** into filter, threshold-accumulation, buffering, decimation — plus total onset→trigger |
| Streaming simulation | **Both** — per-sample as the latency floor, chunked as the deployable case, block size swept |
| Channel count & selection | **Swept axes of the main matrix** |
| Deliverable | Analysis repo — scripts + notebooks, not a packaged library |
| Language | Python |
| Hardware target | Agnostic; results in ms and samples, calibrated against published Open Ephys / SpikeGadgets figures |
| Datasets in v1 | **Two** — cnn-ripple (mouse, labeled) and crcns hc-11 (rat, unlabeled) |
| Online detector families | **Three** — LFP-based, MUA-based, and LFP×MUA hybrid |
| v1 detectors | causal bandpass + envelope · dual-threshold + coincidence · sharp-wave conjunction · MUA threshold |
| Consensus rule | **deferred** — chosen after stage 1 reveals the disagreement structure |
| Starting point | Clean. No prior code is carried in. |

### Consequence of two datasets: the matrix is not uniform

cnn-ripple ships expert labels; hc-11 does not. So the ground-truth columns
differ by dataset, and a consensus that includes expert labels on one dataset
but not the other is not comparable across them.

**Resolution:** define consensus as **algorithmic-only**, identically on both
datasets, so cross-dataset comparison is apples-to-apples. Expert labels then
serve as a *separate validation column* available only on cnn-ripple — used to
answer "does the algorithmic consensus track human judgement?" once, and that
answer is then carried as a caveat onto hc-11 rather than re-derived there.

## 4. Study design

### Stage 1 — Characterize

Show what raw LFP looks like, then establish that offline detectors disagree
about what a ripple is.

- Load and visualize raw traces, ripple-band, spectrograms, per-channel profile.
- Run offline detectors over the same data:
  - classic bandpass (150–250 Hz) + envelope + z-threshold + duration constraint
  - RMS/Hilbert envelope with sharp-wave conjunction
  - Karlsson/Kay-style
  - rippl-AI ML detectors
  - expert labels (`ripples.csv`)
- Quantify pairwise disagreement: event-level matching, Jaccard/IoU, onset and
  offset shifts, count differences, and where in the amplitude distribution the
  methods diverge.

**Stage 1 succeeds when** the disagreement is measured and displayed, not
asserted. That figure is the justification for everything downstream.

### Stage 2 — Reference definitions

- Define the event-matching rule (tolerance-parameterized) and the consensus
  rule (k-of-N over offline definitions, expert labels included).
- Emit a canonical event table per session, per definition, plus consensus.
- Report how much the consensus shifts as k and tolerance vary — the consensus
  rule must not silently drive the results.

### Stage 2b — Population burst events as independent ground truth (hc-11)

Every LFP-derived definition is a bandpass-envelope-threshold variant, so they
share failure modes and their consensus cannot validate itself. Spiking is a
*physiologically independent* measurement of the same underlying event.

Detect population burst events (PBEs) from CA1 multiunit activity — binned spike
counts, Gaussian-smoothed, z-scored, peak threshold with boundary extension,
minimum duration and minimum participating-unit constraints — and co-align them
with the LFP-derived ripple definitions.

This gives the two datasets **complementary, non-overlapping external checks**:

| Dataset | External check on the algorithmic consensus |
|---|---|
| cnn-ripple | human expert judgement |
| hc-11 | population spiking |

Neither has both. Together they triangulate the consensus from two directions,
which is stronger than either alone and much stronger than the algorithmic-only
consensus this section replaces.

**Consequences that must be handled deliberately, not absorbed silently:**

1. **PBE ≠ SWR.** They overlap heavily but not perfectly — bursts occur without
   ripples, and vice versa. Adopting PBE as reference subtly redefines the target
   from "LFP oscillation" to "synchronous population discharge." For closed-loop
   disruption that is arguably the *correct* target — the burst carries the
   information you want to interrupt — but it is a reframing and must be stated.
2. **The latency anchor moves, and probably gets worse.** Population activity
   typically rises at or slightly before ripple-band power becomes detectable.
   Anchoring latency to PBE onset will make every online detector look slower
   than anchoring to an LFP-derived onset. That is the more honest number for
   disruption. Feeds directly into "fraction of ripple remaining."
3. **Use MUA, not sorted units, as primary.** Sorted-unit PBEs inherit
   spike-sorting bias; multiunit threshold crossings are more robust and closer
   to what a real rig can actually compute. Report sorted-unit PBEs as a
   comparison, not the reference.
4. **Restrict or stratify by behavioural state.** hc-11 is a maze task; PBEs
   during running are a different phenomenon from PBEs during immobility. Use
   speed from `sessInfo.mat` to gate.
5. **This needs `.res`, not `.spk`.** Spike *times* and cluster IDs are what PBE
   detection consumes — small files. The 12 GB `_spk.tar.gz` holds waveforms and
   remains unnecessary.

### Stage 3 — Real-time backtest

A streaming engine replays the recording sample-by-sample or in blocks. Strict
causality is enforced in code and tested, not assumed.

- **Online detectors:** causal IIR/FIR bandpass + envelope + running threshold;
  dual-threshold; multichannel coincidence within a time window; sharp-wave
  conjunction; adaptive/running-baseline variants.
**v1 detector set** — four algorithms across the three families:

| Detector | Family | Why it's in |
|---|---|---|
| Causal bandpass + envelope | LFP | the baseline every other method is measured against |
| Dual-threshold + coincidence | LFP | **the incumbent** — what deployed closed-loop rigs actually run, so it is the bar to clear, not just another entry |
| Sharp-wave conjunction | LFP | specificity against high-frequency artifact; costs a second channel at a specific depth |
| MUA threshold | MUA | the latency bet; hc-11 only |

Hybrid (LFP × MUA) follows once the singles are characterized.

Three detector families, all backtested through the same streaming engine:

| Family | Signal | Runs on | Notes |
|---|---|---|---|
| **LFP** | ripple band 150–250 Hz | decimated LFP (1250 Hz) is sufficient | the conventional approach; cheapest acquisition |
| **MUA** | spike band ~300 Hz–6 kHz, threshold crossings | **cannot decimate** — needs ≥20 kHz | computable in real time without sorting; may lead LFP in time |
| **Hybrid** | both, by coincidence or weighting | ≥20 kHz | trades latency against false positives |

**The MUA bet:** if population activity rises before ripple-band power becomes
detectable, an MUA detector beats every LFP detector on latency. That would be
the headline result — and it is only testable because hc-11 ships spikes.

**The MUA cost, which the decision table must state alongside the latency win:**
MUA requires full-rate spike-band acquisition on the detection channel, which
many closed-loop rigs do not have. It cannot run on decimated data. So "MUA is
faster" is only actionable paired with "and here is the acquisition hardware it
obliges you to buy." Bandwidth and compute per channel go up by roughly the
decimation factor.

**MUA claims rest on one session.** cnn-ripple ships no spikes, so the entire
MUA arm — ground truth and detector alike — is evaluated on hc-11 alone. Any
MUA finding is n = 1 and must say so.
- Every detector emits a **trigger time**, not an interval — that is what a
  closed-loop rig actually produces.

## 5. Metrics

**Detection quality**

- Precision, recall, F1
- **False positives per minute** — reported alongside precision, because with
  ripples occupying ~7% of this recording, precision is base-rate sensitive and
  FP/min is what an experimenter actually feels
- Sensitivity of all of the above to the matching tolerance

**Latency — decomposed**

| Component | Definition |
|---|---|
| Decimation delay | if detection runs on downsampled data, the anti-alias filter's delay |
| Filter group delay | causal bandpass phase delay at ripple-band centre, measured empirically |
| Envelope/smoothing delay | low-pass on the rectified signal |
| Threshold accumulation | time for the envelope to cross threshold after true onset |
| Buffering | block-size quantization (0 for per-sample, up to `block/fs` for chunked) |
| Compute | wall-clock per block — reported, flagged as hardware-dependent |

**Total detection latency** = trigger − ground-truth onset.

**Fraction of ripple remaining at trigger** = `(t_end − t_trigger) / (t_end − t_onset)`.
This is the metric that decides whether disruption is even possible; a detector
that fires reliably but after the ripple is over is worthless for closed loop.
The Kemere-lineage work flagged this uncertainty explicitly and did not resolve it.

**Cost**

- Number of channels used
- Channel selection method

### Scoring rule: never grade a detector with its own signal

Adding MUA detectors alongside PBE ground truth creates a circularity that would
otherwise produce a spectacular and meaningless result.

PBE ground truth is smoothed, globally z-scored MUA. An online MUA detector is
smoothed, causally z-scored MUA. They are the same computation differing only in
causality — so an MUA detector scored against PBE ground truth will post
near-perfect precision and recall. That number measures nothing about detection
validity; it measures only what causality costs.

Both comparisons are legitimate. Confusing them is not:

| Comparison | Measures | Status |
|---|---|---|
| MUA detector vs **PBE** | the cost of causality alone | diagnostic — never a headline |
| MUA detector vs **LFP consensus / expert labels** | genuine cross-modal validity | **the headline claim** |
| LFP detector vs **PBE** | genuine cross-modal validity | **the headline claim** |
| LFP detector vs LFP consensus | the cost of causality alone | diagnostic — never a headline |

**Rule: each online detector's headline metrics are scored against ground truth
derived from the _other_ modality.** Same-modality comparisons are reported, but
labelled as causality-cost diagnostics. This is enforced in the results schema,
not left to whoever writes the figure captions.

## 6. Sweep axes

- session / dataset
- detector family ∈ {LFP, MUA, hybrid} × algorithm × hyperparameters
  (threshold z, min duration, band edges, envelope method)
- `n_channels` ∈ {1, 2, 4, 8, …} — hc-11's 134 channels are what make this axis
  meaningful; cnn-ripple's 8 cannot support it
- channel selection ∈ {max ripple power, anatomical pyr-layer, PAC-based, unit
  yield (MUA only), random baseline, oracle best-of}
- streaming mode ∈ {per-sample, chunked} × block size spanning sub-ms to ~10 ms
- **sampling rate** ∈ {1250 Hz decimated, 20 kHz full} — not free: LFP detectors
  may use either, MUA detectors require full rate
- ground-truth definition ∈ {expert (cnn-ripple only), each offline LFP detector,
  LFP consensus, PBE (hc-11 only)}

Because the matrix is multiplicative, **the sweep is a first-class object in the
repo** — a declared configuration producing a tidy long-format results table —
rather than something scripts accumulate ad hoc.

## 7. Data

### Available now

**`data/cnn-ripple/Thy7_2020-11-11_16-05-00`** (de la Prida lab, CC BY 4.0)

| | |
|---|---|
| Signal | 8 ch, int16, **fs = 30 kHz**, 744.2 s (12.4 min) |
| Labels | 1,064 expert ripples — `ripIni` / `ripMiddle` / `ripEnd` as sample indices at 30 kHz |
| Duration | mean 49.4 ms, median 46.6 ms, p5–p95 29.3–79.2 ms |
| Rate | 1.43 Hz (85.8 / min); ripples occupy 7.07% of the recording |
| Geometry | `mapsCh.csv`: 8 ch, 1 shank; `info.mat`: pyr layer flagged at ch 21 on shank 3 |

`download.sh` can also fetch a second session (`Dlx1_2021-02-12_12-46-54`), not
yet downloaded.

**`data/crcns-hc11`** (Buzsáki lab, CRCNS hc-11 — Achilles_10252013)

| | |
|---|---|
| Signal | `.eeg` **11.7 GB** — 134 ch, 1250 Hz, int16 ≈ **9.7 hours** |
| Spikes | `.res` ×14 (times) + `.clu` ×14 (cluster IDs) — feeds PBE detection |
| Unused | `.spk` ×14 (waveforms), `.fet` ×14 (features) — extracted, never read |
| Metadata | `.xml` (channel map, 20 kHz raw / 1250 Hz LFP), `sessInfo.mat` 38 MB (position, epochs) |
| Labels | **none shipped** — every definition must be generated |
| Species | rat, maze task with pre/post sleep |
| Footprint | 36 GB extracted + 23.5 GB archives = **~58 GB** |

**47× longer than cnn-ripple** (9.7 h vs 12.4 min). This is what makes hc-11 the
base-rate corrective — but it also means no analysis pass over it is cheap, and
sampling strategy (which epochs, how much) becomes a design decision rather than
an afterthought.

Once verified, the 23.5 GB of `.tar.gz` archives are reclaimable, as are the
`.spk`/`.fet` files this project never reads.

Folder renamed from `crcns hc-11` to `crcns-hc11` to remove the space from all
downstream paths.

**Why it earns its place:** 134 channels versus cnn-ripple's 8 makes it the
dataset that can actually answer the channel-count and channel-selection
questions. Rat-versus-mouse and a different probe geometry attack the n=1
problem. A maze session with rest periods should carry a far more realistic
ripple base rate than the ripple-rich cnn-ripple block.

### Later

Collaborator data, to arrive.

### Reproducibility gap

`data/cnn-ripple/download.sh` was removed during reorganization. With ~23.5 GB
of archives now in the tree and `data/` necessarily gitignored, **the repo
currently has no reproducible path from a clean clone to the data.** Fetch
scripts for both datasets need recreating; the hc-11 one reads CRCNS credentials
from environment variables, never from a file in the repo.

## 8. Methodological hazards

These are the ways this project could produce a confident wrong answer. Each
needs an explicit guard.

1. **Normalization leakage.** Offline detectors z-score against whole-recording
   statistics. A real-time detector cannot. Baselines must be trailing and
   causal, and the warm-up window excluded from scoring. This is the single
   easiest way to accidentally publish an optimistic latency.
2. **`filtfilt` is disqualifying online.** Enforce causality with a test that
   feeds an impulse and asserts the output is identically zero before t=0.
3. **Anchor bias.** Expert `ripIni` was annotated by eye, likely on filtered
   traces, so onset-referenced latency inherits annotation convention. Report
   latency against multiple anchors (label onset, label midpoint, consensus onset).
4. **Matching-rule sensitivity.** Precision and recall depend on how a trigger is
   matched to a ground-truth event. Report across a tolerance range, never one value.
5. **Base rate.** cnn-ripple is ripple-rich — 1.43 Hz, 7% occupancy — so precision
   measured there will be optimistic relative to a typical recording. hc-11 is the
   intended corrective, but *this must be verified, not assumed*: measure hc-11's
   ripple rate and occupancy early, and if it is also atypical, precision claims
   stay qualified.
6. **n = 2, not n = 1.** Two sessions, two species, two probe geometries — better,
   but still far from population-level. Conclusions remain provisional, and any
   effect that disagrees between the two datasets is a finding, not noise to average over.
9. **Unlabeled ≠ label-free — largely resolved.** hc-11 has no human labels, but
   PBEs from spiking (Stage 2b) supply an independent external check. Residual
   risk: PBE detection has its own free parameters (bin width, smoothing, z
   threshold, minimum units), and tuning them until PBEs agree with the ripple
   consensus would manufacture the agreement it claims to find. **Fix PBE
   parameters from published convention before looking at concordance**, and
   report concordance across a parameter grid rather than at one setting.
7. **Duplicate / adjacent events.** Minimum inter-event interval in `ripples.csv`
   is 0.000 s — at least one pair shares an onset. The loader must handle
   overlapping and duplicate intervals explicitly rather than assuming disjointness.
8. **Decimation is a latency source.** Running detection at 30 kHz versus a
   decimated 1250 Hz changes both filter design and achievable latency, and real
   rigs usually decimate. Treat the rate as a design choice with a measured cost,
   not a preprocessing detail.

## 9. Out of scope

- Actual closed-loop hardware implementation or stimulation delivery
- Behavioural or physiological validation of disruption efficacy
- Training new ML models
- Causal reformulation of the ML detectors (deferred, not rejected)
- Spike **waveform** analysis — `_spk.tar.gz` holds waveforms and is not read.
  Spike *times* (`.res`/`.clu`) are in scope, for PBE detection.

## 10. Open questions

- **Consensus rule** — k-of-N and matching tolerance, decided after stage 1
  exposes the disagreement structure.
- **hc-11 sampling strategy** — 9.7 hours is too much to sweep exhaustively.
  Which epochs, how much, stratified how?
- **hc-11 pyramidal-layer channels** — read from `.xml` + `sessInfo.mat`;
  required before the channel-selection sweep can start.
- **Fetch scripts** for both datasets, to close the reproducibility gap.
- Add the `Dlx1` cnn-ripple session, or stay at one mouse session?
- GitHub repo URL (the name `replay` is valid as-is — no rename needed)

## References

- rippl-AI toolbox — https://github.com/PridaLab/rippl-AI
- Machine learning toolbox for SWR analysis, *Communications Biology* 2024 — https://www.nature.com/articles/s42003-024-05871-w
- Analysis of an open-source closed-loop realtime SWR disruption system — https://www.biorxiv.org/content/10.1101/298661v1.full
- Mouse hippocampal SWR dataset from public Neuropixels — https://www.nature.com/articles/s41597-025-06115-0
- cnn-ripple data (Figshare, CC BY 4.0) — https://figshare.com/projects/cnn-ripple-data/117897
