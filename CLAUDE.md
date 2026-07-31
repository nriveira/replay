# replay

Benchmark of real-time sharp-wave ripple (SWR) detection, aimed at specifying
what closed-loop ripple disruption actually requires: which algorithm, how many
channels, chosen how, and at what latency.

**Read `MANIFEST.md` first.** It holds the settled scope decisions, the study
design, the metric definitions, and the methodological hazards. Do not
re-litigate decisions recorded there without saying so explicitly.

## What done looks like

A decision table: for a target precision / recall / latency budget, the
algorithm to use, the number of channels it needs, and the method for choosing
them — with latency decomposed into filter, threshold-accumulation, buffering
and decimation components.

## Structure

No analysis code exists yet. As of the last update the repository contains only
`MANIFEST.md`, `STATUS.md`, this file, and `.gitignore`.

Intended layout, to be built:

```
data/            # gitignored — ~58 GB, never committed
scripts/         # entry points for stage 1/2/3 runs
notebooks/       # figures and exploration
results/         # gitignored — sweep outputs
```

## Data

Two datasets, both under `data/` and both gitignored.

| Path | What |
|---|---|
| `data/cnn-ripple/Thy7_2020-11-11_16-05-00/` | mouse, 8 ch, **fs = 30 kHz**, 12.4 min, `ripples.csv` holds 1064 expert labels as 30 kHz sample indices |
| `data/crcns-hc11/Achilles_10252013/` | rat, `.eeg` = 134 ch @ 1250 Hz, 11.7 GB, 9.7 h; `.res`/`.clu` ×14 spike times; `.xml` + `sessInfo.mat` metadata |

Gotchas that have already cost time:

- cnn-ripple's `.dat` is **30 kHz, not 1250 Hz**. Assuming the LFP rate gives a
  297-minute recording instead of 12.4 and silently wrong ripple durations.
  Sanity check: mean labelled ripple duration must come out near 50 ms.
- `ripples.csv` contains at least one pair of events sharing an onset — minimum
  inter-event interval is exactly 0.000 s. Loaders must not assume disjoint intervals.
- `.spk` and `.fet` files are extracted but never read. Spike *times* (`.res`) are
  what PBE detection consumes.

## Running and testing

**Run locally, not in a cloud session.** The hc-11 LFP is 11.7 GB — far beyond
what a remote session can stage — and extracting or sweeping it exceeds remote
command timeouts. Cloud sessions can edit code and work with cnn-ripple; hc-11
analysis requires local execution.

Two tests are mandatory for anything in the streaming path:

1. **Causality test.** Feed an impulse; assert the output is identically zero
   before t=0. `filtfilt` and any whole-recording statistic are disqualifying in
   an online detector.
2. **Baseline-leakage test.** Assert that running statistics are computed from
   trailing samples only, and that the warm-up window is excluded from scoring.

These exist because the easiest way for this project to produce a confident wrong
answer is an online detector that quietly sees the future.

## Conventions

- All dates YYYY-MM-DD.
- Never commit anything under `data/` or `results/`.
- CRCNS credentials come from environment variables, never from a file in the repo.
- Results are written as tidy long-format tables; the sweep is a declared
  configuration object, not logic accumulated across scripts.
- Headline metrics for a detector are scored against ground truth derived from
  the *other* modality — see the scoring rule in `MANIFEST.md`. Same-modality
  comparisons are causality-cost diagnostics and must be labelled as such.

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
