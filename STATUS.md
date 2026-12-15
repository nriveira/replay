# STATUS — replay

Updated: 2026-12-15

## State

Re-scoped on 2026-12-15 from a benchmark of textbook detectors on public datasets to the backtesting
loop for the Ripple Detector plugin (MANIFEST.md, which keeps the public-dataset benchmark as a later
stage). The first version of the package is built: a Python simulation of the plugin's online path that
matches the plugin's own C++ detection code onset for onset in 41 synthetic cases (all four methods,
filters, noise veto modes, adaptive baseline), scoring against ephys-core hand labels, miss reasons, a
ranking of parameter and prototype-feature changes, declared TOML sweeps, a review queue, and Open Ephys
rerun and comparison over the GUI's HTTP API. 65 tests pass on synthetic data. Nothing has been run on a
real recording yet.

## Blockers

None.

## Next

- Copy the 2026-12-10 label exports into `labels/`, fill the session and channel names in `configs/example_1210.toml`, and run the first real backtest and gaps ranking — due 2026-12-22
- Fidelity rerun of the 1210 session through the GUI (File Reader → Ripple Detector → Record Node) and `replay-compare` against the simulation — due 2027-01-08
- Looped-back stimulus rerun for measured trigger latency beside the simulated one — due 2027-01-15

## References

People: Nick (sole developer)
Repos: nriveira/ripple-detector (the plugin being backtested), nriveira/ephys-core (loaders, causal_swr, review pages for hand labels)
Tools: Python (NumPy, SciPy, ephys-core), uv; g++ for the parity test; Open Ephys GUI HTTP API for reruns
Data: U1 2026-12-10 session with hand-verified SWR labels (via ephys-core's data root); later cnn-ripple and CRCNS hc-11
Goal: Decide every Ripple Detector change by measured precision, recall and latency on hand-verified ripples, and let the backtest rank which plugin feature to build next.
