# STATUS — replay

Updated: 2026-12-15

## State

The backtesting loop for the Ripple Detector plugin (MANIFEST.md) now reads its set-up from the recordings
themselves and has run once on hand labels. `replay-init` reads a session folder (settings.xml, structure.oebin,
decision logs, TTL) and writes the sweep file for the loop as it ran: Record Node 121 / BroadbandStream-B / A_CH6
on 2026-12-10, an older plugin build (RMS, 4 SD, Adaptive, no decision log) behind an Open Ephys Bandpass Filter.
`replay-export` turns a session into one stream the File Reader can play through the real plugin, and
`replay-versus` scores the plugin as it ran, a rerun, and the simulation side by side.

First result on the 2026-12-10 hand labels (73 yes / 447 no / 36 unsure; candidate review, so recall is of
reviewed ripples): the plugin as it ran (its TTLs) recall 0.67, precision on reviewed 0.14, latency from
labelled start median 10.5 ms; the simulation of it recall 0.48, precision 0.13, 12.9 ms. The simulation is not
yet faithful to that old build: 904 of 1 502 plugin TTLs fall within 2 ms of a simulated onset. On the
2026-12-15 sessions (current build, decision log) it matches onset for onset once the plugin's pre-recording
baseline is forced.

`replay-designs` scores detectors the plugin does not have, with a cost model that tags each `pc`, `fpga` or
`offline`. On raw 1210 A_CH6 (324 designs: IIR Butterworth/elliptic vs FIR linear/minimum phase; RMS,
envelope, TKEO, FIR-Hilbert, Morlet wavelet, band ratio; decision hop 1 / 20 / 1024 samples; 3-5 SD), the
best F1 is 0.19 (IIR Butterworth order 2 + envelope or Hilbert; recall 0.40-0.43): none beats the plugin
as it ran (F1 0.23), which the candidate review favours because its own triggers were the candidates. Hop 1
(FPGA) and hop 20 (the GUI's block) score alike; hop 1024 costs 15 ms and most of the useful recall; the
5-cycle wavelet arrives too late (16 ms kernel delay). Every best design sits at the grid's lowest
threshold, so the grid should extend below 3 SD. 84 tests pass on synthetic data.

## Blockers

None.

## Next

- First rerun through Open Ephys: `replay-export` the 2026-12-10 session, play it with File Reader -> Ripple Detector -> Record Node, then `replay-versus` plugin vs rerun vs simulation — due 2026-12-22
- Extend the design grid below 3 SD and add shorter wavelets (2-3 cycles) and adaptive baselines; rank on precision at a recall floor with a latency ceiling — due 2026-12-29
- Label the 2026-12-15 review pages so the current plugin build is scored on hand labels, not offline proxies — due 2027-01-08
- Looped-back stimulus rerun for measured trigger latency beside the simulated one — due 2027-01-15

## References

People: Nick (sole developer)
Repos: nriveira/ripple-detector (the plugin being backtested), nriveira/ephys-core (loaders, causal_swr, review pages for hand labels)
Tools: Python (NumPy, SciPy, ephys-core), uv; g++ for the parity test; Open Ephys GUI (File Reader, HTTP API) for reruns
Data: U1 2026-12-10 session with hand-verified SWR labels (labels/ in this repo; recording via ephys-core's data root); U1 2026-12-15 (three sessions, decision logs, unlabelled); later cnn-ripple and CRCNS hc-11
Goal: Decide every Ripple Detector change by measured precision, recall and latency on hand-verified ripples, and let the backtest rank which plugin feature to build next.
