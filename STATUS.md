# STATUS — replay

Updated: 2026-12-30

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
threshold, so the grid should extend below 3 SD.

`replay-filters` quantifies each filter parameter one at a time from the filter the plugin sat behind
(2nd-order Butterworth 150-250 Hz, with the plugin's 64-sample RMS), each across 1.5-8 SD, read at the
plugin's own false-or-unreviewed trigger rate (51.8 / min) with block-bootstrap 95 % intervals. On 1210
nothing beats that reference: recall 0.35 there; the best changes (low edge 140 Hz +0.012, high edge
225 Hz -0.009) are inside their intervals; higher IIR orders cost recall and 2-11 ms (order 4: -0.07, +5 ms;
order 6: -0.17, +11 ms); FIR filters of 51-301 taps lose 0.10-0.27 of recall, because at 30 kHz a 100-tap FIR
cannot make a 150-250 Hz band (a usable one needs ~1 000+ taps, ~17 ms of delay, or decimation first).
Also, F1 on reviewed events alone is not a usable objective with candidate-review labels: unreviewed
triggers cost it nothing, so it always prefers the lowest threshold.

RMS vs Hilbert and a CIC front end (`configs/u1_20261210_envelopes.toml`, same rate and intervals): at 30 kHz
the envelope barely matters (RMS 4 ms +0.5, plugin all-pass Hilbert -0.1 / +0.6 with / without 4 ms
smoothing, rectified +1.1 points of recall, all inside their intervals, latency within 1 ms). A 4-stage CIC
decimating to 2.5 kHz before the same Butterworth and RMS gains +3.7 points [+2.3, +5.4] for +0.4 ms at a
twelfth of the multiplies, but only near this trigger rate (the curves cross above ~70 / min). A FIR
band-pass after the CIC (61-101 taps at 2.5 kHz) loses 15-24 points: its 12-20 ms of delay puts triggers
after the ripple.

Movement gates from the IMU (`configs/u1_20261210_movement.toml`, `movement.py`; same rate and intervals;
a trigger is vetoed by the last IMU sample that had arrived, so no look-ahead): at the plugin's rate
(52 / min) gates lift precision from 0.10 to 0.21-0.34 (significant) and recall by 4-8 points, but only a
gyro gate at 200 deg/s is established (+6.6 [+4.2, +9.0]). The plugin's own 1.2 m/s2 accelerometer veto
cannot reach that rate (the rat moved ~85% of the session). At stricter budgets the gates multiply recall:
at 10 false-or-unreviewed / min recall goes 0.04 -> 0.24 with the plugin's veto, 0.255 with a 300 ms
accelerometer-SD gate. Gates add no latency and under 25 operations per IMU sample. One session only.

`replay-tune` (2026-12-16) searches every detection-relevant parameter the plugin registers (`replay.space`; a
test parses ripple-detector's registerParameters and fails when one is missing), at a fixed trigger rate, from
the 1210 as-run settings on the raw channel with the band-pass moved into the plugin. At 52 / min the as-run
settings are already near the best: the optimum (Envelope, no smoothing, Offset 1.5 SD, Refractory 300 ms,
Adapt Tau 15 s) gains +3.4 points of recall [-5.7, +14], not established; no movement veto helps at that rate.
At 10 / min the plugin's own accelerometer veto retuned (ACC m/s2, 2.4 m/s2 over 100 ms, Adapt Tau 5 s, RMS as
run, Onset 4.1 SD) lifts recall from 0.10 to 0.38 [+16, +39 points] and precision from 0.10 to 0.35, latency
14.7 ms; the veto at its defaults (1.2 m/s2, 500 ms) gives 0.28. IMU gyro / acceleration-SD gates add nothing on
top. The plugin's own defaults fire nothing on this recording with 20-sample blocks (Time Thresh. 10 ms). Settings
ready to paste: `best.toml` / `best_plugin_values.json` per rate. The optimum is chosen on the data it is scored on:
optimistic until checked on another session. 186 tests pass (synthetic, plus parity against ripple-detector 2fce0d5).

`replay-sessions U1` (2026-12-16) serves a local page listing every recording session with its pipeline stage read
from the drive (recorded, video, decision log, analyzed, review page, labeled, backtested) and an editable
behavioural context (sleep box, linear track, open field) kept in `metadata/sessions.toml`. On U1 today: 12
sessions; 6 analyzed, 1210 and the three 1215 sessions fully hand-labeled, 1216 labeling under way (72 of 289). Each session also shows the plugin as it ran against the other detectors
on the hand labels (offline swr_laminar, NSS, EKL, causal variants, replay simulations and sweeps, proxy-scored
runs flagged) with a link to view the individual ripples.
Snapshot 2026-12-30 (`project-files replay/u1_sessions_2026-12-30.html`): 19 sessions; 12 analyzed with review pages,
hand labels complete on 1210 and the three 1215 sessions, 1216 10:08 288 of 289, 1202 started (2 of 80); 1216 11:51 /
12:10, 1218, 1221 and 1223 recorded only. A day folder `_analysis/YYYYMMDD` now stays with the recording it was made
for when more recordings follow that day (1216 had lost its analyses and labels on the page).

## Blockers

None.

## Next

- Check the 1210 optimums on the 1215 / 1216 hand labels (`replay-tune` with `[tune] params = []` scores a fixed configuration) before changing the plugin's settings — due 2026-12-29
- Confirm or correct the behavioural context of each U1 session in `replay-sessions` (three are inferred from notes, sixteen are blank) — due 2027-01-08
- Score movement gates on the 2026-12-15 sessions (IMU recorded) before choosing one to build into the plugin — due 2027-01-08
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
