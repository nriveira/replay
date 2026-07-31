# STATUS — replay

Updated: 2026-07-31

## State

Scoping is complete and recorded in `MANIFEST.md`: goal, three-stage study
design, decomposed-latency metrics, sweep axes, and a v1 set of four online
detectors across LFP, MUA and hybrid families. Both datasets are downloaded and
extracted (~58 GB, gitignored); no analysis code has been written yet.

## Blockers

None.

## Next

- Identify hc-11 CA1 pyramidal-layer channels from `.xml` and `sessInfo.mat` — due 2026-08-07
- Implement dataset loaders and the stage-1 offline detector comparison on cnn-ripple — due 2026-08-14
- Recreate data fetch scripts for both sources to close the reproducibility gap — due 2026-08-14

## References

People: Nick (sole developer); data from the de la Prida lab and the Buzsáki lab
Tools: Python (NumPy, SciPy, pandas, Matplotlib); git
Datasets: cnn-ripple `Thy7_2020-11-11_16-05-00` (mouse, 8 ch @ 30 kHz, 12.4 min, 1064 expert-labelled ripples); CRCNS hc-11 `Achilles_10252013` (rat, 134 ch, 1250 Hz LFP, 9.7 h, spike times, no labels)
Goal: Determine empirically what real-time SWR detection requires — algorithm, channel count, channel selection, latency — to make closed-loop ripple disruption implementable.
