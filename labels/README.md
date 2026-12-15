# labels

Hand-verified events, exported from ephys-core review pages (`ephys_core.review.write_review`, *Export CSV*):
one row per candidate with its fields (`t`, `start`, `end`, `peak_t` ...), `rater` and `label`
(`yes` / `no` / `unsure`). One file per rater; `LabelSet.from_review_csv` combines them.

These are small and they are the ground truth every backtest is scored against, so they are committed
(unlike `data/` and `results/`). Name them `<YYYYMMDD>_<what>_labels[_<rater>].csv`, and when a review
round labels the triggers from a sweep's `queue.csv`, add that export beside the first one.
