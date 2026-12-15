# replay

Offline backtesting of the [Ripple Detector](https://github.com/nriveira/ripple-detector) Open Ephys plugin
against sharp-wave ripples verified by hand in [ephys-core](https://github.com/nriveira/ephys-core).

- **Simulate** the plugin's online detection in Python with the plugin's own parameters
  (`replay.plugin_sim`; matches the plugin's C++ onset for onset, `tests/test_plugin_parity.py`).
- **Score** it against hand labels: recall, precision (on reviewed events, and a lower bound), FP/min,
  latency to ripple start and peak, fraction of the ripple left at the trigger, what each veto removed.
- **Rank** what to change or build next in the plugin (`replay-gaps`): parameters it has, prototype
  features it does not (sharp-wave conjunction, multichannel coincidence), and the GUI's block size.
- **Queue** the triggers no one has reviewed yet for the next ephys-core review page.
- **Rerun** a recording through Open Ephys with the same parameters over the GUI's HTTP API and check the
  plugin's decision log against the simulation; with the stimulus looped back, measure real latency.

See [MANIFEST.md](MANIFEST.md) for the design and the scoring rules.

```bash
uv sync
uv run pytest
uv run replay-backtest configs/example_1210.toml
uv run replay-sweep configs/example_1210.toml
uv run replay-gaps configs/example_1210.toml --radiatum A_CH12
```

```python
from replay import PluginParams
from replay.backtest import run
from replay.data import Inputs
from replay.groundtruth import LabelSet

p = PluginParams(detect_method="Hilbert", ripple_std=4.5, smooth_ms=4, filter="Band+Notch",
                 ripple_input="A_CH8", noise_channel="A_CH28", block_size=1024)
inputs = Inputs.from_recording("U1/<session>/Record Node 110", p, stream="BroadbandStream-A")
labels = LabelSet.from_review_csv("labels/20261210_swr_labels.csv")
sim, score = run(inputs, p, labels)
print(score.metrics["recall"], score.metrics["precision_reviewed"], score.metrics["latency_start_ms_median"])
```
