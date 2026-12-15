"""replay: offline backtesting of the Ripple Detector plugin's online detection.

The loop this package closes:

    ripple-detector (Open Ephys plugin)  --parameters-->  replay.plugin_sim  (the same online path, in Python)
    ephys-core (hand-verified labels)    --ground truth->  replay.scoring     (precision / recall / latency / vetoes)
    replay.gaps                          --what to build-> ripple-detector    (which missing feature costs the most)
    replay.openephys                     --rerun-------->  Open Ephys + plugin on the same recording (real decisions, real latency)

Nothing here imports the Open Ephys GUI; ``ephys_core`` is only imported by the loaders in ``replay.data``.
"""
from .params import PluginParams
from .plugin_sim import SimResult, simulate

__all__ = ["PluginParams", "SimResult", "simulate"]
