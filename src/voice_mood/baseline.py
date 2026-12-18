"""Per-feature running mean/std of *this* user's voice.

Absolute pitch/loudness says little (mic gain, voice type); what matters is how far
today's utterance is from how the user normally sounds — hence z-scores.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

BASELINE_FEATURES = ("loudness_db", "pitch_median_hz", "pitch_std_hz", "onset_rate")
# With 2-3 samples the std is tiny and one shout scored z≈80 (2026-12-18); clip and wait.
MIN_SAMPLES_FOR_Z = 5
Z_CLIP = 5.0


@dataclass
class RunningStat:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float, max_n: int) -> None:
        # Welford's update; capping n turns it into slow exponential forgetting.
        self.n = min(self.n + 1, max_n)
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)
        if self.n == max_n:
            self.m2 *= (max_n - 1) / max_n

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0

    def zscore(self, value: float) -> float:
        if self.n < MIN_SAMPLES_FOR_Z or self.std < 1e-6:
            return 0.0
        return max(-Z_CLIP, min(Z_CLIP, (value - self.mean) / self.std))


@dataclass
class VoiceBaseline:
    """Example: b = VoiceBaseline(); b.update({'loudness_db': -20, ...}, 200); b.zscores(f)"""

    stats: dict[str, RunningStat] = field(
        default_factory=lambda: {name: RunningStat() for name in BASELINE_FEATURES}
    )

    @property
    def samples(self) -> int:
        return min(stat.n for stat in self.stats.values())

    def update(self, features: dict[str, float], max_n: int) -> None:
        for name, stat in self.stats.items():
            stat.update(features[name], max_n)

    def zscores(self, features: dict[str, float]) -> dict[str, float]:
        return {name: round(stat.zscore(features[name]), 2) for name, stat in self.stats.items()}


def load_baseline(path: Path) -> VoiceBaseline:
    if not path.exists():
        return VoiceBaseline()
    raw: dict[str, dict[str, float]] = json.loads(path.read_text())
    baseline = VoiceBaseline()
    for name in BASELINE_FEATURES:
        if name in raw:
            baseline.stats[name] = RunningStat(int(raw[name]["n"]), raw[name]["mean"], raw[name]["m2"])
    return baseline


def save_baseline(path: Path, baseline: VoiceBaseline) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: vars(stat) for name, stat in baseline.stats.items()}
    path.write_text(json.dumps(payload, indent=2))
