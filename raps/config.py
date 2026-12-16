from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class RAPSConfig:
    max_rounds: int = 5
    fan_out: int = 3
    quorum: int = 2
    sim_threshold: Optional[float] = None
    decay: float = 0.9
    rep_threshold: float = 0.7
    witness_weight: float = 0.1
    deviation_tolerance: float = 1.0
    testimony_threshold: float = 0.5
    min_observations: int = 1
    reactive_subscription: bool = True
    watchdog: bool = True
    reputation: bool = True
    testimony: bool = True
    carry_reputation: bool = True

    def ablate(self, **changes) -> "RAPSConfig":
        return replace(self, **changes)


VARIANTS = {
    "raps": {},
    "no_rs": {"reactive_subscription": False},
    "no_br": {"watchdog": False, "reputation": False},
    "no_both": {"reactive_subscription": False, "watchdog": False, "reputation": False},
}
