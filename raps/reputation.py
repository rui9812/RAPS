import threading
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

from raps.messages import Testimony


@dataclass
class Beta:
    x: float = 1.0
    y: float = 1.0

    @property
    def mean(self) -> float:
        return self.x / (self.x + self.y)

    @property
    def variance(self) -> float:
        n = self.x + self.y
        return self.x * self.y / (n * n * (n + 1.0))

    def observe(self, event: bool, decay: float) -> None:
        self.x = decay * self.x + float(event)
        self.y = decay * self.y + float(not event)

    def absorbed(self, evidence: Iterable["Beta"], weight: float) -> "Beta":
        merged = Beta(self.x, self.y)
        for other in evidence:
            merged.x += weight * max(0.0, other.x - 1.0)
            merged.y += weight * max(0.0, other.y - 1.0)
        return merged

    def pair(self) -> Tuple[float, float]:
        return round(self.x, 6), round(self.y, 6)


def deviation(a: Beta, b: Beta) -> float:
    spread = (a.variance + b.variance) ** 0.5
    return abs(a.mean - b.mean) / spread if spread > 0 else 0.0


class Watchdog:
    def __init__(self, owner: str, decay: float = 0.9, rep_threshold: float = 0.7,
                 witness_weight: float = 0.1, deviation_tolerance: float = 1.0,
                 testimony_threshold: float = 0.5, min_observations: int = 1):
        self.owner = owner
        self.decay = decay
        self.rep_threshold = rep_threshold
        self.witness_weight = witness_weight
        self.deviation_tolerance = deviation_tolerance
        self.testimony_threshold = testimony_threshold
        self.min_observations = min_observations
        self.first_hand: Dict[str, Beta] = {}
        self.credibility: Dict[str, Beta] = {}
        self.reports: Dict[str, Dict[str, Beta]] = {}
        self.observations: Dict[str, int] = {}
        self._lock = threading.RLock()

    def record(self, peer: str, misbehaved: bool) -> None:
        with self._lock:
            self.first_hand.setdefault(peer, Beta()).observe(misbehaved, self.decay)
            self.observations[peer] = self.observations.get(peer, 0) + 1

    def merged(self, peer: str) -> Beta:
        with self._lock:
            base = self.first_hand.get(peer, Beta())
            return base.absorbed(self.reports.get(peer, {}).values(), self.witness_weight)

    def hear(self, testimony: Testimony) -> None:
        reporter = testimony.reporter
        if reporter == self.owner:
            return
        with self._lock:
            credibility = self.credibility.setdefault(reporter, Beta())
            trusted = credibility.mean <= self.testimony_threshold
            for peer, (x, y) in testimony.beliefs.items():
                if peer in (self.owner, reporter):
                    continue
                report = Beta(x, y)
                consistent = deviation(report, self.merged(peer)) < self.deviation_tolerance
                credibility.observe(not consistent, self.decay)
                admitted = self.reports.setdefault(peer, {})
                if trusted or consistent:
                    admitted[reporter] = report
                else:
                    admitted.pop(reporter, None)

    def knows(self, peer: str) -> bool:
        with self._lock:
            return peer in self.first_hand

    def testify(self, peers: Sequence[str]) -> Testimony:
        with self._lock:
            return Testimony(self.owner, {peer: self.first_hand[peer].pair() for peer in peers
                                          if peer in self.first_hand})

    def misbehavior(self, peer: str) -> float:
        return self.merged(peer).mean

    def admits(self, peer: str) -> bool:
        with self._lock:
            if self.observations.get(peer, 0) < self.min_observations:
                return True
            return self.misbehavior(peer) <= self.rep_threshold

    def summary(self) -> Dict[str, float]:
        with self._lock:
            peers = set(self.first_hand) | set(self.reports)
            return {peer: round(self.misbehavior(peer), 4) for peer in sorted(peers)}

