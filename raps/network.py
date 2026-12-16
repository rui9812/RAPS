from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from raps.agent import Agent, Profile, slug
from raps.config import RAPSConfig
from raps.llm import ChatModel, Embedder, parallel
from raps.messages import Delivery, Publication, Task
from raps.reputation import Watchdog
from raps.tools import TOOLS

AnswerKey = Callable[[str, Task], Optional[str]]


@dataclass(frozen=True)
class Population:
    profiles: Tuple[Profile, ...]
    entry: Tuple[str, ...]
    finisher: str
    rule: str
    open_ended: bool = False
    entry_fan_out: int = 1


@dataclass
class Episode:
    task: str
    final: str
    stop: str
    entry: Dict = field(default_factory=dict)
    trace: List[Dict] = field(default_factory=list)
    reputation: Dict[str, Dict[str, float]] = field(default_factory=dict)


class Network:
    def __init__(self, population: Population, key: AnswerKey, model: ChatModel, embedder: Embedder,
                 config: RAPSConfig = RAPSConfig()):
        self.population = population
        self.key = key
        self.model = model
        self.embedder = embedder
        self.config = config
        self.sim_threshold = embedder.threshold if config.sim_threshold is None else config.sim_threshold
        self.watchdogs = self._watchdogs()

    def _watchdogs(self) -> Dict[str, Watchdog]:
        c = self.config
        settings = (c.decay, c.rep_threshold, c.witness_weight, c.deviation_tolerance, c.testimony_threshold,
                    c.min_observations)
        return {profile.name: Watchdog(profile.name, *settings) for profile in self.population.profiles}

    def solve(self, task: Task) -> Episode:
        watchdogs = self.watchdogs if self.config.carry_reputation else self._watchdogs()
        run = _Run(self, task, watchdogs)
        final, stop = run.execute()
        return Episode(task.id, final, stop, run.entry, run.trace,
                       {name: watchdog.summary() for name, watchdog in watchdogs.items()})


class _Run:
    def __init__(self, network: Network, task: Task, watchdogs: Dict[str, Watchdog]):
        self.network = network
        self.config = network.config
        self.task = task
        population = network.population
        self.agents: Dict[str, Agent] = {
            profile.name: Agent(profile, network.model, watchdogs[profile.name], population.rule,
                                TOOLS[profile.tool]() if profile.tool else None)
            for profile in population.profiles}
        self.thread: List[Publication] = []
        self.trace: List[Dict] = []
        self.entry: Dict = {}
        self.settled: List[Publication] = []
        self.first: Dict[str, Publication] = {}
        self.upstream: Dict[str, List[str]] = {}
        self._answers: Dict[str, Optional[str]] = {}
        self.heard: Set[str] = set()

    def execute(self) -> Tuple[str, str]:
        active = self._admit()
        stop = "cap"
        for index in range(self.config.max_rounds):
            stop, active = self._round(index, active)
            if stop:
                break
        return self._conclude(), stop

    def _admit(self) -> List[Agent]:
        entry = [self.agents[slug(role)] for role in self.network.population.entry]
        needed = self.network.population.entry_fan_out - len(entry)
        if needed <= 0:
            self.entry = asdict(Delivery("task", [agent.name for agent in entry]))
            return entry
        taken = {agent.name for agent in entry}
        directory = {name: agent.subscription for name, agent in self.agents.items() if name not in taken}
        delivery = self._broker(entry[0], Publication("task", "", 0, self.task.text), directory, needed, needed)
        self.entry = asdict(delivery)
        return entry + [self.agents[name] for name in delivery.receivers]

    def _round(self, index: int, active: Sequence[Agent]) -> Tuple[str, List[Agent]]:
        record: Dict = {"round": index, "active": [agent.name for agent in active]}
        self.trace.append(record)
        if self.config.reactive_subscription:
            parallel(lambda agent: agent.subscribe(self.task), active)
        record["subscriptions"] = {agent.name: agent.subscription for agent in active}
        publications = parallel(lambda agent: agent.publish(self.task, index), active)
        if self.config.watchdog:
            record["verdicts"] = self._audit(publications)
        record["publications"] = [
            {"sender": publication.sender, "answer": self._answer(publication), "content": publication.content,
             "queries": list(publication.queries)}
            for publication in publications]
        self.thread.extend(publications)
        for publication in publications:
            self.first.setdefault(publication.sender, publication)
        if self._settles(publications):
            self.settled = [publication for publication in publications if self._answer(publication) is not None]
            return "consensus", []
        if index == self.config.max_rounds - 1:
            return "cap", []
        deliveries = parallel(self._forward, publications)
        record["deliveries"] = [asdict(delivery) for delivery in deliveries]
        self.upstream = {}
        for publication, delivery in zip(publications, deliveries):
            for receiver in delivery.receivers:
                self.agents[receiver].receive(publication)
                self.upstream.setdefault(receiver, []).append(publication.sender)
        self.heard |= set(self.upstream)
        if not self.upstream:
            return "unmatched", []
        return "", [self.agents[name] for name in self.upstream]

    def _audit(self, publications: Sequence[Publication]) -> List[Dict]:
        pairs = [(self.agents[judge], publication) for publication in publications
                 for judge in self.upstream.get(publication.sender, ())]
        return parallel(lambda pair: self._judge(*pair), pairs)

    def _judge(self, judge: Agent, publication: Publication) -> Dict:
        peer = publication.sender
        unsound = judge.judge(self.task, publication)
        if self.config.reputation:
            judge.watchdog.record(peer, unsound)
            if self.config.testimony:
                for witness in self.agents.values():
                    if witness.name not in (judge.name, peer) and witness.watchdog.knows(peer):
                        judge.watchdog.hear(witness.watchdog.testify([peer]))
        return {"judge": judge.name, "peer": peer, "unsound": unsound}

    def _forward(self, publication: Publication) -> Delivery:
        sender = self.agents[publication.sender]
        directory = {name: agent.subscription for name, agent in self.agents.items() if name != sender.name}
        return self._broker(sender, publication, directory, self.config.fan_out)

    def _broker(self, sender: Agent, publication: Publication, directory: Dict[str, str], count: int,
                fallback: int = 1) -> Delivery:
        query = sender.forwarding_query(self.task, publication, directory)
        vectors = self.network.embedder.encode([query, *directory.values()])
        similarity = dict(zip(directory, (float(score) for score in vectors[1:] @ vectors[0])))
        ranked = sorted(directory, key=lambda name: -similarity[name])
        withheld = [name for name in ranked if self.config.reputation and not sender.watchdog.admits(name)]
        eligible = [name for name in ranked if name not in withheld]
        chosen = [name for name in eligible if similarity[name] >= self.network.sim_threshold][:count]
        return Delivery(sender.name, chosen or eligible[:fallback], query,
                        {name: round(similarity[name], 4) for name in ranked}, withheld)

    def _answer(self, publication: Publication) -> Optional[str]:
        if publication.content not in self._answers:
            answer = self.network.key(publication.content, self.task) if publication.stated is not None else None
            self._answers[publication.content] = answer
        return self._answers[publication.content]

    def _settles(self, publications: Sequence[Publication]) -> bool:
        answered = [publication for publication in publications if self._answer(publication) is not None]
        answers = {self._answer(publication) for publication in answered}
        return (len(answers) == 1 and len(answered) >= self.config.quorum
                and all(publication.sender in self.heard for publication in answered))

    def _conclude(self) -> str:
        delegate = self._delegate()
        if not self.settled:
            return delegate.compose(self.task, self.thread)
        if self.network.population.open_ended and delegate.tool is not None:
            agreed = self._answer(self.settled[-1])
            pool = [publication for publication in self.first.values() if self._answer(publication) == agreed]
            drafts = [publication.content for publication in pool or self.settled]
            return delegate.tool.choose(drafts, self.task, [publication.content for publication in self.thread])
        return self.settled[-1].content

    def _delegate(self) -> Agent:
        entry = self.agents[slug(self.network.population.entry[0])]
        finisher = self.agents[slug(self.network.population.finisher)]
        if entry.watchdog.admits(finisher.name):
            return finisher
        speakers = [self.agents[name] for name in dict.fromkeys(publication.sender for publication in self.thread)]
        trusted = [agent for agent in speakers
                   if entry.watchdog.knows(agent.name) and entry.watchdog.admits(agent.name)]
        return min(trusted, key=lambda agent: entry.watchdog.misbehavior(agent.name), default=entry)
