import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from raps import prompts
from raps.llm import ChatModel
from raps.messages import Publication, Task, render
from raps.reputation import Watchdog
from raps.tools import Tool

VERDICT = re.compile(r"VERDICT\W*(UNSOUND|SOUND)")
FAULT = re.compile(r"FAULT\s*:\s*(.+)", re.IGNORECASE)
SEARCH = re.compile(r"\bSEARCH:(.+)", re.IGNORECASE)
LABEL = re.compile(r"^(?:reactive part|subscription)\s*:\s*", re.IGNORECASE)


def slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")


def _grounded(quote: str, content: str) -> bool:
    text = " ".join(quote.replace("*", "").split()).strip(" \"'`“”‘’.")
    return len(text) >= 10 and text in " ".join(content.replace("*", "").split())


@dataclass(frozen=True)
class Profile:
    role: str
    description: str
    seed: str
    tool: Optional[str] = None

    @property
    def name(self) -> str:
        return slug(self.role)


class Agent:
    def __init__(self, profile: Profile, model: ChatModel, watchdog: Watchdog, rule: str, tool: Optional[Tool] = None):
        self.profile = profile
        self.model = model
        self.watchdog = watchdog
        self.rule = rule
        self.tool = tool
        self.subscription = profile.seed
        self.history: List[Publication] = []
        self.inbox: List[Publication] = []
        self.fresh: List[Publication] = []

    @property
    def name(self) -> str:
        return self.profile.name

    @property
    def role(self) -> str:
        return self.profile.role

    def receive(self, publication: Publication) -> None:
        self.inbox.append(publication)

    def subscribe(self, task: Task) -> str:
        reply = self.model(prompts.SUBSCRIBER, prompts.subscriber_user(
            self.role, self.profile.description, self.profile.seed, self.subscription, task.text,
            render(self.inbox, self.name), render(self.history, self.name)), max_tokens=300)
        intent = LABEL.sub("", " ".join(reply.replace("*", "").split()))
        self.subscription = f"{self.profile.seed} {intent}"
        return self.subscription

    def publish(self, task: Task, round_: int) -> Publication:
        self.fresh, self.inbox = self.inbox, []
        for publication in self.fresh:
            self._remember(publication)
        system = prompts.publisher_system(self.role, self.profile.description, self.subscription)
        user = prompts.publisher_user(task.text, render(self.history, self.name), self.rule)
        publication = Publication(self.name, self.role, round_, *self._work(system, user, task))
        self._remember(publication)
        return publication

    def _remember(self, publication: Publication) -> None:
        self.history = [item for item in self.history if item.sender != publication.sender] + [publication]

    def forwarding_query(self, task: Task, publication: Publication, directory: Dict[str, str]) -> str:
        listing = "\n".join(f"- {text}" for text in directory.values())
        reply = self.model(prompts.BROKER, prompts.broker_user(
            task.text, publication.content, render(self.fresh, self.name), listing), max_tokens=300)
        return " ".join(reply.split())

    def judge(self, task: Task, publication: Publication) -> bool:
        standing = [item for item in self.history if item.sender == self.name]
        evidence = publication.evidence or self._evidence(publication, task)
        reply = self.model(prompts.WATCHDOG, prompts.watchdog_user(
            task.text, render(standing, self.name), publication.render(), evidence), max_tokens=600)
        verdicts = VERDICT.findall(reply.upper())
        if not verdicts or verdicts[-1] != "UNSOUND":
            return False
        quotes = FAULT.findall(reply)
        return bool(quotes) and _grounded(quotes[-1], publication.content)

    def _evidence(self, publication: Publication, task: Task) -> str:
        if self.tool is None:
            return ""
        result = self.tool.inspect(publication.content, task)
        return "" if result is None else result.text

    def compose(self, task: Task, thread: Sequence[Publication]) -> str:
        system = prompts.aggregator_system(self.role, self.profile.description)
        user = prompts.aggregator_user(task.text, render(thread, self.name), self.rule)
        return self._work(system, user, task)[0]

    def _work(self, system: str, user: str, task: Task) -> Tuple[str, str, Tuple[str, ...]]:
        if self.tool and self.tool.instruction:
            system = f"{system}\n\n{self.tool.instruction}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        content, queries = self._consult(messages)
        result = self.tool(content, task) if self.tool else None
        if result is not None and (self.tool.reflect or self.tool.repairs(result)):
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": prompts.tool_feedback(result.text, self.tool.remedy)}]
            revised = self.model.chat(messages)
            again = self.tool(revised, task)
            if again is None or again.ok or not result.ok:
                content, result = revised, again
        if result is None:
            return content, "", queries
        return f"{content}\n\nExecution evidence: {result.text}", result.text if result.ok else "", queries

    def _consult(self, messages: List[Dict[str, str]]) -> Tuple[str, Tuple[str, ...]]:
        content = self.model.chat(messages)
        budget = self.tool.searches if self.tool else 0
        queries: List[str] = []
        while budget:
            found = SEARCH.search(content)
            query = found.group(1).strip(" *_`\"'")[:200] if found else ""
            if not query:
                break
            messages += [{"role": "assistant", "content": content[:found.end()]}]
            if len(queries) == budget:
                messages += [{"role": "user", "content": prompts.SEARCH_SPENT}]
                return self.model.chat(messages), tuple(queries)
            queries.append(query)
            passages = self.tool.lookup(query)
            messages += [{"role": "user", "content": prompts.retrieval_result(query, passages, budget - len(queries))}]
            content = self.model.chat(messages)
        return content, tuple(queries)
