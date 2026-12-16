import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

SECTION = re.compile(r"^[ \t*_#>]*(work|requirement|answer)[ \t*_]*(?::[ \t]*|$)", re.IGNORECASE | re.MULTILINE)
SILENT = ("none", "n/a", "nothing")
DECORATION = " *_`\"'.\n\t"


@dataclass(frozen=True)
class Task:
    id: str
    text: str
    answer: str = ""
    context: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Publication:
    sender: str
    role: str
    round: int
    content: str
    evidence: str = ""
    queries: Tuple[str, ...] = ()

    @property
    def sections(self) -> Dict[str, str]:
        marks = list(SECTION.finditer(self.content))
        ends = [mark.start() for mark in marks[1:]] + [len(self.content)]
        return {mark.group(1).lower(): self.content[mark.end():end].strip()
                for mark, end in zip(marks, ends)}

    @property
    def stated(self) -> Optional[str]:
        text = (self.sections.get("answer") or "").strip(DECORATION)
        return None if text.lower() in SILENT else text

    def render(self, viewer: str = "") -> str:
        author = "you" if self.sender == viewer else self.role
        return f"[{author} | round {self.round}]\n{self.content}"


def render(publications: Sequence[Publication], viewer: str = "") -> str:
    return "\n\n".join(publication.render(viewer) for publication in publications)


@dataclass(frozen=True)
class Testimony:
    reporter: str
    beliefs: Dict[str, Tuple[float, float]]


@dataclass
class Delivery:
    sender: str
    receivers: List[str]
    query: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    withheld: List[str] = field(default_factory=list)
