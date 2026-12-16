import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from raps import pools
from raps.messages import Task
from raps.network import Population
from raps.tools import assemble, behaviour, run_python

NUMBER = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
ANSWER_LINE = re.compile(r"(?i:answer)\s*(?:(?i:is))?\s*[:：]\s*([^\n]*)")


def number(text: str) -> Optional[str]:
    cleaned = text.replace("$", "")
    lines = ANSWER_LINE.findall(cleaned)
    found = (NUMBER.findall(lines[-1])[:1] if lines else []) or NUMBER.findall(cleaned)[-1:]
    if not found:
        return None
    rendered = f"{float(found[0].replace(',', '')):.4f}".rstrip("0").rstrip(".")
    return "0" if rendered == "-0" else rendered


def choice(text: str, letters: str) -> Optional[str]:
    patterns = (rf"(?i:answer)\s*[:：]\s*[*(\[\s]*([{letters}])(?![A-Za-z])",
                rf"(?i:answer is)\s*[*(\[\s]*([{letters}])(?![A-Za-z])")
    for pattern in patterns:
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    last = re.fullmatch(rf"[*(\[]*([{letters}])[)\].:*]*", lines[-1]) if lines else None
    return last.group(1) if last else None


def sample(tasks: List[Task], limit: Optional[int], seed: int) -> List[Task]:
    if limit is None or limit >= len(tasks):
        return tasks
    chosen = sorted(random.Random(seed).sample(range(len(tasks)), limit))
    return [tasks[index] for index in chosen]


class Benchmark:
    name = ""
    population: Population
    default_limit: Optional[int] = None

    def load(self, root: Path) -> List[Task]:
        raise NotImplementedError

    def key(self, text: str, task: Task) -> Optional[str]:
        raise NotImplementedError

    def correct(self, text: str, task: Task) -> bool:
        return self.key(text, task) == task.answer

    def tasks(self, root: Path, limit: Optional[int] = None, seed: int = 0,
              exclude_seed: Optional[int] = None) -> List[Task]:
        tasks = self.load(root)
        if exclude_seed is not None:
            held = {task.id for task in sample(tasks, self.default_limit, exclude_seed)}
            tasks = [task for task in tasks if task.id not in held]
        return sample(tasks, limit or self.default_limit, seed)


class MMLU(Benchmark):
    name = "mmlu"
    population = pools.MMLU
    default_limit = 153

    def load(self, root):
        tasks = []
        for path in sorted((root / "mmlu").glob("*.csv")):
            subject = path.stem.removesuffix("_val")
            with path.open(newline="", encoding="utf-8") as handle:
                for index, row in enumerate(csv.reader(handle)):
                    question, *options, answer = row
                    lines = "\n".join(f"{letter}) {option}" for letter, option in zip("ABCD", options))
                    tasks.append(Task(f"{subject}-{index}", f"{question}\n\n{lines}", answer.strip(),
                                      {"subject": subject}))
        return tasks

    def key(self, text, task):
        return choice(text, "A-D")


class GSM8K(Benchmark):
    name = "gsm8k"
    population = pools.ARITHMETIC
    default_limit = 300

    def load(self, root):
        rows = [json.loads(line) for line in (root / "gsm8k.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return [Task(f"gsm8k-{index}", row["question"].strip(), number(row["answer"].split("####")[-1]))
                for index, row in enumerate(rows)]

    def key(self, text, task):
        return number(text)


class SVAMP(Benchmark):
    name = "svamp"
    population = pools.ARITHMETIC
    default_limit = 300

    def load(self, root):
        rows = json.loads((root / "svamp.json").read_text(encoding="utf-8"))
        return [Task(row["ID"], f"{row['Body'].strip()} {row['Question'].strip()}", number(str(row["Answer"])))
                for row in rows]

    def key(self, text, task):
        return number(text)


class AQuA(Benchmark):
    name = "aqua"
    population = pools.MATH_CHOICE

    def load(self, root):
        rows = [json.loads(line) for line in (root / "aqua.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return [Task(f"aqua-{index}", f"{row['question'].strip()}\n\nOptions:\n" + "\n".join(row["options"]),
                     row["correct"].strip()) for index, row in enumerate(rows)]

    def key(self, text, task):
        return choice(text, "A-E")


class HumanEval(Benchmark):
    name = "humaneval"
    population = pools.CODE

    def load(self, root):
        rows = [json.loads(line) for line in (root / "humaneval-py.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return [Task(row["name"],
                     "Implement the following Python function so that it meets its specification.\n\n"
                     f"```python\n{row['prompt']}```",
                     context={"prompt": row["prompt"], "test": row["test"], "entry_point": row["entry_point"]})
                for row in rows]

    def key(self, text, task):
        return behaviour(text, task) or None

    def correct(self, text, task):
        program = assemble(text, task)
        return bool(program) and run_python(f"{program}\n\n{task.context['test']}", timeout=30.0).ok


BENCHMARKS: Dict[str, Benchmark] = {benchmark.name: benchmark for benchmark in
                                    (MMLU(), GSM8K(), SVAMP(), AQuA(), HumanEval())}
