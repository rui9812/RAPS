import ast
import builtins
import doctest
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from raps import prompts
from raps.messages import Task
from raps.retrieval import wiki

CODE_BLOCK = re.compile(r"```([\w+-]*)[ \t]*\n(.*?)```", re.DOTALL)
PYTHON = {"python", "python3", "py"}


def code_blocks(text: str) -> List[str]:
    blocks = [(language.lower(), body.strip()) for language, body in CODE_BLOCK.findall(text or "") if body.strip()]
    python = [body for language, body in blocks if language in PYTHON]
    return python or [body for language, body in blocks if not language]


def last_program(text: str) -> str:
    blocks = code_blocks(text)
    return blocks[-1] if blocks else ""


@dataclass(frozen=True)
class Execution:
    ok: bool
    stdout: str
    stderr: str

    @property
    def error(self) -> str:
        lines = [line for line in self.stderr.strip().splitlines() if line.strip()]
        return lines[-1][:300] if lines else "no output"


def run_python(source: str, timeout: float = 15.0) -> Execution:
    with tempfile.TemporaryDirectory() as workdir:
        script = Path(workdir) / "main.py"
        script.write_text(source, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, "-I", str(script)], cwd=workdir, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return Execution(False, "", "TimeoutError: execution exceeded the time limit")
    return Execution(done.returncode == 0, done.stdout[-6000:], done.stderr[-3000:])


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    text: str
    fatal: bool = False


class Tool:
    name = "tool"
    reflect = False
    searches = 0
    remedy = ""
    instruction = ""

    @classmethod
    def prepare(cls) -> None:
        pass

    def __call__(self, text: str, task: Task) -> Optional[ToolResult]:
        raise NotImplementedError

    def inspect(self, text: str, task: Task) -> Optional[ToolResult]:
        return self(text, task)

    def lookup(self, query: str) -> str:
        raise NotImplementedError

    def repairs(self, result: ToolResult) -> bool:
        return result.fatal

    def choose(self, drafts: Sequence[str], task: Task, thread: Sequence[str]) -> str:
        counts = Counter(drafts)
        return max(reversed(drafts), key=lambda draft: counts[draft])


class PythonExecutor(Tool):
    name = "python"
    reflect = True
    marker = "__RAPS_ANSWER__"
    remedy = ("Keep the whole Python program in one code block that assigns the result to a variable named answer "
              "and holds nothing but code, with no prose and no comments about the values, while the Work, "
              "Requirement and Answer sections stay outside that block.")

    def __call__(self, text, task):
        program = last_program(text)
        if not program:
            return ToolResult(False, "No Python code block was found; write the program in one code block.")
        return self.execute(program)

    def inspect(self, text, task):
        program = last_program(text)
        return self.execute(program) if program else None

    def execute(self, program: str) -> ToolResult:
        probe = f"\n\nprint({self.marker!r} + repr(globals().get('answer')))\n"
        result = run_python(program + probe)
        if not result.ok:
            return ToolResult(False, f"Execution failed: {result.error}")
        lines = [line for line in result.stdout.splitlines() if line.startswith(self.marker)]
        value = lines[-1][len(self.marker):] if lines else "None"
        if value == "None":
            return ToolResult(False, "The program ran but did not assign the result to `answer`.")
        return ToolResult(True, f"Executed the program: answer = {value.strip(chr(39))}")


class PythonCalculator(PythonExecutor):
    name = "calculator"
    instruction = ("You can run Python, but not through a function-calling interface: the only way is a code block "
                   "in your reply. When the answer turns on an arithmetic computation, write one short ```python "
                   "block that computes it with the standard library and assigns the result to a variable named "
                   "answer. It is executed and the result comes back to you before you publish. Answer directly, "
                   "without code, when the question is conceptual or the arithmetic is trivial.")

    def __call__(self, text, task):
        return self.inspect(text, task)


@dataclass(frozen=True)
class Example:
    source: str
    want: str


def public_examples(task: Task) -> List[Example]:
    entry_point = task.context.get("entry_point", "")
    examples = []
    for example in doctest.DocTestParser().get_examples(task.context.get("prompt", task.text) or ""):
        want = "\n".join(line for line in example.want.strip().splitlines()
                         if line.strip() not in ('"""', "'''")).strip()
        if want:
            examples.append(Example(_aimed(example.source.strip(), entry_point), want))
    return examples


def _aimed(source: str, entry_point: str) -> str:
    try:
        call = ast.parse(source, mode="eval").body
    except SyntaxError:
        return source
    if not entry_point or not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) \
            or call.func.id == entry_point or hasattr(builtins, call.func.id):
        return source
    call.func.id = entry_point
    return ast.unparse(call)


_HARNESS = """

import json as __json
__results = []
for __source, __want in __json.loads({cases!r}):
    try:
        __got = eval(__source)
        __ok = __want in (repr(__got), str(__got))
        if not __ok:
            try:
                __ok = __got == eval(__want)
            except Exception:
                pass
        __results.append([bool(__ok), repr(__got)[:160]])
    except Exception as __error:
        __results.append([False, type(__error).__name__ + ': ' + str(__error)[:160]])
print({marker!r} + __json.dumps(__results))
"""


@dataclass(frozen=True)
class TestReport:
    passed: int
    total: int
    failures: Tuple[str, ...]
    outcomes: Tuple[Tuple[bool, str], ...] = ()

    @property
    def clean(self) -> bool:
        return self.total > 0 and self.passed == self.total

    def describe(self) -> str:
        head = f"Public tests: {self.passed}/{self.total} passed"
        return head if not self.failures else head + "\n" + "\n".join(self.failures[:4])


def check_examples(program: str, examples: List[Example], timeout: float = 15.0) -> TestReport:
    marker = "__RAPS_RESULTS__"
    cases = json.dumps([[example.source, example.want] for example in examples])
    result = run_python(program + _HARNESS.format(cases=cases, marker=marker), timeout)
    lines = [line for line in result.stdout.splitlines() if line.startswith(marker)]
    if not lines:
        return TestReport(0, len(examples), (f"the program failed to run: {result.error}",))
    outcomes = json.loads(lines[-1][len(marker):])
    failures = tuple(f"{example.source} expected {example.want}, got {got}"
                     for example, (ok, got) in zip(examples, outcomes) if not ok)
    return TestReport(len(examples) - len(failures), len(examples), failures,
                      tuple((bool(ok), got) for ok, got in outcomes))


def run_calls(program: str, calls: Sequence[str]) -> Tuple[str, ...]:
    report = check_examples(program, [Example(call, "") for call in calls])
    return tuple(got for _, got in report.outcomes) or ("crashed",) * len(calls)


def imports(source: str) -> str:
    lines = [line for line in source.splitlines() if re.match(r"(from|import)\s", line)]
    return "\n".join(lines) + "\n\n" if lines else ""


def implementation(text: str, entry_point: str = "") -> str:
    blocks = code_blocks(text)
    defining = [block for block in blocks if entry_point and f"def {entry_point}(" in block]
    return (defining or blocks or [""])[-1]


def assemble(text: str, task: Task) -> str:
    program = implementation(text, task.context.get("entry_point", ""))
    return imports(task.context.get("prompt", "")) + program if program else ""


def fingerprint(program: str) -> str:
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return "ast:" + hashlib.sha1(ast.dump(tree).encode()).hexdigest()[:12]


def behaviour(text: str, task: Task) -> str:
    program = assemble(text, task)
    if not program:
        return ""
    examples = public_examples(task)
    if not examples:
        return fingerprint(program)
    return "|".join("pass" if ok else got for ok, got in check_examples(program, examples).outcomes)


def probe_calls(texts: Sequence[str], entry_point: str, limit: int = 40) -> List[str]:
    calls: List[str] = []
    for block in (block for text in texts for block in code_blocks(text)):
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point \
                    and _literal(node):
                call = ast.unparse(node)
                if call not in calls:
                    calls.append(call)
    return calls[:limit]


def _literal(call: ast.Call) -> bool:
    try:
        for argument in [*call.args, *(keyword.value for keyword in call.keywords)]:
            ast.literal_eval(argument)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


class PublicTestRunner(Tool):
    name = "tests"

    def choose(self, drafts, task, thread):
        distinct = list(dict.fromkeys(drafts))
        entry_point = task.context.get("entry_point", "")
        examples = public_examples(task)
        calls = list(dict.fromkeys([example.source for example in examples] + probe_calls(thread, entry_point)))
        if len(distinct) < 2 or not calls:
            return super().choose(drafts, task, thread)
        programs = {draft: assemble(draft, task) for draft in distinct}
        outputs = {draft: run_calls(programs[draft], calls) for draft in distinct}
        support = Counter(outputs[draft] for draft in drafts)
        return max(distinct, key=lambda draft: (support[outputs[draft]], -distinct.index(draft)))

    def __call__(self, text, task):
        program = assemble(text, task)
        if not program:
            return ToolResult(False, "No Python code block was found; return the full implementation in one block.",
                              True)
        examples = public_examples(task)
        if not examples:
            return None
        report = check_examples(program, examples)
        return ToolResult(report.clean, report.describe(), report.passed == 0)

    def inspect(self, text, task):
        return self(text, task) if assemble(text, task) else None


class WikiSearch(Tool):
    name = "wiki"
    searches = 2
    instruction = prompts.retrieval(searches)

    @classmethod
    def prepare(cls):
        wiki().client.info()

    def __call__(self, text, task):
        return None

    def lookup(self, query):
        return "\n\n".join(f"[{title}] {text}" for title, text in wiki().search(query))


TOOLS: Dict[str, type] = {"python": PythonExecutor, "calculator": PythonCalculator, "tests": PublicTestRunner,
                         "wiki": WikiSearch}
