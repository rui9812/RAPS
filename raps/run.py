import argparse
import dataclasses
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

from raps.benchmarks import BENCHMARKS
from raps.config import VARIANTS, RAPSConfig
from raps.llm import chat_model, embedder
from raps.network import Network, Population
from raps.tools import TOOLS

ROOT = Path(__file__).resolve().parent.parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m raps.run")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="raps")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-seed", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--sim-threshold", type=float)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--tag", default="")
    parser.add_argument("--set", nargs="+", default=[], metavar="FIELD=VALUE")
    return parser.parse_args()


def overrides(pairs) -> dict:
    fields = {item.name: item.type for item in dataclasses.fields(RAPSConfig)}
    changes = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if name not in fields:
            raise SystemExit(f"--set: unknown parameter {name}")
        kind = fields[name] if isinstance(fields[name], type) else type(getattr(RAPSConfig(), name) or 0.0)
        changes[name] = value.lower() in ("1", "true", "yes") if kind is bool else kind(value)
    return changes


def summarize(records) -> dict:
    count = len(records)
    if not count:
        return {"tasks": 0}
    return {
        "tasks": count,
        "accuracy": round(100.0 * sum(r["correct"] for r in records) / count, 2),
        "stops": dict(Counter(r["stop"] for r in records)),
    }


def equip(population: Population, retrieval: bool) -> Population:
    if not retrieval:
        population = replace(population, profiles=tuple(
            replace(profile, tool=None) if profile.tool and TOOLS[profile.tool].searches else profile
            for profile in population.profiles))
    for name in sorted({profile.tool for profile in population.profiles if profile.tool}):
        TOOLS[name].prepare()
    return population


def main() -> None:
    args = arguments()
    benchmark = BENCHMARKS[args.benchmark]
    config = RAPSConfig().ablate(**VARIANTS[args.variant])
    if args.sim_threshold is not None:
        config = config.ablate(sim_threshold=args.sim_threshold)
    if args.max_rounds is not None:
        config = config.ablate(max_rounds=args.max_rounds)
    config = config.ablate(**overrides(args.set))
    population = equip(benchmark.population, not args.no_retrieval)
    model = chat_model(args.model, max_tokens=args.max_tokens, temperature=args.temperature)
    network = Network(population, benchmark.key, model, embedder(args.embedder), config)
    tasks = benchmark.tasks(args.data, args.limit, args.seed, args.exclude_seed)
    label = f"{args.variant}{'-' + args.tag if args.tag else ''}"
    target = args.out / args.benchmark / f"{label}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in target.read_text().splitlines()] if target.exists() else []
    finished = {record["task"] for record in records}
    pending = [task for task in tasks if task.id not in finished]
    wanted = {task.id for task in tasks}
    records = [record for record in records if record["task"] in wanted]

    def solve(task):
        episode = network.solve(task)
        record = asdict(episode)
        record.update(answer=task.answer, predicted=benchmark.key(episode.final, task),
                      correct=benchmark.correct(episode.final, task))
        return record

    with target.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(solve, task): task for task in pending}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
            except Exception as error:
                print(f"{task.id} failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                continue
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            records.append(record)
            stats = summarize(records)
            print(f"[{len(records)}/{len(tasks)}] {task.id} correct={record['correct']} stop={record['stop']} "
                  f"acc={stats['accuracy']}", flush=True)
    summary = {"benchmark": args.benchmark, "variant": args.variant, "model": args.model,
               "embedder": args.embedder, "sim_threshold": network.sim_threshold, "config": asdict(config),
               "tools": sorted({profile.tool for profile in population.profiles if profile.tool}),
               **summarize(records)}
    target.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
