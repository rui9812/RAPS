import argparse
from pathlib import Path

from raps.retrieval import connect, corpus_files


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m raps.index")
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    if not corpus_files(args.corpus):
        parser.error(f"no .jsonl or .parquet corpus at {args.corpus}")
    index = connect(timeout=120.0)
    if index.client.indices.exists(index=index.index):
        parser.error(f"index {index.index} already exists")
    count, rejected = index.build(args.corpus)
    print(f"{index.index}: {count} passages, {rejected} rejected")


if __name__ == "__main__":
    main()
