import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterator, List, Tuple

PASSAGE_WORDS = 128
ANALYSIS = {"analyzer": {"default": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase", "kstem"]}}}
MAPPINGS = {"properties": {"title": {"type": "text"}, "text": {"type": "text"}}}


def passages(text: str) -> Iterator[str]:
    words = (text or "").split()
    for start in range(0, len(words), PASSAGE_WORDS):
        chunk = " ".join(words[start:start + PASSAGE_WORDS])
        if len(chunk) > 50:
            yield chunk


def corpus_files(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    return sorted([*source.glob("*.parquet"), *source.glob("*.jsonl")])


def articles(path: Path) -> Iterator[Tuple[str, str]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["title", "text"]):
            rows = batch.to_pydict()
            yield from zip(rows["title"], rows["text"])
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                yield row.get("title") or "", row.get("text") or ""


class WikiIndex:
    def __init__(self, url: str, index: str, timeout: float = 30.0):
        from elasticsearch import Elasticsearch
        self.client = Elasticsearch(url, request_timeout=timeout, connections_per_node=64)
        self.index = index

    def search(self, query: str, size: int = 5, chars: int = 600) -> List[Tuple[str, str]]:
        hits = self.client.search(index=self.index, size=size,
                                  query={"multi_match": {"query": query, "fields": ["title", "text"]}})["hits"]["hits"]
        return [(hit["_source"]["title"], hit["_source"]["text"][:chars]) for hit in hits]

    def build(self, source: Path) -> Tuple[int, int]:
        from elasticsearch import helpers
        self.client.indices.create(index=self.index, mappings=MAPPINGS, settings={
            "number_of_shards": 4, "number_of_replicas": 0, "refresh_interval": "-1", "analysis": ANALYSIS})
        outcomes = helpers.parallel_bulk(self.client, self._documents(source), thread_count=8, chunk_size=2000,
                                         queue_size=8, raise_on_error=False)
        rejected = sum(not ok for ok, _ in outcomes)
        self.client.indices.put_settings(index=self.index, settings={"refresh_interval": "1s"})
        self.client.indices.refresh(index=self.index)
        return self.client.count(index=self.index)["count"], rejected

    def _documents(self, source: Path) -> Iterator[dict]:
        for path in corpus_files(source):
            for title, text in articles(path):
                for chunk in passages(text):
                    yield {"_index": self.index, "title": title, "text": chunk}
            print(f"indexed {path.name}", flush=True)


def connect(timeout: float = 30.0) -> WikiIndex:
    return WikiIndex(os.environ.get("ES_URL", "http://127.0.0.1:9200"), os.environ.get("WIKI_INDEX", "wiki_kstem"),
                     timeout)


@lru_cache(maxsize=None)
def wiki() -> WikiIndex:
    return connect()
