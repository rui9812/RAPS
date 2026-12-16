import itertools
import os
import random
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Sequence, TypeVar

import numpy as np

Message = Dict[str, str]
T = TypeVar("T")
R = TypeVar("R")


def parallel(fn: Callable[[T], R], items: Iterable[T], workers: Optional[int] = None) -> List[R]:
    items = list(items)
    if len(items) <= 1 or workers == 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers or len(items)) as pool:
        return list(pool.map(fn, items))


PATIENCE = float(os.getenv("RAPS_PATIENCE", "1800"))
REJECTIONS = 6


def _status(error: Exception) -> Optional[int]:
    return getattr(error, "status_code", None)


def _retry(call, patience: float = PATIENCE):
    deadline = time.monotonic() + patience
    for attempt in itertools.count():
        try:
            return call()
        except Exception as error:
            status = _status(error)
            if status in (401, 403, 404) or (status == 400 and attempt + 1 >= REJECTIONS):
                raise
            pause = min(60.0, 1.5 * 2 ** attempt) * (0.5 + random.random())
            if time.monotonic() + pause > deadline:
                raise
            time.sleep(pause)


class EmptyCompletion(RuntimeError):
    pass


class UpstreamError(RuntimeError):
    pass


class ChatModel:
    def __init__(self, name: str, max_tokens: int = 2000, temperature: Optional[float] = None,
                 reasoning: bool = False):
        self.name = name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning = reasoning

    def complete(self, messages: Sequence[Message], max_tokens: int) -> str:
        raise NotImplementedError

    def chat(self, messages: Sequence[Message], max_tokens: Optional[int] = None) -> str:
        return _retry(lambda: self.complete(messages, max_tokens or self.max_tokens))

    def __call__(self, system: str, user: str, max_tokens: Optional[int] = None) -> str:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)

    def _sampling(self) -> Dict[str, float]:
        return {} if self.temperature is None else {"temperature": self.temperature}


class MessagesChat(ChatModel):
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)
        import anthropic
        self.client = anthropic.Anthropic(max_retries=0, timeout=300.0)

    def complete(self, messages, max_tokens):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        options = {} if self.reasoning else {"thinking": {"type": "disabled"}}
        response = self.client.messages.create(model=self.name, system=system, messages=turns,
                                               max_tokens=max_tokens, **options, **self._sampling())
        if not getattr(response, "content", None):
            raise UpstreamError(str(getattr(response, "error", "")) or self.name)
        text = "".join(getattr(block, "text", "") or "" for block in response.content).strip()
        if not text:
            raise EmptyCompletion(self.name)
        return text


def _versioned(url: Optional[str]) -> Optional[str]:
    return url.rstrip("/") + "/v1" if url and not url.rstrip("/").endswith("/v1") else url


class CompletionsChat(ChatModel):
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)
        import openai
        options = {key: value for key, value in (
            ("api_key", os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")),
            ("base_url", _versioned(os.getenv("OPENAI_BASE_URL") or os.getenv("ANTHROPIC_BASE_URL")))) if value}
        self.client = openai.OpenAI(max_retries=0, timeout=300.0, **options)

    def complete(self, messages, max_tokens):
        response = self.client.chat.completions.create(model=self.name, messages=list(messages),
                                                       max_completion_tokens=max_tokens, **self._sampling())
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise EmptyCompletion(self.name)
        return text


PROVIDERS = {"messages": MessagesChat, "completions": CompletionsChat}


def chat_model(name: str, **kwargs) -> ChatModel:
    provider = os.getenv("RAPS_PROVIDER") or ("completions" if name.startswith(("gpt-", "o1", "o3")) else "messages")
    return PROVIDERS[provider](name, **kwargs)


class Embedder:
    threshold = 0.5

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class LocalEmbedder(Embedder):
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device="cpu")
        self._lock = threading.Lock()

    def encode(self, texts):
        with self._lock:
            vectors = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class RemoteEmbedder(Embedder):
    def __init__(self, name: str):
        import openai
        self.name = name
        self.client = openai.OpenAI(max_retries=0, timeout=120.0)

    def encode(self, texts):
        response = _retry(lambda: self.client.embeddings.create(model=self.name, input=list(texts)))
        vectors = np.asarray([item.embedding for item in sorted(response.data, key=lambda item: item.index)],
                             dtype=np.float32)
        return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, capacity: int = 50000):
        self.inner = inner
        self.threshold = inner.threshold
        self.capacity = capacity
        self._cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def encode(self, texts):
        keys = [" ".join(str(text).split()) or "-" for text in texts]
        with self._lock:
            missing = [key for key in dict.fromkeys(keys) if key not in self._cache]
        if missing:
            fresh = self.inner.encode(missing)
            with self._lock:
                if len(self._cache) + len(missing) > self.capacity:
                    self._cache.clear()
                self._cache.update(zip(missing, fresh))
        with self._lock:
            return np.stack([self._cache[key] for key in keys])


class LexicalEmbedder(Embedder):
    STOPWORDS = frozenset(
        "a an and are as at be by can do for from has have i in into is it its me my need needs of on or "
        "that the their them then this to was we what which who will with you your should would next".split())

    threshold = 0.2

    def __init__(self, dimensions: int = 4096):
        self.dimensions = dimensions

    def _terms(self, text: str) -> List[str]:
        words = re.findall(r"[a-z][a-z0-9]+", text.lower())
        return [word[:-1] if len(word) > 4 and word.endswith("s") else word
                for word in words if word not in self.STOPWORDS]

    def encode(self, texts):
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in self._terms(text):
                vectors[row, zlib.crc32(term.encode()) % self.dimensions] += 1.0
        vectors = np.log1p(vectors)
        return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


@lru_cache(maxsize=None)
def embedder(name: str) -> Embedder:
    if name == "lexical":
        return LexicalEmbedder()
    backend = RemoteEmbedder(name) if name.startswith("text-embedding") else LocalEmbedder(name)
    return CachedEmbedder(backend)
