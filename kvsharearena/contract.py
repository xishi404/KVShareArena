"""BaseRepairMethod: the receiver-side method interface of KVShareArena.

A method subclasses BaseRepairMethod and registers itself with @register(name). The harness
calls it in a fixed order:
    setup(model_id, config)                          # load the model or engine once
    caches = [build_cache(src) for src in sources]   # encode each source separately; no question is passed
    answer(question, caches, config) -> AnswerResult # reuse the caches to answer and report cost telemetry
Quality (F1 and PGR) is always recomputed by the harness and scorer from AnswerResult.text;
methods do not report their own quality.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AnswerResult:
    """Output of one answer. Cost fields are self-reported telemetry, labeled as such on the leaderboard."""
    text: str
    recomputed_layer_tokens: int = 0        # payload layer-tokens recomputed at answer time (0 = no recomputation)
    dense_payload_layer_tokens: int = 0     # layer-tokens of a full payload prefill (denominator of the compute axis)
    kv_bytes: int = 0                       # payload KV bytes actually held at answer time (measured on the tensors)
    ttft_ms: Optional[float] = None         # time to first token (compared with dense prefill on the same backend)
    aux: dict = field(default_factory=dict)


class BaseRepairMethod(ABC):
    """Receiver-side repair method. Class attributes declare the supported tracks and the method class; instance methods implement the three-step interface."""
    name: str = "base"
    track: set = frozenset({"re"})          # "re" = Retrieved Evidence; "ar" = Agent Reports
    mechanism_class: int = 0                # 1-9, see the method classes on the leaderboard; 0 = undeclared
    provenance: str = "port"                # "official" | "port" | "reference"

    @abstractmethod
    def setup(self, model_id: str, config: dict) -> None:
        """Load the receiver model once. config["exam"] carries the frozen prompt scaffold (system prompt, format segments, max_new_tokens)."""

    @abstractmethod
    def build_cache(self, source_text: str) -> object:
        """Encode one source without the question. The return value is consumed only by this method's answer(); the harness does not interpret it."""

    @abstractmethod
    def answer(self, question: str, caches: list, config: dict) -> AnswerResult:
        """Answer the question by reusing the caches."""

    def teardown(self) -> None:
        pass


_REGISTRY: dict = {}


def register(name: str):
    def deco(cls):
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"method name already registered: {name}")
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def get_method(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"unknown method {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_methods():
    return sorted(_REGISTRY)
