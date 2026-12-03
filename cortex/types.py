"""
Domain entity models and immutable data contracts.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenChunk:
    text: str
    token_id: int | None = None
    logprob: float | None = None
    finish_reason: str | None = None
    latency_ms: float = 0.0


@dataclass
class SentenceChunk:
    text: str
    index: int
    is_terminal: bool = False
    phonemes: list[str] | None = None


@dataclass
class SalienceScore:
    overall: float
    emotional_valence: float
    lexical_novelty: float
    entity_density: float
    is_factual: bool
