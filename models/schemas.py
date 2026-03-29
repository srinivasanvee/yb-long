from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel


class VideoIdea(BaseModel):
    title: str
    hook: str
    angle: str
    target_audience: str
    estimated_duration: str


class IdeasOutput(BaseModel):
    ideas: list[VideoIdea]


class JudgeVerdict(BaseModel):
    winner_index: int
    winning_idea: VideoIdea
    reasoning: str
    scores: Any


class VideoScript(BaseModel):
    title: str
    narration: str
    word_count: int


@dataclass
class PipelineState:
    topic: str
    ideas: list[VideoIdea] = field(default_factory=list)
    verdict: Optional[JudgeVerdict] = None
    script: Optional[VideoScript] = None
    audio_path: Optional[str] = None
    image_path: Optional[str] = None
    video_path: Optional[str] = None
