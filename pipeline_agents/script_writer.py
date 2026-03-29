import json
import re

import anthropic

from config import config
from models.schemas import VideoIdea, VideoScript
from utils.logger import get_logger

logger = get_logger("script_writer")

_MODEL = "claude-opus-4-6"
_MARKDOWN_RE = re.compile(r"[#*`]|(?<!\w)-(?!\w)")

_SYSTEM_PROMPT = (
    "You are a YouTube scriptwriter. "
    "Write in natural, conversational spoken language only. "
    "Absolutely no markdown, no bullet points, no headers, no stage directions. "
    "Structure: compelling hook (first 30 seconds) → 3-4 main points → "
    "clear call-to-action outro asking viewers to like and subscribe. "
    "Target approximately {max_words} words. "
    "{language_directive}"
    "Respond with a JSON object with exactly these fields: "
    '{"title": "<video title>", "narration": "<full spoken narration>", "word_count": <integer>}'
)


async def write_script(idea: VideoIdea, language: str = "en") -> VideoScript:
    from utils.language import language_instruction
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    system = (
        _SYSTEM_PROMPT
        .replace("{max_words}", str(config.MAX_SCRIPT_WORDS))
        .replace("{language_directive}", language_instruction(language) + " ")
    )

    message = client.messages.create(
        model=_MODEL,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": idea.model_dump_json()}],
    )

    raw = message.content[0].text.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()

    data = json.loads(raw)
    narration = _MARKDOWN_RE.sub("", data["narration"]).strip()

    return VideoScript(
        title=data["title"],
        narration=narration,
        word_count=len(narration.split()),
    )


if __name__ == "__main__":
    import asyncio

    idea = VideoIdea(
        title="Why Your Brain Lies to You Every Day",
        hook="Every decision you think is rational is actually driven by hidden biases.",
        angle="Cognitive science meets everyday life",
        target_audience="Curious adults 25-45",
        estimated_duration="10-12 minutes",
    )

    script = asyncio.run(write_script(idea))
    print(f"Title: {script.title}")
    print(f"Words: {script.word_count}")
    print(f"\nNarration preview:\n{script.narration[:300]}...")
