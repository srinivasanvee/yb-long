import os

from dotenv import load_dotenv

load_dotenv()


class Config:
    OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
    ANTHROPIC_API_KEY: str = os.environ["ANTHROPIC_API_KEY"]
    GEMINI_API_KEY: str = os.environ["GEMINI_API_KEY"]
    FISH_AUDIO_API_KEY: str = os.getenv("FISH_AUDIO_API_KEY", "")  # for fish_speech model
    HUGGINGFACE_TOKEN: str = os.getenv("HUGGINGFACE_TOKEN", "")
    AUDIO_MODEL: str = os.getenv("AUDIO_MODEL", "fish_speech")
    LANGUAGE: str = os.getenv("LANGUAGE", "en")
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "./output")
    VIDEO_RESOLUTION: tuple[int, int] = tuple(
        int(x) for x in os.getenv("VIDEO_RESOLUTION", "1920x1080").split("x")
    )
    MAX_SCRIPT_WORDS: int = int(os.getenv("MAX_SCRIPT_WORDS", "500"))


config = Config()
