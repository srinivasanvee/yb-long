import argparse
import asyncio
import sys

from config import config
from pipeline_agents.idea_generator import generate_ideas
from pipeline_agents.judge_agent import judge_ideas
from pipeline_agents.script_writer import write_script
from media.audio_generator import AUDIO_MODELS, generate_audio
from media.image_generator import generate_image
from media.video_assembler import assemble_video
from models.schemas import PipelineState
from utils.file_manager import create_run_directory, save_metadata
from utils.logger import get_logger

logger = get_logger("main")


async def run_pipeline(topic: str, audio_model: str | None = None, language: str = "en") -> str:
    logger.info(f"Pipeline starting | topic: '{topic}' | language: {language}")
    state = PipelineState(topic=topic)

    # Phase 1: Generate 3 ideas
    logger.info("Phase 1/6 — Generating video ideas")
    state.ideas = await generate_ideas(topic, language=language)
    for i, idea in enumerate(state.ideas, 1):
        logger.info(f"  Idea {i}: {idea.title}")

    # Phase 2: Judge picks the best
    logger.info("Phase 2/6 — Judging ideas")
    state.verdict = await judge_ideas(state.ideas, language=language)
    logger.info(f"  Winner: '{state.verdict.winning_idea.title}'")
    logger.info(f"  Reasoning: {state.verdict.reasoning}")

    # Phase 3: Write narration script
    logger.info("Phase 3/6 — Writing script")
    state.script = await write_script(state.verdict.winning_idea, language=language)
    logger.info(f"  Script: {state.script.word_count} words")

    # Create per-run output directory
    paths = create_run_directory(config.OUTPUT_DIR, state.script.title)
    logger.info(f"  Output directory: {paths['run_dir']}")

    # Phase 4: Generate audio
    logger.info("Phase 4/6 — Generating audio")
    state.audio_path = generate_audio(state.script, paths["audio"], model=audio_model, language=language)

    # Phase 5: Generate background image
    logger.info("Phase 5/6 — Generating image (DALL-E 3)")
    state.image_path = generate_image(state.verdict, paths["image"], language=language)

    # Phase 6: Assemble video
    logger.info("Phase 6/6 — Assembling video")
    state.video_path = assemble_video(state.image_path, state.audio_path, paths["video"])

    # Save metadata
    save_metadata(
        paths,
        {
            "topic": state.topic,
            "language": language,
            "title": state.script.title,
            "ideas": [idea.model_dump() for idea in state.ideas],
            "winner_index": state.verdict.winner_index,
            "winner_reasoning": state.verdict.reasoning,
            "judge_scores": state.verdict.scores,
            "word_count": state.script.word_count,
            "script": state.script.narration,
            "audio_path": state.audio_path,
            "image_path": state.image_path,
            "video_path": state.video_path,
        },
    )

    logger.info(f"Pipeline complete! Video: {state.video_path}")
    return state.video_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a YouTube video from a topic using AI agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python main.py "the psychology of procrastination"\n'
            '  python main.py "why ancient Rome fell"\n'
        ),
    )
    parser.add_argument("topic", help="Topic or prompt for the video")
    parser.add_argument(
        "--audio-model",
        choices=AUDIO_MODELS,
        default=None,
        help=f"TTS model to use (default: fish_speech). Options: {', '.join(AUDIO_MODELS)}",
    )
    parser.add_argument(
        "--language",
        choices=["en", "ta"],
        default=None,
        help="Language for the video: en (English, default) | ta (Tamil / தமிழ்)",
    )
    args = parser.parse_args()

    language = args.language or config.LANGUAGE

    try:
        output = asyncio.run(run_pipeline(args.topic, audio_model=args.audio_model, language=language))
        print(f"\nSuccess! Video ready at:\n  {output}")
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
