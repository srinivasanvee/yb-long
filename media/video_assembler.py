from moviepy.editor import AudioFileClip, ImageClip

from utils.logger import get_logger, timed_phase

logger = get_logger("video_assembler")


@timed_phase("Video Assembly")
def assemble_video(image_path: str, audio_path: str, output_path: str) -> str:
    logger.info(f"Loading audio: {audio_path}")
    audio = AudioFileClip(audio_path)

    logger.info(f"Loading image: {image_path}")
    video = (
        ImageClip(image_path)
        .set_duration(audio.duration)
        .set_audio(audio)
        .set_fps(24)
    )

    logger.info(f"Encoding video → {output_path}")
    video.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        bitrate="5000k",
        audio_bitrate="192k",
        preset="slow",
        ffmpeg_params=["-pix_fmt", "yuv420p"],
        logger=None,
    )

    audio.close()
    video.close()

    logger.info(f"Video ready: {output_path}")
    return output_path
