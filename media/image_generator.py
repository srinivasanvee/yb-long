import io
import urllib.request

from PIL import Image, ImageDraw, ImageFont

from config import config
from models.schemas import JudgeVerdict
from utils.logger import get_logger, timed_phase

logger = get_logger("image_generator")


def _build_image_prompt(verdict: JudgeVerdict, language: str = "en") -> str:
    from utils.language import LANGUAGES
    idea = verdict.winning_idea
    lang_context = ""
    if language != "en":
        lang = LANGUAGES.get(language, {})
        lang_context = (
            f"Cultural context: this video is made for a {lang.get('name', language)}-speaking audience. "
            f"Reflect the culture and aesthetic sensibilities of {lang.get('name', language)} viewers. "
        )
    return (
        f"YouTube thumbnail for a video titled '{idea.title}'. "
        f"Topic: {idea.angle}. Target audience: {idea.target_audience}. "
        f"{lang_context}"
        "Style: ultra eye-catching, vibrant colors, high contrast, professional YouTube thumbnail. "
        "Bold dramatic composition that makes people WANT to click. "
        "Cinematic lighting, emotionally engaging, photorealistic. "
        "NO text, NO watermarks, NO logos. Widescreen 16:9 composition."
    )


def _gradient_fallback(title: str, output_path: str, width: int, height: int) -> None:
    logger.warning("Using gradient fallback image")
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    for y in range(height):
        r = int(20 + (y / height) * 60)
        g = int(20 + (y / height) * 40)
        b = int(80 + (y / height) * 100)
        for x in range(width):
            pixels[x, y] = (r, g, b)

    draw = ImageDraw.Draw(img)
    font_size = max(40, width // 30)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except (IOError, OSError):
        font = ImageFont.load_default()

    max_chars = width // (font_size // 2)
    lines: list[str] = []
    words = title.split()
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = f"{current} {word}".strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    line_height = font_size + 10
    y_start = (height - line_height * len(lines)) // 2
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (width - (bbox[2] - bbox[0])) // 2
        y = y_start + i * line_height
        draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0))
        draw.text((x, y), line, font=font, fill=(255, 255, 255))

    img.save(output_path, "PNG")


@timed_phase("Image Generation")
def generate_image(verdict: JudgeVerdict, output_path: str, language: str = "en") -> str:
    import openai

    width, height = config.VIDEO_RESOLUTION
    prompt = _build_image_prompt(verdict, language=language)

    try:
        client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
        logger.info("Requesting image from OpenAI DALL-E 3")

        response = client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1792x1024",   # closest 16:9 DALL-E 3 supports
            quality="hd",
            n=1,
        )

        image_url = response.data[0].url
        logger.info("Image generated, downloading...")

        with urllib.request.urlopen(image_url) as resp:
            image_bytes = resp.read()

        image = Image.open(io.BytesIO(image_bytes))
        image = image.resize((width, height), Image.LANCZOS)
        image.save(output_path, "PNG")
        logger.info(f"Image saved: {output_path}")

    except Exception as e:
        logger.warning(f"DALL-E 3 image generation failed: {e}")
        _gradient_fallback(verdict.winning_idea.title, output_path, width, height)
        logger.info(f"Fallback image saved: {output_path}")

    return output_path
