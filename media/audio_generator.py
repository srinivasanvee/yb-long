import io
import re

import numpy as np
import soundfile as sf
from transformers import pipeline as hf_pipeline

from config import config
from models.schemas import VideoScript
from utils.logger import get_logger, timed_phase

logger = get_logger("audio_generator")

_SILENCE_DURATION = 0.3  # seconds between chunks
_MAX_CHUNK_WORDS = 200

AUDIO_MODELS = ("fish_speech", "mms", "vibevoice")

_FISH_SPEECH_MODEL = "fishaudio/fish-speech-1.5"


def _chunk_text(text: str, max_words: int = _MAX_CHUNK_WORDS) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current_words + word_count > max_words and current:
            chunks.append(" ".join(current))
            current = [sentence]
            current_words = word_count
        else:
            current.append(sentence)
            current_words += word_count

    if current:
        chunks.append(" ".join(current))

    return chunks


def _concat_wav_segments(segments: list[tuple[np.ndarray, int]], output_path: str) -> None:
    """Concatenate (audio_array, sample_rate) pairs with silence gaps and save."""
    if not segments:
        raise ValueError("No audio segments to concatenate")

    sample_rate = segments[0][1]
    silence = np.zeros(int(sample_rate * _SILENCE_DURATION))
    parts: list[np.ndarray] = []

    for i, (audio, _sr) in enumerate(segments):
        parts.append(audio)
        if i < len(segments) - 1:
            parts.append(silence)

    combined = np.concatenate(parts)
    sf.write(output_path, combined, sample_rate)


# ── Fish Speech v1.5 via Fish Audio cloud API ────────────────────────────────
# fishaudio/fish-speech-1.5 on HuggingFace uses a custom architecture with no
# HF inference endpoint. The Fish Audio cloud API (fish-audio-sdk) runs this
# exact model and is the only option short of a local 24GB GPU.

def _generate_fish_speech(narration: str, output_path: str, mms_fallback_model: str = "facebook/mms-tts-eng") -> None:
    from fish_audio_sdk import Session, TTSRequest

    api_key = config.FISH_AUDIO_API_KEY
    if not api_key:
        raise ValueError(
            "FISH_AUDIO_API_KEY is required for Fish Speech v1.5.\n"
            "fishaudio/fish-speech-1.5 uses a custom architecture that cannot run\n"
            "via HuggingFace's serverless inference. The Fish Audio cloud API runs\n"
            "this exact model. Get a free key at https://fish.audio\n"
            "Or switch models: --audio-model mms"
        )

    logger.info(f"Using Fish Speech v1.5 ({_FISH_SPEECH_MODEL}) via Fish Audio API")
    session = Session(api_key)

    chunks = _chunk_text(narration)
    logger.info(f"Generating audio in {len(chunks)} chunk(s)")

    segments: list[tuple[np.ndarray, int]] = []
    for i, chunk in enumerate(chunks):
        logger.info(f"  Chunk {i + 1}/{len(chunks)} ({len(chunk.split())} words)")
        try:
            audio_bytes = b"".join(session.tts(TTSRequest(text=chunk, format="wav")))
        except Exception as e:
            if "402" in str(e) or "Payment" in str(e):
                logger.warning(
                    f"Fish Audio API requires credits (402). "
                    f"Falling back to facebook/mms-tts-eng. "
                    f"Add credits at https://fish.audio"
                )
                _generate_mms(narration, output_path, mms_model=mms_fallback_model)
                return
            raise
        audio, sr = sf.read(io.BytesIO(audio_bytes))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        segments.append((audio, sr))

    _concat_wav_segments(segments, output_path)


# ── HuggingFace transformers-based models ────────────────────────────────────

def _generate_hf_transformers(narration: str, output_path: str, model_id: str) -> None:
    token = config.HUGGINGFACE_TOKEN or None
    logger.info(f"Loading HuggingFace TTS model: {model_id}")
    tts = hf_pipeline("text-to-speech", model=model_id, token=token)

    chunks = _chunk_text(narration)
    logger.info(f"Generating audio in {len(chunks)} chunk(s)")

    audio_segments: list[np.ndarray] = []
    sample_rate = 22050

    for i, chunk in enumerate(chunks):
        logger.info(f"  Chunk {i + 1}/{len(chunks)} ({len(chunk.split())} words)")
        result = tts(chunk)
        audio_data = np.array(result["audio"])
        sample_rate = result["sampling_rate"]

        if audio_data.ndim == 1:
            audio_data = audio_data[np.newaxis, :]

        audio_segments.append(audio_data)

        if i < len(chunks) - 1:
            silence_samples = int(sample_rate * _SILENCE_DURATION)
            audio_segments.append(np.zeros((audio_data.shape[0], silence_samples)))

    combined = np.concatenate(audio_segments, axis=-1)
    sf.write(output_path, combined.T, sample_rate)


def _generate_mms(narration: str, output_path: str, mms_model: str = "facebook/mms-tts-eng") -> None:
    """Generate audio using Facebook MMS via VitsModel (supports 1000+ languages)."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    logger.info(f"Loading MMS model: {mms_model}")
    tokenizer = AutoTokenizer.from_pretrained(mms_model)
    model = VitsModel.from_pretrained(mms_model)

    chunks = _chunk_text(narration)
    logger.info(f"Generating audio in {len(chunks)} chunk(s)")

    segments: list[tuple[np.ndarray, int]] = []
    for i, chunk in enumerate(chunks):
        logger.info(f"  Chunk {i + 1}/{len(chunks)} ({len(chunk.split())} words)")
        inputs = tokenizer(chunk, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform
        audio = waveform.squeeze().numpy()
        segments.append((audio, model.config.sampling_rate))

    _concat_wav_segments(segments, output_path)


def _generate_vibevoice(narration: str, output_path: str) -> None:
    _generate_hf_transformers(narration, output_path, "microsoft/VibeVoice-Realtime-0.5B")


# ── Dispatcher ───────────────────────────────────────────────────────────────

_GENERATORS = {
    "fish_speech": _generate_fish_speech,
    "mms": _generate_mms,
    "vibevoice": _generate_vibevoice,
}


@timed_phase("Audio Generation")
def generate_audio(
    script: VideoScript,
    output_path: str,
    model: str | None = None,
    language: str = "en",
) -> str:
    from utils.language import get_language_config

    lang = get_language_config(language)
    selected = (model or config.AUDIO_MODEL).lower()

    if selected not in _GENERATORS:
        raise ValueError(
            f"Unknown audio model '{selected}'. Choose from: {', '.join(AUDIO_MODELS)}"
        )

    # Fish Speech v1.5 does not support Tamil — auto-switch to MMS
    if selected == "fish_speech" and not lang["fish_speech_supported"]:
        logger.warning(
            f"Fish Speech v1.5 does not support {lang['name']}. "
            f"Auto-switching to MMS ({lang['mms_model']})."
        )
        selected = "mms"

    logger.info(f"Audio model: {selected} | language: {lang['name']}")

    if selected == "mms":
        _generate_mms(script.narration, output_path, mms_model=lang["mms_model"])
    elif selected == "fish_speech":
        _generate_fish_speech(script.narration, output_path, mms_fallback_model=lang["mms_model"])
    else:
        _GENERATORS[selected](script.narration, output_path)

    logger.info(f"Audio saved: {output_path}")
    return output_path
