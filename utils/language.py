LANGUAGES: dict[str, dict] = {
    "en": {
        "name": "English",
        "native": "English",
        "mms_model": "facebook/mms-tts-eng",
        "fish_speech_supported": True,
    },
    "ta": {
        "name": "Tamil",
        "native": "தமிழ்",
        "mms_model": "facebook/mms-tts-tam",
        "fish_speech_supported": False,  # Fish Speech v1.5 does not support Tamil
    },
}


def language_instruction(language: str) -> str:
    """Return a language directive string to inject into agent prompts."""
    if language == "en":
        return ""
    lang = LANGUAGES.get(language)
    if not lang:
        return ""
    return (
        f"IMPORTANT: Generate ALL content entirely in {lang['name']} ({lang['native']}). "
        f"Every field — title, hook, angle, narration — must be written in {lang['name']} script only."
    )


def get_language_config(language: str) -> dict:
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'. Supported: {', '.join(LANGUAGES)}")
    return LANGUAGES[language]
