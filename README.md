# yb-long — AI YouTube Video Generator

Generate complete YouTube-ready MP4 videos from a single topic prompt using a multi-agent AI pipeline.

---

## Architecture

```
Topic Prompt
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│                  OpenAI Agents SDK (gpt-4o)             │
│                                                         │
│  Phase 1: IdeaGenerator ──► 3 VideoIdea objects        │  gpt-5.4-nano
│               │                                         │
│  Phase 2: Judge ──────────► JudgeVerdict (winner)      │  gpt-5.4-nano
└─────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────┐
│  Anthropic SDK              │
│  Phase 3: ScriptWriter ─────┼──► VideoScript (narration)   claude-opus-4-6
└─────────────────────────────┘
     │
     ├─── Phase 4: HuggingFace VibeVoice-0.5B ──► narration.wav
     │
     ├─── Phase 5: Google Gemini ────────────────► background.png
     │
     └─── Phase 6: moviepy (libx264/aac) ────────► video_title.mp4
```

### Why 3 separate Agent instances?

Each phase (idea generation, judging, scripting) uses a completely independent `Agent` with its own `Runner.run()` call and a fresh context window. This is intentional:

- The **IdeaGenerator** generates 3 ideas without any pre-existing bias.
- The **Judge** evaluates all 3 ideas without knowing which one it "came up with" — eliminating anchoring bias that would occur if the same context generated and judged the ideas.
- The **ScriptWriter** focuses solely on turning the winner into a narration, with no distracting evaluation context.

### Data flow

A `PipelineState` dataclass flows through the orchestrator (`main.py`) as the single source of truth. Each phase reads from it and writes its output back. Pydantic models (`VideoIdea`, `JudgeVerdict`, `VideoScript`) are used as `output_type` on each `Agent`, so the SDK enforces the JSON schema — no manual parsing needed.

### Output structure

Each run creates a timestamped subdirectory:

```
output/
└── 20260329_143022_why_your_brain_lies/
    ├── why_your_brain_lies.mp4   ← final video, ready for YouTube
    ├── narration.wav              ← raw TTS audio
    ├── background.png             ← Gemini-generated image
    └── metadata.json              ← all 3 ideas, scores, winner reasoning
```

---

## How to Run

### Prerequisites

- Python 3.10+
- `ffmpeg` installed and on PATH (`brew install ffmpeg` on macOS)
- API keys for OpenAI and Google Gemini

### Setup

```bash
# Clone / enter repo
cd yb-long

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
# Note: torch download is ~2GB with CUDA, ~500MB CPU-only
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and set OPENAI_API_KEY and GEMINI_API_KEY
```

### Run

```bash
python main.py "the psychology of why people procrastinate"
```

The first run will download the HuggingFace VibeVoice model (~500MB, cached after first run).

### Example output

```
[14:30:22] [main] INFO: Pipeline starting | topic: 'the psychology of why people procrastinate'
[14:30:22] [main] INFO: Phase 1/6 — Generating video ideas
[14:30:24] [main] INFO:   Idea 1: The Procrastination Paradox
[14:30:24] [main] INFO:   Idea 2: Your Brain on Deadlines
[14:30:24] [main] INFO:   Idea 3: Why Smart People Procrastinate Most
[14:30:24] [main] INFO: Phase 2/6 — Judging ideas
[14:30:26] [main] INFO:   Winner: 'Why Smart People Procrastinate Most'
[14:30:26] [main] INFO: Phase 3/6 — Writing script
[14:30:28] [main] INFO:   Script: 487 words
[14:30:28] [main] INFO: Phase 4/6 — Generating audio (VibeVoice TTS)
[14:33:15] [main] INFO: Phase 5/6 — Generating image (Gemini)
[14:33:18] [main] INFO: Phase 6/6 — Assembling video
[14:34:02] [main] INFO: Pipeline complete!

Success! Video ready at:
  ./output/20260329_143022_why_smart_people_procrastinate/why_smart_people_procrastinate.mp4
```

### Troubleshooting

| Problem | Fix |
|---------|-----|
| `VibeVoice` model fails to load | The fallback model `microsoft/speecht5_tts` is used automatically |
| Gemini image generation fails | A gradient fallback image with the title is generated automatically |
| `moviepy` import error | Ensure `moviepy==1.0.3` is installed (v2 changed import paths) |
| ffmpeg not found | Install with `brew install ffmpeg` or `apt install ffmpeg` |
| Video rejected by YouTube | Ensure `-pix_fmt yuv420p` is applied — it is hardcoded in `video_assembler.py` |

---

## Project Structure

```
yb-long/
├── main.py                    # CLI entry point + async pipeline orchestrator
├── config.py                  # Env var loading with validation
├── requirements.txt
├── .env.example
├── models/
│   └── schemas.py             # Pydantic + dataclass models for pipeline state
├── agents/
│   ├── idea_generator.py      # Phase 1: gpt-4o → 3 ideas
│   ├── judge_agent.py         # Phase 2: gpt-4o judge → winner
│   └── script_writer.py       # Phase 3: gpt-4o → narration script
├── media/
│   ├── audio_generator.py     # Phase 4: VibeVoice TTS → .wav
│   ├── image_generator.py     # Phase 5: Gemini → .png
│   └── video_assembler.py     # Phase 6: moviepy → .mp4
├── utils/
│   ├── file_manager.py        # Output dir management
│   └── logger.py              # Structured logging + @timed_phase decorator
└── output/                    # Generated artifacts (gitignored)
```
