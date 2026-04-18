# Reels Pipeline

Turn long-form video into short-form, vertical clips ready for Instagram Reels, TikTok, and YouTube Shorts -- fully automated from a single upload.

## Features

- **Silence & filler removal** -- detects silent gaps and filler words ("um", "uh", "like") and cuts them out automatically.
- **LLM clip selection** -- sends the cleaned transcript to Claude and receives ranked clip candidates scored by hook strength.
- **Face-tracked reframing** -- uses MediaPipe face detection to smoothly pan a 9:16 crop across the original landscape frame, keeping the speaker centred.
- **Word-by-word captions** -- renders animated caption overlays with per-word highlight timing, burned directly into the output video.

## Prerequisites

| Dependency | Version | Notes |
|------------|---------|-------|
| Python | 3.9+ | Backend runtime |
| Node.js | 20+ | Frontend dev server |
| FFmpeg | 6+ | Must include the `overlay` filter (`ffmpeg -filters \| grep overlay`) |
| Anthropic API key | -- | Required for LLM clip selection |

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-org/video-editor.git
cd video-editor

# 2. Install the backend (editable mode with dev extras)
make install

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set REELS_ANTHROPIC_API_KEY

# 4a. Run the CLI
cd backend
reels-cli process my_video.mp4 --out ./clips/

# 4b. Or start the web UI
make dev
# Backend → http://localhost:8000
# Frontend → http://localhost:3000
```

## CLI Usage

The `reels-cli` command is installed as a console script by `pip install -e .`.

```bash
# Process a video, output up to 5 clips into ./clips/
reels-cli process input.mp4 --out ./clips/

# Limit to 3 clips
reels-cli process input.mp4 --out ./clips/ --max-clips 3
```

## API Endpoints

The backend exposes a REST API via FastAPI. Start it with `make serve` (runs on port 8000 by default).

### Health

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns `{ status, version }` |

### Jobs

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/jobs` | Upload a video file (multipart) to create a new pipeline job. Returns the job immediately; processing runs in the background. |
| `GET` | `/jobs` | List all jobs, newest first. |
| `GET` | `/jobs/{job_id}` | Get the current state of a single job (status, progress, clips). |

### Clips

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/jobs/{job_id}/clips/{index}/download` | Download a finished clip as an attachment. |
| `GET` | `/jobs/{job_id}/clips/{index}/preview` | Stream a finished clip inline for browser playback. |

### Job status lifecycle

```
pending → probing → transcribing → building_edl → selecting_clips → processing_clips → done
                                                                                      ↘ failed
```

### Example: upload and poll

```bash
# Upload
curl -X POST http://localhost:8000/jobs \
  -F "file=@my_video.mp4" | jq .

# Poll until done
curl http://localhost:8000/jobs/<job_id> | jq .

# Download clip 0
curl -OJ http://localhost:8000/jobs/<job_id>/clips/0/download
```

## Architecture

```
                         ┌─────────────┐
                         │  Next.js UI │  (port 3000)
                         └──────┬──────┘
                                │ REST
                         ┌──────▼──────┐
                         │  FastAPI    │  (port 8000)
                         │  api/       │
                         └──────┬──────┘
                                │
             ┌──────────────────▼──────────────────┐
             │        reels_pipeline/pipeline/      │
             │                                      │
             │  probe ─► transcribe ─► build_edl    │
             │                             │        │
             │                      select_clips    │
             │                     (Claude LLM)     │
             │                             │        │
             │               ┌─────────────┼────┐   │
             │               ▼             ▼    │   │
             │         face_track      captions │   │
             │               │             │    │   │
             │               ▼             ▼    │   │
             │            reframe    caption_   │   │
             │               │       render/    │   │
             │               └──────┬──────┘    │   │
             │                      ▼           │   │
             │                   export         │   │
             │                (FFmpeg)          │   │
             └──────────────────────────────────┘
                                │
                         ┌──────▼──────┐
                         │  ~/.reels-  │
                         │  pipeline/  │
                         │  jobs/      │
                         └─────────────┘
```

**Data flow:**

1. **Probe** -- extract video metadata (resolution, FPS, duration, codecs) via `ffprobe`.
2. **Transcribe** -- run `faster-whisper` to produce word-level timestamps.
3. **Build EDL** -- detect silences and filler words; produce a keep/cut edit decision list.
4. **Select clips** -- send the transcript to Claude, receive ranked clip candidates with hook scores.
5. **Face track** -- sample face positions across each clip using MediaPipe.
6. **Reframe** -- compute a smooth 9:16 crop trajectory from face detections (EMA smoothing).
7. **Captions** -- group transcript words and render per-frame PNG caption overlays.
8. **Export** -- FFmpeg composites the cropped video, audio, and caption overlay into the final MP4.

## Project Structure

```
video-editor/
├── backend/
│   ├── api/                 # FastAPI application
│   │   ├── app.py           # App factory
│   │   ├── deps.py          # Dependency injection
│   │   ├── schemas.py       # Request/response models
│   │   ├── worker.py        # Background job runner
│   │   └── routes/
│   │       ├── health.py
│   │       ├── jobs.py
│   │       └── preview.py
│   ├── reels_pipeline/      # Core pipeline library
│   │   ├── config.py        # Pydantic Settings (env-driven)
│   │   ├── models.py        # Shared data models
│   │   ├── caption_render/  # PNG frame renderer
│   │   ├── ffmpeg/          # FFmpeg wrapper utilities
│   │   ├── pipeline/        # Pipeline stages
│   │   │   ├── probe.py
│   │   │   ├── transcribe.py
│   │   │   ├── edl.py
│   │   │   ├── clip_select.py
│   │   │   ├── face_track.py
│   │   │   ├── reframe.py
│   │   │   ├── captions.py
│   │   │   └── export.py
│   │   └── utils/
│   ├── tests/
│   └── pyproject.toml
├── frontend/                # Next.js 15 + React 19 + Tailwind
│   ├── src/
│   ├── package.json
│   └── ...
├── .env.example
├── Makefile
└── README.md
```

## Development

```bash
# Install with dev extras
make install

# Run the test suite
make test

# Lint and auto-format
make lint
make format

# Start both servers for local development
make dev

# Clean build artefacts
make clean
```

## Configuration

All settings live in `reels_pipeline/config.py` and are driven by environment variables with the `REELS_` prefix. See `.env.example` for the full list. Pydantic Settings also reads from a `.env` file in the working directory automatically.

## License

MIT
