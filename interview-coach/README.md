# Multimedia Interview Coach (CIS4930, Group 19)

An expert system that watches and listens to a mock interview answer, measures delivery and content, and applies rules from our domain experts to give scores and feedback.

**Team:** Jose Reynaldo (lead), Koey Wong, Gregory Myers, Sebastian Jurado, Matthew Lewis

## Setup

You need **Python 3.10+** and **FFmpeg** (`brew install ffmpeg` on Mac, `winget install ffmpeg` on Windows).

```bash
git clone https://github.com/jareynaldo/Interview-Helper.git
cd interview-coach
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then paste the Deepgram key into .env
python main.py                   # open the link it prints
```

The MediaPipe model files download into `models/` automatically the first time you analyze a video.

## How it works

```
Gradio webcam recording
  -> Recorder: save video, FFmpeg extracts audio (WAV)
  -> AudioAnalyzer (librosa)         -> pitch_std_hz, low_volume_pct, mean_volume_db
  -> TranscriptMaker (Deepgram) -> TranscriptAnalyzer
                                     -> speaking_rate_wpm, fillers_per_min, start_delay_s, star_complete
  -> VideoAnalyzer (MediaPipe)       -> face_visible_pct, eye_contact_pct, frown_pct, fidget_pct
  -> all results become Facts in WorkingMemory
  -> InferenceEngine: quality rules first, then forward chaining over engine/rules.json
  -> Scorer: category scores + tips -> shown in the UI and saved to recordings/*.json
```

If a medium fails (no API key, face not visible, mic too quiet), its rules are skipped and the UI shows a warning instead of a wrong score.

## Repo map and owners

| Path | What it is | Owner |
| --- | --- | --- |
| `core/fact.py`, `core/analyzer.py` | Shared core: `Fact`, `WorkingMemory`, `Analyzer` base class | Jose |
| `recording/recorder.py` | Save answer, split audio with FFmpeg | Jose |
| `analyzers/video_analyzer.py` | Eye contact, frowning, fidgeting (MediaPipe) | Jose, Gregory |
| `ui/interview_ui.py`, `main.py` | Gradio UI | Koey |
| `engine/rules.json`, `engine/rule.py`, `engine/inference_engine.py` | Knowledge base + forward-chaining engine | Sebastian |
| `analyzers/audio_analyzer.py` | Pitch and volume (librosa) | Sebastian |
| `transcript/transcript_maker.py`, `analyzers/transcript_analyzer.py` | Deepgram transcript, speaking rate, fillers, STAR | Matthew |
| `scoring/scorer.py` | Category scores and feedback | Koey |
| `session.py` | Host module: runs the pipeline | Jose |

## Changing a rule

Edit `engine/rules.json` only. Example: to make "too fast" trigger at 170 wpm, change `"value": 160` in rule R1. No code changes needed.

## Testing

```bash
python -m unittest discover tests            # rule/engine tests, no webcam or API key needed
python scripts/analyze_file.py samples/x.mp4 # run the full pipeline on a saved video
```

Every analyzed answer is saved to `recordings/answer_<time>.json` with all facts, fired rules, and timings. Use these for the report's testing section.

## Workflow

1. `git checkout -b <your-name>/<feature>`
2. Commit small changes, then `git push` and open a pull request into `main`.
3. Run `python -m unittest discover tests` before opening the PR.
4. Never commit `.env` or recordings.
