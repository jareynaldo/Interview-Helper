"""Run the full pipeline on a saved video without the UI.

Usage:  python scripts/analyze_file.py samples/my_answer.mp4
Prints scores, flags, and timings; also saves a JSON log in recordings/.
Useful for testing on the same clip again and again.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from session import Session  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/analyze_file.py <video file>")
    result = Session().analyze_answer(sys.argv[1])
    summary = {k: result[k] for k in ("scores", "overall", "feedback", "warnings", "explanation", "timings")}
    print(json.dumps(summary, indent=2))
