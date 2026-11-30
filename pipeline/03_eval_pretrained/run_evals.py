"""Stage 03 — eval Whisper pretrained (B0 clean baseline + E1 cleft + E1-nonword)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "pipeline" / "common" / "eval_whisper.py"

CONDS = [
    ["--condition", "b0", "--tag", "small.en"],
    ["--condition", "e1", "--tag", "small.en"],
    ["--condition", "e1-nonword", "--tag", "small.en"],
]

for c in CONDS:
    r = subprocess.run([sys.executable, str(EVAL), *c], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)
