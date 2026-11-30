"""Stage 05 — eval model LoRA merged (E2) di test set identik E1 + nonword."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "pipeline" / "common" / "eval_whisper.py"
MERGED = "models/whisper-small.en-cleft-lora"

CONDS = [
    ["--condition", "e1", "--model", MERGED, "--tag", "lora"],
    ["--condition", "e1-nonword", "--model", MERGED, "--tag", "lora"],
]

for c in CONDS:
    r = subprocess.run([sys.executable, str(EVAL), *c], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)
