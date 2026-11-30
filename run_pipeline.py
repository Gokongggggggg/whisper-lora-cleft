"""Pipeline orchestrator — semua stage M1..M4 dalam satu entry point.

Usage:
  python run_pipeline.py               # jalankan semua stage berurutan (skip yang output-nya udah ada)
  python run_pipeline.py --list        # lihat daftar stage
  python run_pipeline.py --from train  # mulai dari stage 'train' sampai akhir
  python run_pipeline.py --only eval_e2
  python run_pipeline.py --force       # jalankan ulang semua stage walau output udah ada

Stage order:
  data      -> inventory + split frozen + noise audit (M1)
  preprocess-> trim silence + B0 subset               (M1/M2 prep)
  eval_base -> B0 + E1 + E1-nonword pretrained         (M2)
  train     -> LoRA training + merge adapter           (M3)
  eval_e2   -> E2 + E2-nonword model LoRA              (M3)
  report    -> error analysis + FINAL_REPORT.md        (M4)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PY = sys.executable

STAGES = [
    ("data", [
        ["scripts/data_prep/inventory.py"],
        ["scripts/data_prep/make_split.py"],
        ["scripts/data_prep/noise_analysis.py"],
    ]),
    ("preprocess", [
        ["scripts/data_prep/preprocess.py"],
        ["scripts/data_prep/build_b0.py"],
    ]),
    ("eval_base", [
        ["scripts/eval/eval_whisper.py", "--condition", "b0", "--tag", "small.en"],
        ["scripts/eval/eval_whisper.py", "--condition", "e1", "--tag", "small.en"],
        ["scripts/eval/eval_whisper.py", "--condition", "e1-nonword", "--tag", "small.en"],
    ]),
    ("train", [
        ["scripts/train/train_lora.py", "--epochs", "6", "--r", "16", "--lr", "1e-4"],
        ["scripts/train/merge_adapter.py", "--out", "models/whisper-small.en-cleft-lora"],
    ]),
    ("eval_e2", [
        ["scripts/eval/eval_whisper.py", "--condition", "e1", "--model", "models/whisper-small.en-cleft-lora", "--tag", "lora"],
        ["scripts/eval/eval_whisper.py", "--condition", "e1-nonword", "--model", "models/whisper-small.en-cleft-lora", "--tag", "lora"],
    ]),
    ("report", [
        ["scripts/eval/error_analysis.py"],
        ["scripts/eval/make_final_report.py"],
    ]),
]

# stage dianggap selesai kalau semua marker file ini ada
DONE_MARKERS = {
    "data": ["reports/split_manifest.json", "reports/quality_flags.json", "reports/snr_audit.json"],
    "preprocess": ["reports/preprocess_log.json", "reports/b0_manifest.json"],
    "eval_base": ["reports/eval_b0_small.en.json", "reports/eval_e1_small.en.json",
                  "reports/eval_e1-nonword_small.en.json"],
    "train": ["models/lora_cleft/adapter_best/adapter_model.safetensors",
              "models/whisper-small.en-cleft-lora/model.safetensors"],
    "eval_e2": ["reports/eval_e1_lora.json", "reports/eval_e1-nonword_lora.json"],
    "report": ["reports/M4_error_analysis.md", "reports/FINAL_REPORT.md"],
}


def stage_done(name):
    return all((ROOT / p).exists() for p in DONE_MARKERS.get(name, []))


def run_stage(name, cmds):
    print(f"\n{'='*60}\nSTAGE: {name}\n{'='*60}")
    for cmd in cmds:
        print(f"\n$ python {' '.join(cmd)}")
        r = subprocess.run([PY, *cmd], cwd=ROOT)
        if r.returncode != 0:
            print(f"\n!! stage '{name}' GAGAL di: python {' '.join(cmd)} (exit {r.returncode})")
            sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STAGES])
    ap.add_argument("--only", choices=[s[0] for s in STAGES])
    ap.add_argument("--force", action="store_true", help="ignore done-markers, rerun everything")
    args = ap.parse_args()

    if args.list:
        for i, (name, cmds) in enumerate(STAGES, 1):
            mark = "done" if stage_done(name) else "pending"
            print(f"{i}. {name:<12} [{mark}]  ({len(cmds)} steps)")
        return

    names = [s[0] for s in STAGES]
    if args.only:
        selected = [args.only]
    elif args.start:
        selected = names[names.index(args.start):]
    else:
        selected = names

    for name, cmds in STAGES:
        if name not in selected:
            continue
        if not args.force and stage_done(name):
            print(f"[skip] stage '{name}' — semua output udah ada (pakai --force buat rerun)")
            continue
        run_stage(name, cmds)

    print("\nPIPELINE SELESAI. Hasil: reports/FINAL_REPORT.md")


if __name__ == "__main__":
    main()
