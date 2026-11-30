"""Package train/val processed audio + manifests into a zip for Colab (upload to Google Drive)."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "colab_bundle.zip"


def main():
    manifest = json.loads((ROOT / "reports" / "split_manifest.json").read_text(encoding="utf-8"))
    keep_splits = {"train", "val"}
    ids = []
    for split in keep_splits:
        for u in manifest["splits"][split]:
            if u["role"] in ("primary", "nonword"):
                ids.append((split, u["id"]))

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:  # wavs already compressed-ish; STORED is fast
        for split, uid in ids:
            wav = ROOT / "data" / "processed" / "cleft" / split / f"{uid}.wav"
            if wav.exists():
                z.write(wav, f"data/processed/cleft/{split}/{uid}.wav")
        for f in ["split_manifest.json", "quality_flags.json"]:
            z.write(ROOT / "reports" / f, f"reports/{f}")
        for f in ["pipeline/04_train/train_lora.py", "pipeline/04_train/merge_adapter.py",
                  "pipeline/common/normalization.py"]:
            z.write(ROOT / f, f)

    size_mb = OUT.stat().st_size / 1e6
    print(f"colab_bundle.zip: {len(ids)} wavs + manifests + scripts, {size_mb:.1f} MB")
    print("Colab usage:")
    print("  1. upload colab_bundle.zip to Google Drive, unzip in notebook:")
    print("     !unzip -q /content/drive/MyDrive/colab_bundle.zip -d /content/cleft")
    print("  2. !pip install peft jiwer librosa")
    print("  3. cd /content/cleft && python pipeline/04_train/train_lora.py --r 16 --epochs 6")
    print("  4. copy models/lora_cleft/adapter_best back to Drive, download to local models/lora_cleft/adapter_best")


if __name__ == "__main__":
    main()
