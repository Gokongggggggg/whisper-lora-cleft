"""Evaluate a Whisper model on one condition. Usage:
  python pipeline/common/eval_whisper.py --condition {b0,e1,e1-nonword} [--model openai/whisper-small.en] [--tag small.en]
Conditions:
  b0          LibriSpeech test-clean subset (clean baseline)
  e1          cleft frozen test split, primary A+C utts (SNR-flagged utts reported separately)
  e1-nonword  cleft frozen test split, nonword B utts
Identical preprocessing + normalization across all conditions/models.
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from normalization import norm_text

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import jiwer

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

# anti-hallucination decoding, identical for all conditions/models
GEN_KWARGS = {"no_repeat_ngram_size": 3, "repetition_penalty": 1.2, "max_new_tokens": 80}


def load_items(condition):
    if condition == "b0":
        man = json.loads((REPORTS / "b0_manifest.json").read_text(encoding="utf-8"))
        return [{"id": m["id"], "speaker": m["speaker"], "ref": m["prompt"], "wav": m["wav"]} for m in man]
    manifest = json.loads((REPORTS / "split_manifest.json").read_text(encoding="utf-8"))
    flags = json.loads((REPORTS / "quality_flags.json").read_text(encoding="utf-8"))
    flagged = {f["id"] for f in flags["flagged_ids"]}
    role = "nonword" if condition == "e1-nonword" else "primary"
    items = []
    for u in manifest["splits"]["test"]:
        if u["role"] != role:
            continue
        wav = REPORTS.parent / "data" / "processed" / "cleft" / "test" / f"{u['id']}.wav"
        items.append({"id": u["id"], "speaker": u["speaker"], "ref": u["prompt"],
                      "wav": str(wav.relative_to(ROOT)).replace("\\", "/"),
                      "snr_flagged": u["id"] in flagged})
    return items


def wer_block(refs, hyps):
    if not refs:
        return None
    proc = jiwer.process_words(refs, hyps)
    return {
        "wer": round(proc.wer * 100, 2), "utts": len(refs),
        "words": proc.hits + proc.substitutions + proc.deletions,
        "S": proc.substitutions, "D": proc.deletions, "I": proc.insertions,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["b0", "e1", "e1-nonword"])
    ap.add_argument("--model", default="openai/whisper-small.en")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or Path(args.model).name

    items = load_items(args.condition)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda")
    proc = AutoProcessor.from_pretrained(args.model)
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                   feature_extractor=proc.feature_extractor, torch_dtype=torch.float16, device=0)

    audio_sec, infer_sec = 0.0, 0.0
    results = []
    for it in items:
        wav_path = ROOT / it["wav"]
        import soundfile as sf
        info = sf.info(str(wav_path))
        audio_sec += info.duration
        t0 = time.time()
        out = asr(str(wav_path), generate_kwargs=GEN_KWARGS)
        infer_sec += time.time() - t0
        hyp = out["text"] if isinstance(out, dict) else out
        results.append({**it, "hyp_raw": hyp,
                        "ref_n": norm_text(it["ref"]), "hyp_n": norm_text(hyp)})

    # primary = non-flagged; sensitivity = all
    clean = [r for r in results if not r.get("snr_flagged")]
    flagged = [r for r in results if r.get("snr_flagged")]

    report = {
        "condition": args.condition, "model": args.model, "tag": tag,
        "n_items": len(results),
        "wer_all": wer_block([r["ref_n"] for r in results], [r["hyp_n"] for r in results]),
        "wer_primary": wer_block([r["ref_n"] for r in clean], [r["hyp_n"] for r in clean]),
        "cer_primary": (lambda p: {"cer": round(p.cer * 100, 2)})(
            jiwer.process_characters([r["ref_n"] for r in clean], [r["hyp_n"] for r in clean])) if clean else None,
        "flagged_excluded": len(flagged),
        "rtf": round(infer_sec / audio_sec, 3) if audio_sec else None,
        "audio_min": round(audio_sec / 60, 2), "infer_sec": round(infer_sec, 1),
        "per_speaker": {},
        "utterances": [{k: r[k] for k in ["id", "speaker", "ref_n", "hyp_n", "snr_flagged"] if k in r} for r in results],
    }
    by_spk = defaultdict(list)
    for r in clean:
        by_spk[r["speaker"]].append(r)
    for spk, rs in sorted(by_spk.items()):
        report["per_speaker"][spk] = wer_block([r["ref_n"] for r in rs], [r["hyp_n"] for r in rs])
    if flagged:
        report["wer_flagged_only"] = wer_block([r["ref_n"] for r in flagged], [r["hyp_n"] for r in flagged])

    out_path = REPORTS / f"eval_{args.condition}_{tag}.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"condition={args.condition} model={tag}")
    print(f"  WER primary (excl {len(flagged)} flagged): {report['wer_primary']['wer']}%  "
          f"S={report['wer_primary']['S']} D={report['wer_primary']['D']} I={report['wer_primary']['I']}")
    print(f"  WER all utts (sensitivity):              {report['wer_all']['wer']}%")
    print(f"  CER primary: {report['cer_primary']['cer'] if report['cer_primary'] else '-'}%   RTF: {report['rtf']}")
    for spk, w in report["per_speaker"].items():
        print(f"  {spk}: WER {w['wer']}% ({w['utts']} utts)")
    print(f"  saved -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
