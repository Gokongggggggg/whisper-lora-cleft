"""Unified Whisper evaluator for all experiment conditions (b0, e1, e1-nonword, e2, e2-nonword)."""

import json
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers import pipeline as hf_pipeline

from .config import PROJECT_ROOT, generation_kwargs
from .data import collect_eval_items
from .normalization import norm_text

MODE_TO_CONDITION = {
    "b0": "b0",
    "e1": "e1",
    "e1-nonword": "e1-nonword",
    "e2": "e1",
    "e2-nonword": "e1-nonword",
}

MODE_TO_DEFAULT_TAG = {
    "b0": "small.en",
    "e1": "small.en",
    "e1-nonword": "small.en",
    "e2": "lora",
    "e2-nonword": "lora",
}


def wer_block(references, hypotheses):
    if not references:
        return None
    processed = jiwer.process_words(references, hypotheses)
    return {
        "wer": round(processed.wer * 100, 2),
        "utts": len(references),
        "words": processed.hits + processed.substitutions + processed.deletions,
        "S": processed.substitutions,
        "D": processed.deletions,
        "I": processed.insertions,
    }


def cer_block(references, hypotheses):
    if not references:
        return None
    processed = jiwer.process_characters(references, hypotheses)
    return {"cer": round(processed.cer * 100, 2)}


def resolve_model_path(config, mode, model_path_override=None):
    if model_path_override:
        return model_path_override
    if mode.startswith("e2"):
        return str(PROJECT_ROOT / config["paths"]["merged_model"])
    return config["base_model"]


def run_evaluation(config, mode, model_path=None, tag=None, output_path=None):
    condition = MODE_TO_CONDITION[mode]
    resolved_model = resolve_model_path(config, mode, model_path)
    resolved_tag = tag or MODE_TO_DEFAULT_TAG[mode]
    gen_kwargs = generation_kwargs(config)

    items = collect_eval_items(config, condition)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        resolved_model, torch_dtype=torch.float16
    ).to("cuda")
    processor = AutoProcessor.from_pretrained(resolved_model)
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch.float16,
        device=0,
    )

    total_audio_seconds = 0.0
    total_infer_seconds = 0.0
    results = []
    for item in items:
        wav_path = PROJECT_ROOT / item["wav"]
        info = sf.info(str(wav_path))
        total_audio_seconds += info.duration
        start_time = time.time()
        output = asr(str(wav_path), generate_kwargs=gen_kwargs)
        total_infer_seconds += time.time() - start_time
        hypothesis = output["text"] if isinstance(output, dict) else output
        result = dict(item)
        result["hyp_raw"] = hypothesis
        result["ref_n"] = norm_text(item["ref"])
        result["hyp_n"] = norm_text(hypothesis)
        results.append(result)

    clean_results = []
    flagged_results = []
    for result in results:
        if result.get("snr_flagged"):
            flagged_results.append(result)
        else:
            clean_results.append(result)

    all_references = []
    all_hypotheses = []
    for result in results:
        all_references.append(result["ref_n"])
        all_hypotheses.append(result["hyp_n"])
    clean_references = []
    clean_hypotheses = []
    for result in clean_results:
        clean_references.append(result["ref_n"])
        clean_hypotheses.append(result["hyp_n"])

    report = {
        "condition": condition,
        "mode": mode,
        "model": resolved_model,
        "tag": resolved_tag,
        "n_items": len(results),
        "wer_all": wer_block(all_references, all_hypotheses),
        "wer_primary": wer_block(clean_references, clean_hypotheses),
        "cer_primary": cer_block(clean_references, clean_hypotheses),
        "flagged_excluded": len(flagged_results),
        "rtf": round(total_infer_seconds / total_audio_seconds, 3)
        if total_audio_seconds
        else None,
        "audio_min": round(total_audio_seconds / 60, 2),
        "infer_sec": round(total_infer_seconds, 1),
        "per_speaker": {},
        "utterances": [],
    }
    for result in results:
        utterance_record = {}
        for key in ["id", "speaker", "ref_n", "hyp_n", "snr_flagged"]:
            if key in result:
                utterance_record[key] = result[key]
        report["utterances"].append(utterance_record)

    by_speaker = defaultdict(list)
    for result in clean_results:
        by_speaker[result["speaker"]].append(result)
    for speaker in sorted(by_speaker.keys()):
        speaker_results = by_speaker[speaker]
        speaker_references = []
        speaker_hypotheses = []
        for result in speaker_results:
            speaker_references.append(result["ref_n"])
            speaker_hypotheses.append(result["hyp_n"])
        report["per_speaker"][speaker] = wer_block(
            speaker_references, speaker_hypotheses
        )

    if flagged_results:
        flagged_references = []
        flagged_hypotheses = []
        for result in flagged_results:
            flagged_references.append(result["ref_n"])
            flagged_hypotheses.append(result["hyp_n"])
        report["wer_flagged_only"] = wer_block(flagged_references, flagged_hypotheses)

    if output_path is None:
        output_path = (
            PROJECT_ROOT
            / config["paths"]["reports_metrics"]
            / f"eval_{condition}_{resolved_tag}.json"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)

    print(f"mode={mode} condition={condition} model={resolved_tag}")
    print(
        f"  WER primary (excl {len(flagged_results)} flagged): {report['wer_primary']['wer']}%  "
        f"S={report['wer_primary']['S']} D={report['wer_primary']['D']} I={report['wer_primary']['I']}"
    )
    print(f"  WER all utts (sensitivity):              {report['wer_all']['wer']}%")
    cer_value = report["cer_primary"]["cer"] if report["cer_primary"] else "-"
    print(f"  CER primary: {cer_value}%   RTF: {report['rtf']}")
    for speaker in report["per_speaker"]:
        block = report["per_speaker"][speaker]
        print(f"  {speaker}: WER {block['wer']}% ({block['utts']} utts)")
    print(f"  saved -> {output_path}")
    return report
