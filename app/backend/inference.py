from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import yaml
from transformers import (AutoModelForSpeechSeq2Seq,AutoProcessor)
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "whisper-small.en-cleft-lora"
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

SAMPLE_RATE = CONFIG["preprocessing"]["sample_rate"]

GENERATION_CONFIG = {
    "no_repeat_ngram_size": CONFIG["generation"]["no_repeat_ngram_size"],
    "repetition_penalty": CONFIG["generation"]["repetition_penalty"],
    "max_new_tokens": CONFIG["generation"]["max_new_tokens"],
}

model = None
processor = None
device = None

def load_model():
    global model, processor, device
    if model is not None:
        return
    print("Loading Whisper Cleft model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (torch.float16 if device.type == "cuda" else torch.float32)

    print(f"Device: {device}")
    print(f"Data type: {dtype}")

    processor = AutoProcessor.from_pretrained(str(MODEL_DIR),local_files_only=True)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True
    )

    model.to(device)
    model.eval()

    print("Whisper model loaded")

#AUDIO PREPROCESSING
def prepare_audio(audio_path):
    audio, sample_rate = sf.read(str(audio_path),dtype="float32")
    #convert stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    #resample to 16 kHz
    if sample_rate != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE
        )
    return np.asarray(audio, dtype=np.float32)

#speech transcript
@torch.inference_mode()
def transcribe_audio(audio_path):
    if model is None:
        load_model()
    audio = prepare_audio(audio_path)
    inputs = processor.feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )
    input_features = inputs.input_features.to(
        device=device,
        dtype=next(model.parameters()).dtype
    )

    start_time = time.perf_counter()
    
    generated_ids = model.generate(
        input_features,
        **GENERATION_CONFIG
    )
    inference_time = time.perf_counter() - start_time
    print(f"Inference time: {inference_time:.2f} seconds")

    transcription = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]
    return transcription.strip()
