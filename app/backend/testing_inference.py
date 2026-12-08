from pathlib import Path
from inference import load_model, transcribe_audio

AUDIO_PATH = Path("data/processed/cleft/test/03F-Assessment-004B.wav")
def main():

    if not AUDIO_PATH.exists():
        print(f"Audio tidak ditemukan: {AUDIO_PATH}")
        return

    print("Initializing model...")
    load_model()

    print("\nStarting transcription...")

    result = transcribe_audio(AUDIO_PATH)

    print("\n========== TRANSCRIPTION ==========")
    print(result)
    print("===================================")

if __name__ == "__main__":
    main()
