from pathlib import Path
import asyncio
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from inference import load_model, transcribe_audio

app = FastAPI(title="Cleft Speech Recognition")
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

#lock inference (avoid 2 inference run paralel)
inference_lock = asyncio.Lock()

@app.on_event("startup")
async def startup_event():
    await run_in_threadpool(load_model)

@app.get("/health")
async def health():
    return {
        "status": "online",
        "message": "Cleft Speech Recognition backend is running"
    }

async def process_audio(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="File must (.WAV)"
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty"
        )

    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio size too big to be process"
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        async with inference_lock:
            result = await run_in_threadpool(
                transcribe_audio,
                temp_path
            )

        return result

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


#process full audio.
@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    try:
        result = await process_audio(file)
        return {
            "success": True,
            "transcription": result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(error)}"
        )


#process chunking audio.
@app.post("/transcribe/chunk")
async def transcribe_chunk(file: UploadFile = File(...)):
    try:
        result = await process_audio(file)

        return {
            "success": True,
            "transcription": result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Chunk transcription failed: {str(error)}"
        )

app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend"
)
