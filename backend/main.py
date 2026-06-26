import io
import json
import torch
import numpy as np
import logging
import datetime
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
import asyncio
import traceback
import yaml

from backend.preprocessor import Preprocessor
from backend.inference import InferenceEngine, InferenceException

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Embryogen-Backend")

# ── Load Configuration ─────────────────────────────────────────────────────
try:
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
except Exception as e:
    logger.error(f"Failed to load config.yaml: {e}")
    config = {}

# ── Paths from Config ──────────────────────────────────────────────────────
RESULTS_LOG = Path(config.get("backend", {}).get("results_log", "D:/mnt/d/embryogen4d/results.jsonl"))
WEIGHTS_PATH = config.get("backend", {}).get("weights_path", "D:/mnt/d/embryogen4d/models/checkpoints/best_model.pth")

app = FastAPI(title="Embryogen Vision Mamba 4D Inference API")

# ── CORS ───────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ───────────────────────────────────────────────────────────
class State:
    engine: InferenceEngine = None
    preprocessor: Preprocessor = None
    prev_plane_4_cache: Optional[np.ndarray] = None
    frame_counter: int = 0
    gpu_semaphore: asyncio.Semaphore = None

    @classmethod
    def reset(cls):
        cls.prev_plane_4_cache = None
        cls.frame_counter = 0
        logger.info("Backend session reset: Cache and counters cleared.")

@app.on_event("startup")
async def startup_event():
    logger.info(f"Initializing preprocessor and inference engine with weights from {WEIGHTS_PATH}...")
    State.engine = InferenceEngine(weights_path=WEIGHTS_PATH)
    State.preprocessor = Preprocessor()
    State.gpu_semaphore = asyncio.Semaphore(1)
    RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        logger.info(f"Startup VRAM allocated: {allocated:.2f} MB")

def log_vram_usage(prefix: str):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        logger.info(f"{prefix} - VRAM Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")

# ── Async JSONL Audit Logger ───────────────────────────────────────────────
async def _append_result_to_log(frame_index: int, result: dict):
    """
    Non-blocking background task: appends one inference result as a JSON line.
    Ensures no data loss even if the browser refreshes mid-session.
    """
    try:
        entry = {
            "frame": frame_index,
            "ts": datetime.datetime.utcnow().isoformat(),
            "stage": result.get("stage"),
            "confidence": result.get("confidence"),
            "optical_flow_magnitude": result.get("optical_flow_magnitude", 0.0),
            "all_probabilities": result.get("all_probabilities", {}),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        # Run blocking file I/O in a thread pool to not block the event loop
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _sync_append, line)
    except Exception as e:
        logger.warning(f"JSONL log write failed for frame {frame_index}: {e}")

def _sync_append(line: str):
    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        f.write(line)

# ── GET /api/v1/results — Stream audit log back to frontend ───────────────
@app.get("/api/v1/results")
async def get_results():
    """
    Streams the full JSONL audit log. Useful for replay and audit.
    """
    if not RESULTS_LOG.exists():
        return JSONResponse(content={"entries": []})
    
    def iter_log():
        with open(RESULTS_LOG, "r", encoding="utf-8") as f:
            for line in f:
                yield line
    
    return StreamingResponse(iter_log(), media_type="application/x-ndjson")


# ── POST /api/v1/reset ─────────────────────────────────────────────────────
@app.post("/api/v1/reset")
async def reset_session():
    """
    Resets the temporal cache and frame counter. 
    Should be called at the start of a new session to ensure isolation.
    """
    State.reset()
    return JSONResponse(content={"status": "ok", "message": "Cache and counters reset"})

# ── POST /api/v1/predict ───────────────────────────────────────────────────
@app.post("/api/v1/predict")
async def predict(
    files: List[UploadFile] = File(...),
    frame_index: int = Form(...)
):
    # Strict validation: require exactly 7 focal planes for 4D volumetric analysis (no padding fallback)
    if len(files) != 7:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected exactly 7 focal plane images, but received {len(files)}."
        )

    # Decode uploaded images
    images = []
    try:
        for file in files:
            contents = await file.read()
            img = Image.open(io.BytesIO(contents))
            images.append(img)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid Image Format: {str(e)}"
        )

    # Preprocessing
    try:
        tensor_9d, current_plane_4 = State.preprocessor.process(images, State.prev_plane_4_cache)
        State.prev_plane_4_cache = current_plane_4
        State.frame_counter += 1
    except Exception as e:
        logger.error(f"Preprocessing Failed: {str(e)}\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Preprocessing Failed: {str(e)}"
        )

    # GPU Inference
    async with State.gpu_semaphore:
        if State.frame_counter % 50 == 0:
            log_vram_usage(f"Before Frame {State.frame_counter}")

        try:
            result = State.engine.predict(tensor_9d)
        except InferenceException as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(e)
            )
        except Exception as e:
            logger.error(f"Inference Loop Failed: {str(e)}\n{traceback.format_exc()}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Unexpected inference error: {str(e)}"
            )

        if State.frame_counter % 50 == 0:
            log_vram_usage(f"After Frame {State.frame_counter}")

    # Background JSONL commit — fire and forget, never blocks response
    asyncio.create_task(_append_result_to_log(frame_index, result))

    return JSONResponse(content=result)
