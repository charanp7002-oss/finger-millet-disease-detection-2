"""
GenAI-Driven Finger Millet Disease Detection — Backend
======================================================

FastAPI application that:
  1. Accepts leaf image uploads at POST /api/v1/analyses
  2. Validates the image format, size, and integrity (Pillow)
  3. Uses Google Gemini vision to verify the image is Finger Millet
     (Eleusine coracana) — rejects all other plants and non-plant images
  4. Runs full disease diagnosis via Gemini and returns structured JSON

Environment variables
---------------------
  GEMINI_API_KEY   — (REQUIRED) Google AI API key for Gemini vision.
  HOST             — Bind address  (default 0.0.0.0)
  PORT             — Bind port     (default 8000)
  MAX_FILE_MB      — Max upload size in MB (default 10)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

# ────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
MAX_FILE_BYTES: int = int(os.getenv("MAX_FILE_MB", "10")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("millet-api")

# ────────────────────────────────────────────────────────────
# FastAPI app
# ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Finger Millet Disease Detection API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ────────────────────────────────────────────────────────────
# Startup check — warn loudly if API key is missing
# ────────────────────────────────────────────────────────────
@app.on_event("startup")
async def _check_api_key():
    if not GEMINI_API_KEY:
        logger.warning(
            "⚠️  GEMINI_API_KEY is NOT set! "
            "The /api/v1/analyses endpoint will return 503. "
            "Set the environment variable and restart."
        )
    else:
        logger.info("✅ GEMINI_API_KEY is configured — GenAI analysis enabled")


# ────────────────────────────────────────────────────────────
# Gemini-powered analysis
# ────────────────────────────────────────────────────────────
_GEMINI_PROMPT = """\
You are an expert agricultural plant pathologist who specialises in \
Finger Millet (Eleusine coracana, also known as Ragi).

Analyse the uploaded image and respond ONLY with a single valid JSON \
object (no markdown fences, no commentary) using the EXACT schema below:

{
  "is_plant": true | false,
  "is_finger_millet": true | false,
  "disease_label": "string — disease name, or 'Healthy'",
  "confidence": 0.0 – 1.0,
  "symptoms": "string — observed symptoms (2-3 sentences)",
  "precautions": "string — safety / preventive measures (2-3 sentences)",
  "recovery_plan": "string — detailed, actionable recovery plan (3-5 sentences)"
}

Identification rules — follow them STRICTLY:
1. If the image does NOT contain a plant at all (e.g. a person, animal, \
   object, landscape without vegetation), set is_plant = false and leave \
   all other fields as empty strings / 0.
2. If the image contains a plant but it is NOT Finger Millet, set \
   is_finger_millet = false. Also set disease_label, symptoms, \
   precautions, and recovery_plan to empty strings and confidence to 0. \
   Finger Millet is identified by:
   - Characteristic "fist-like" or "finger-like" panicle (ear-head) \
     with 4-7 curved spikes radiating from the tip.
   - Narrow, linear leaves (grass-type) with a prominent midrib.
   - Erect, tufted grass habit, typically 30-150 cm tall.
   - Do NOT confuse it with Foxtail Millet, Pearl Millet, Sorghum, \
     Rice, Maize, Wheat, Barley, or other cereals / grasses.
3. If the image IS Finger Millet and it appears healthy, set \
   disease_label = "Healthy" with confidence near 1.0.
4. If the image IS Finger Millet with disease symptoms, diagnose it. \
   Common diseases: Blast (Pyricularia grisea), Brown Spot \
   (Helminthosporium), Cercospora Leaf Spot, Rust, Smut, and Wilt.
5. Be precise, scientific, and actionable in every field."""


async def _analyse_with_gemini(image_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Send the leaf image to Gemini for species verification + disease diagnosis."""
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)

    # Encode image to base64 for the inline_data payload
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=[
            _GEMINI_PROMPT,
            {"inline_data": {"mime_type": mime_type, "data": b64_image}},
        ],
    )

    # Parse JSON from Gemini's response
    text = response.text.strip()
    # Strip markdown code fences if Gemini wraps them
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]
        text = text.strip()

    result: dict[str, Any] = json.loads(text)
    logger.info(
        "Gemini result — is_plant=%s, is_finger_millet=%s, disease=%s, conf=%.2f",
        result.get("is_plant"),
        result.get("is_finger_millet"),
        result.get("disease_label", ""),
        result.get("confidence", 0),
    )
    return result


# ────────────────────────────────────────────────────────────
# Image file validation (format, size, integrity)
# ────────────────────────────────────────────────────────────
def _validate_image(contents: bytes, filename: str) -> tuple[str, int, int]:
    """
    Validate that the uploaded bytes are a real image and return
    (mime_type, width, height).  Raises HTTPException on failure.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Please upload a JPG or PNG image.",
        )

    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File too large ({len(contents) / 1024 / 1024:.1f} MB). "
                f"Maximum allowed is {MAX_FILE_BYTES / 1024 / 1024:.0f} MB."
            ),
        )

    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()
        img = Image.open(io.BytesIO(contents))
        width, height = img.size
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image. Please upload a JPG or PNG photograph.",
        )

    mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
    return mime, width, height


# ────────────────────────────────────────────────────────────
# API Routes
# ────────────────────────────────────────────────────────────
@app.post("/api/v1/analyses")
async def analyse_crop(file: UploadFile = File(...)):
    """
    Accept a Finger Millet leaf photograph and return disease diagnosis.

    - Returns 200 with diagnosis data on success (verified Finger Millet).
    - Returns 400 if the image is not a plant or not Finger Millet.
    - Returns 503 if GEMINI_API_KEY is not configured.
    """
    # ── Guard: API key must be set ──
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "The AI analysis service is not configured. "
                "Please set the GEMINI_API_KEY environment variable and restart the server."
            ),
        )

    logger.info("Received upload: %s (%s)", file.filename, file.content_type)

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded. Please select a valid image.")

    mime_type, w, h = _validate_image(contents, file.filename or "unknown.jpg")
    logger.info("Image validated: %s, %dx%d, %.1f KB", mime_type, w, h, len(contents) / 1024)

    # ── Run Gemini analysis (species verification + diagnosis) ──
    try:
        result = await _analyse_with_gemini(contents, mime_type)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="The AI model returned an unparseable response. Please try again.",
        )
    except Exception as exc:
        logger.exception("Gemini API error")
        raise HTTPException(
            status_code=500,
            detail=f"AI analysis service error: {exc}",
        )

    # ── Reject non-plants ──
    if not result.get("is_plant", False):
        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded image does not appear to contain a plant. "
                "Please upload a clear photograph of a Finger Millet (Ragi) leaf or panicle."
            ),
        )

    # ── Reject non-Finger-Millet plants ──
    if not result.get("is_finger_millet", False):
        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded image contains a plant, but it is not Finger Millet "
                "(Eleusine coracana / Ragi). This tool only analyses Finger Millet crops. "
                "Please upload a photo of a Finger Millet leaf or ear-head."
            ),
        )

    # ── Build successful response ──
    data = {
        "disease_label": result["disease_label"],
        "confidence": result["confidence"],
        "symptoms": result["symptoms"],
        "precautions": result["precautions"],
        "recovery_plan": result["recovery_plan"],
    }

    logger.info("Diagnosis: %s (%.0f%%)", data["disease_label"], data["confidence"] * 100)
    return JSONResponse(content={"data": data})


# ────────────────────────────────────────────────────────────
# Health check
# ────────────────────────────────────────────────────────────
@app.get("/api/v1/health")
async def health():
    return {
        "status": "ok",
        "gemini_configured": bool(GEMINI_API_KEY),
    }


# ────────────────────────────────────────────────────────────
# Serve the frontend
# ────────────────────────────────────────────────────────────
@app.get("/")
async def serve_index():
    return FileResponse(BASE_DIR / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")


# ────────────────────────────────────────────────────────────
# Entrypoint
# ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))

    if GEMINI_API_KEY:
        logger.info("Starting server on %s:%d — ✅ Gemini GenAI enabled", host, port)
    else:
        logger.warning(
            "Starting server on %s:%d — ⚠️  GEMINI_API_KEY not set! "
            "Analysis requests will return 503. Set the env var and restart.",
            host, port,
        )

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info",
    )
