from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from inference import (
    decide_open_from_counts,
    has_positive_detection,
    image_from_bytes,
    image_from_url,
    predict_image,
    render_annotated_image,
    resolve_weights_path,
    route_from_counts,
)


app = FastAPI(
    title="OVOSHI Detector API",
    description="YOLO API for potato and carrot detection, ready for Hugging Face Docker Spaces.",
    version="1.0.0",
)


class ImageUrlPayload(BaseModel):
    image_url: str = Field(..., description="Public image URL.")


@dataclass(slots=True)
class LastResultState:
    result: str = "NO"
    updated_at: float = 0.0
    expires_at: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)
    top_label: str | None = None
    top_confidence: float | None = None


_last_result_lock = asyncio.Lock()
_last_result = LastResultState()


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


def _predict_from_image_bytes(image_bytes: bytes, conf: float, iou: float, imgsz: int) -> dict:
    try:
        image = image_from_bytes(image_bytes)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    return predict_image(image=image, conf=conf, iou=iou, imgsz=imgsz)


def _annotate_from_image_bytes(image_bytes: bytes, conf: float, iou: float, imgsz: int) -> bytes:
    try:
        image = image_from_bytes(image_bytes)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    return render_annotated_image(image=image, conf=conf, iou=iou, imgsz=imgsz)


@app.get("/")
def root() -> dict:
    return {
        "service": "OVOSHI Detector API",
        "status": "ok",
        "docs_url": "/docs",
        "endpoints": [
            "/health",
            "/upload-image",
            "/check-result",
            "/ping",
            "/predict-binary",
            "/predict-file",
            "/predict-url",
            "/annotate-binary",
            "/decision-binary",
            "/decision-file",
            "/predict",
        ],
    }


@app.get("/health")
def health() -> dict:
    try:
        weights = str(resolve_weights_path())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status": "ok",
        "weights": weights,
    }


@app.post("/predict-binary")
async def predict_binary(
    request: Request,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
) -> dict:
    image_bytes = await request.body()
    if not image_bytes:
        raise _bad_request("Request body is empty.")
    return _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)


@app.post("/predict-file")
async def predict_file(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise _bad_request("Uploaded file is empty.")
    return _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)


@app.post("/predict-url")
def predict_url(
    payload: ImageUrlPayload,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
) -> dict:
    try:
        image = image_from_url(payload.image_url)
    except Exception as exc:
        raise _bad_request(f"Could not download image from URL: {exc}") from exc
    return predict_image(image=image, conf=conf, iou=iou, imgsz=imgsz)


@app.post("/annotate-binary")
async def annotate_binary(
    request: Request,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
) -> Response:
    image_bytes = await request.body()
    if not image_bytes:
        raise _bad_request("Request body is empty.")
    annotated = _annotate_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)
    return Response(content=annotated, media_type="image/jpeg")


def _decision_from_prediction(prediction: dict, require: str, open_seconds: int) -> dict:
    open_lid, reason = decide_open_from_counts(prediction.get("counts"), require=require)
    route = route_from_counts(prediction.get("counts"))
    top = prediction.get("top_detection") or {}
    top_label = top.get("label")
    top_confidence = top.get("confidence")
    return {
        "ok": True,
        "open": bool(open_lid),
        "route": route,
        "reason": reason,
        "open_seconds": int(open_seconds),
        "counts": prediction.get("counts") or {},
        "top": {
            "label": top_label,
            "confidence": top_confidence,
        }
        if top_label is not None
        else None,
    }


async def _set_last_result_from_prediction(prediction: dict[str, Any], open_seconds: int) -> LastResultState:
    counts = prediction.get("counts") or {}
    top = prediction.get("top_detection") or {}
    top_label = top.get("label")
    top_confidence = top.get("confidence")

    should_open = has_positive_detection(counts)
    now = time.time()
    expires_at = now + int(open_seconds) if should_open else now

    async with _last_result_lock:
        _last_result.result = "YES" if should_open else "NO"
        _last_result.updated_at = now
        _last_result.expires_at = expires_at
        _last_result.counts = {str(k): int(v) for k, v in (counts or {}).items() if v is not None}
        _last_result.top_label = str(top_label) if top_label is not None else None
        _last_result.top_confidence = float(top_confidence) if top_confidence is not None else None
        return _last_result


def _get_last_result_now() -> dict[str, Any]:
    now = time.time()
    is_yes = _last_result.result == "YES" and now < _last_result.expires_at
    age_ms = int(max(0.0, (now - _last_result.updated_at)) * 1000) if _last_result.updated_at else None

    return {
        "result": "YES" if is_yes else "NO",
        "age_ms": age_ms,
        "counts": _last_result.counts,
        "top": {"label": _last_result.top_label, "confidence": _last_result.top_confidence}
        if _last_result.top_label is not None
        else None,
    }


@app.post("/decision-binary")
async def decision_binary(
    request: Request,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
    require: str = Query("either", description='Decision mode: any|either|both|potato|carrot.'),
    open_seconds: int = Query(3, ge=1, le=30),
) -> dict:
    """
    Lightweight endpoint for ESP32-CAM:
    - accepts raw JPEG/PNG bytes in request body
    - returns {"open": true/false} decision
    """
    image_bytes = await request.body()
    if not image_bytes:
        raise _bad_request("Request body is empty.")
    prediction = _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)
    try:
        return _decision_from_prediction(prediction, require=require, open_seconds=open_seconds)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc


@app.post("/decision-file")
async def decision_file(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
    require: str = Query("either", description='Decision mode: any|either|both|potato|carrot.'),
    open_seconds: int = Query(3, ge=1, le=30),
) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise _bad_request("Uploaded file is empty.")
    prediction = _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)
    try:
        return _decision_from_prediction(prediction, require=require, open_seconds=open_seconds)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc


@app.post("/upload-image")
async def upload_image(
    request: Request,
    file: UploadFile | None = File(None),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
    open_seconds: int = Query(1, ge=1, le=30),
) -> dict:
    """
    ESP32-CAM uploader endpoint (requested format).

    Accepts:
      - raw JPEG/PNG bytes in request body (recommended for ESP32-CAM)
      - OR multipart/form-data file field "file" (for tests)

    Stores last YES/NO result for the servo controller to poll via /check-result.
    """
    if file is not None:
        image_bytes = await file.read()
    else:
        image_bytes = await request.body()

    if not image_bytes:
        raise _bad_request("Image payload is empty.")

    prediction = _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)
    state = await _set_last_result_from_prediction(prediction, open_seconds=open_seconds)
    return {"result": state.result}


@app.get("/check-result")
async def check_result() -> dict:
    """
    Servo controller polling endpoint.

    Returns cached decision (YES/NO). YES auto-expires after the last /upload-image open_seconds.
    """
    async with _last_result_lock:
        return _get_last_result_now()


@app.post("/ping")
async def ping() -> dict:
    async with _last_result_lock:
        return _get_last_result_now()


@app.post("/predict")
async def predict_compat(
    request: Request,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=64, le=2048),
    open_seconds: int = Query(3, ge=1, le=30),
) -> dict:
    """
    Compatibility endpoint for simple ESP32 sketches.

    Input: raw JPEG/PNG bytes in request body.
    Output: {"result":"yes"|"no"} (+ open_seconds).

    Decision mode: "any" (open if any objects detected).
    """
    image_bytes = await request.body()
    if not image_bytes:
        raise _bad_request("Request body is empty.")

    prediction = _predict_from_image_bytes(image_bytes=image_bytes, conf=conf, iou=iou, imgsz=imgsz)
    open_lid, _reason = decide_open_from_counts(prediction.get("counts"), require="any")
    return {
        "result": "yes" if open_lid else "no",
        "open_seconds": int(open_seconds),
    }
