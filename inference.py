from __future__ import annotations

from collections import Counter
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent
CLASS_NAMES = {
    0: "potato",
    1: "carrot",
}
POSITIVE_LABEL_PREFIXES = ("potato", "carrot")
WEIGHT_CANDIDATES = (
    ROOT_DIR / "weights" / "best.pt",
    ROOT_DIR / "runs" / "vegetables" / "smoke_cpu" / "weights" / "best.pt",
    ROOT_DIR / "runs" / "vegetables" / "train" / "weights" / "best.pt",
    ROOT_DIR / "runs" / "vegetables" / "train2" / "weights" / "best.pt",
)


def _sum_counts_by_prefix(counts: dict[str, int] | None, prefix: str) -> int:
    safe_counts = counts or {}
    total = 0
    prefix_norm = prefix.strip().lower()
    for label, value in safe_counts.items():
        if not isinstance(label, str):
            continue
        label_norm = label.strip().lower()
        if label_norm == prefix_norm or label_norm.startswith(f"{prefix_norm}_"):
            try:
                total += int(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
    return total


def has_positive_detection(
    counts: dict[str, int] | None,
    positive_prefixes: tuple[str, ...] = POSITIVE_LABEL_PREFIXES,
) -> bool:
    """
    Returns True if YOLO `counts` contains any target classes.

    Supports extended label sets like:
      - potato_peel, potato_waste  -> treated as "potato"
      - carrot_waste, carrot_peel  -> treated as "carrot"

    By default we treat any label that equals "potato"/"carrot" OR starts with "potato_"/"carrot_" as positive.
    """
    for prefix in positive_prefixes:
        if _sum_counts_by_prefix(counts, prefix) > 0:
            return True
    return False


def resolve_weights_path(explicit_path: str | os.PathLike[str] | None = None) -> Path:
    candidates: list[Path] = []

    env_path = os.environ.get("MODEL_WEIGHTS")
    if explicit_path:
        path = Path(explicit_path)
        candidates.append(path if path.is_absolute() else ROOT_DIR / path)
    if env_path:
        path = Path(env_path)
        candidates.append(path if path.is_absolute() else ROOT_DIR / path)

    candidates.extend(WEIGHT_CANDIDATES)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    checked = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Could not find model weights. Checked:\n{checked}")


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    return YOLO(str(resolve_weights_path()))


def image_from_bytes(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise ValueError("Image payload is empty.")
    try:
        image = Image.open(BytesIO(image_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("Unsupported image format.") from exc
    return image.convert("RGB")


def image_from_url(image_url: str, timeout: int = 20) -> Image.Image:
    request = Request(
        image_url,
        headers={
            "User-Agent": "OVOSHI-HF-Space/1.0",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        image_bytes = response.read()
    return image_from_bytes(image_bytes)


def _normalise_name(class_id: int, names: dict[int, str] | list[str] | None) -> str:
    if isinstance(names, dict) and class_id in names:
        return str(names[class_id])
    if isinstance(names, list) and 0 <= class_id < len(names):
        return str(names[class_id])
    return CLASS_NAMES.get(class_id, str(class_id))


def _box_to_dict(xyxy: list[float]) -> dict[str, float]:
    return {
        "x1": round(float(xyxy[0]), 2),
        "y1": round(float(xyxy[1]), 2),
        "x2": round(float(xyxy[2]), 2),
        "y2": round(float(xyxy[3]), 2),
    }


def predict_image(image: Image.Image, conf: float = 0.25, iou: float = 0.45, imgsz: int = 640) -> dict:
    model = get_model()
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    result = results[0]
    detections: list[dict] = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            label = _normalise_name(class_id, result.names)
            detections.append(
                {
                    "class_id": class_id,
                    "label": label,
                    "confidence": round(confidence, 4),
                    "box": _box_to_dict(box.xyxy[0].tolist()),
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    counts = dict(sorted(Counter(item["label"] for item in detections).items()))

    return {
        "ok": True,
        "model_weights": str(resolve_weights_path()),
        "image": {
            "width": int(image.width),
            "height": int(image.height),
        },
        "has_objects": bool(detections),
        "counts": counts,
        "top_detection": detections[0] if detections else None,
        "detections": detections,
    }


def render_annotated_image(image: Image.Image, conf: float = 0.25, iou: float = 0.45, imgsz: int = 640) -> bytes:
    model = get_model()
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    plotted = results[0].plot()
    annotated = Image.fromarray(np.asarray(plotted)[:, :, ::-1])
    buffer = BytesIO()
    annotated.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def decide_open_from_counts(
    counts: dict[str, int] | None,
    require: str = "either",
) -> tuple[bool, str]:
    """
    Convert YOLO `counts` to a simple open/close decision for ESP32-CAM.

    require:
      - "either": open if potato OR carrot detected (default)
      - "both": open if potato AND carrot detected
      - "potato": open if potato detected
      - "carrot": open if carrot detected
    """
    safe_counts = counts or {}
    potato_count = _sum_counts_by_prefix(safe_counts, "potato")
    carrot_count = _sum_counts_by_prefix(safe_counts, "carrot")

    mode = (require or "either").strip().lower()
    if mode == "any":
        any_count = 0
        for value in safe_counts.values():
            try:
                any_count += int(value)
            except (TypeError, ValueError):
                continue
        opened = any_count > 0
        reason = "object detected" if opened else "no objects detected"
        return opened, reason
    if mode == "either":
        opened = (potato_count + carrot_count) > 0
        reason = "either potato or carrot detected" if opened else "no potato/carrot detected"
        return opened, reason
    if mode == "both":
        opened = potato_count > 0 and carrot_count > 0
        reason = "both potato and carrot detected" if opened else "missing potato or carrot"
        return opened, reason
    if mode == "potato":
        opened = potato_count > 0
        reason = "potato detected" if opened else "no potato detected"
        return opened, reason
    if mode == "carrot":
        opened = carrot_count > 0
        reason = "carrot detected" if opened else "no carrot detected"
        return opened, reason

    raise ValueError('Invalid "require" mode. Use: any, either, both, potato, carrot.')


def route_from_counts(counts: dict[str, int] | None) -> str:
    """
    Convert YOLO `counts` to a simple routing label:
      - "potato", "carrot", "both", "none"

    This is useful for ESP32 sketches that have separate actuators per class.
    """
    safe_counts = counts or {}
    potato_count = _sum_counts_by_prefix(safe_counts, "potato")
    carrot_count = _sum_counts_by_prefix(safe_counts, "carrot")

    if potato_count > 0 and carrot_count > 0:
        return "both"
    if potato_count > 0:
        return "potato"
    if carrot_count > 0:
        return "carrot"
    return "none"
