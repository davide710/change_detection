"""User-friendly inference API for signal change detection."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "weights" / "change_detection_v2" / "best.pt"
)


class ChangeDetector:
    """Detect sudden increases and decreases in one-dimensional signals.

    The YOLO model is loaded lazily, so creating a detector is inexpensive. Reuse
    one instance when processing multiple signals to avoid reloading the weights.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        confidence: float = 0.2,
        iou: float = 0.7,
        model: Any | None = None,
    ) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not 0 <= iou <= 1:
            raise ValueError("iou must be between 0 and 1")

        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou = iou
        self._model = model

    def detect(
        self, signal: np.ndarray, *, x: np.ndarray | None = None
    ) -> dict[str, Any]:
        """Run change detection on a signal.

        Args:
            signal: A finite, one-dimensional NumPy array with at least two values.
            x: Optional finite x coordinates matching ``signal``. Sample indices are
                used when this is omitted.

        Returns:
            A dictionary containing ``detected``, ``count``, ``first_change``, and
            an ``events`` list. Each event contains its type, confidence, sample
            index, x value, normalized position, and image-space bounding box.
        """
        signal_values, x_values = _validate_input(signal, x)
        image, x_limits = _signal_to_image(signal_values, x_values)
        result = self._predict(image)
        events = _extract_events(result, x_values, x_limits, image.shape[:2])

        return {
            "detected": bool(events),
            "count": len(events),
            "first_change": events[0] if events else None,
            "events": events,
        }

    def _predict(self, image: np.ndarray) -> Any:
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Model weights not found: {self.model_path}")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is required for inference. Install dependencies "
                    "with `pip install -r requirements.txt`."
                ) from exc
            self._model = YOLO(str(self.model_path))

        results = self._model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The model returned no inference result")
        return results[0]


def detect_changes(
    signal: np.ndarray,
    *,
    x: np.ndarray | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    confidence: float = 0.2,
    iou: float = 0.7,
) -> dict[str, Any]:
    """Convenience function for detecting changes in a single signal."""
    detector = ChangeDetector(model_path, confidence=confidence, iou=iou)
    return detector.detect(signal, x=x)


def _validate_input(
    signal: np.ndarray, x: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(signal, np.ndarray):
        raise TypeError("signal must be a NumPy array")

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if values.size < 2:
        raise ValueError("signal must contain at least two values")
    if not np.all(np.isfinite(values)):
        raise ValueError("signal must contain only finite values")

    if x is None:
        coordinates = np.arange(values.size, dtype=np.float64)
    else:
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be a NumPy array")
        coordinates = np.asarray(x, dtype=np.float64)
        if coordinates.ndim != 1 or coordinates.shape != values.shape:
            raise ValueError("x must be one-dimensional and match signal's shape")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("x must contain only finite values")
        if not np.all(np.diff(coordinates) > 0):
            raise ValueError("x values must be strictly increasing")

    return values, coordinates


def _signal_to_image(
    signal: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, tuple[float, float]]:
    """Render a signal in the same style and size used to train the model."""
    figure = Figure(figsize=(6.4, 4.8), dpi=100)
    axes = figure.subplots()
    axes.plot(x, signal)
    axes.axis("off")
    figure.tight_layout()
    x_limits = tuple(float(value) for value in axes.get_xlim())

    buffer = BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
    buffer.seek(0)

    from matplotlib.image import imread

    rendered = imread(buffer, format="png")
    if rendered.ndim == 3:
        rendered = rendered[..., :3]
        rendered = np.dot(rendered, [0.299, 0.587, 0.114])
    if np.issubdtype(rendered.dtype, np.floating):
        rendered = np.rint(rendered * 255).astype(np.uint8)
    else:
        rendered = rendered.astype(np.uint8, copy=False)

    # Ultralytics accepts BGR arrays. Repeating a grayscale image preserves the
    # training representation while satisfying its three-channel input contract.
    image = np.repeat(rendered[..., np.newaxis], 3, axis=2)
    return np.ascontiguousarray(image), x_limits


def _extract_events(
    result: Any,
    x: np.ndarray,
    x_limits: tuple[float, float],
    image_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    classes = _to_numpy(boxes.cls).reshape(-1)
    confidences = _to_numpy(boxes.conf).reshape(-1)
    names = getattr(result, "names", {})
    height, width = image_shape
    x_min, x_max = x_limits
    events: list[dict[str, Any]] = []

    for box, class_id_value, confidence_value in zip(xyxy, classes, confidences):
        class_id = int(class_id_value)
        left, top, right, bottom = (float(value) for value in box)
        center_fraction = np.clip(((left + right) / 2) / width, 0.0, 1.0)
        predicted_x = x_min + float(center_fraction) * (x_max - x_min)
        index = int(np.abs(x - predicted_x).argmin())

        if isinstance(names, dict):
            event_type = names.get(class_id, str(class_id))
        else:
            event_type = names[class_id] if class_id < len(names) else str(class_id)

        events.append(
            {
                "type": str(event_type),
                "confidence": float(confidence_value),
                "index": index,
                "x": float(x[index]),
                "position": index / (len(x) - 1),
                "box": {
                    "x1": max(0.0, min(left, float(width))),
                    "y1": max(0.0, min(top, float(height))),
                    "x2": max(0.0, min(right, float(width))),
                    "y2": max(0.0, min(bottom, float(height))),
                },
            }
        )

    events.sort(key=lambda event: (event["index"], -event["confidence"]))
    return events


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)

