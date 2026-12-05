"""Pure-NumPy preprocessing, YOLO26s decoding, NMS, ONNX metadata, and 3D projection.

Designed with zero dependency on cv_bridge or the Python onnx package so it works
cleanly across ROS 2 Humble (NumPy 1.x/2.x), RTX workstations, and Jetson Orin.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    position_cam_m: tuple[float, float, float] | None = None
    mask: np.ndarray | None = None  # optional HxW bool mask in original image space

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "score": round(float(self.score), 4),
            "bbox": [round(float(v), 1) for v in (self.x1, self.y1, self.x2, self.y2)],
            "center_px": [round(float(self.cx), 1), round(float(self.cy), 1)],
        }
        if self.position_cam_m is not None:
            d["position_cam_m"] = [round(float(v), 4) for v in self.position_cam_m]
        if self.mask is not None:
            d["mask_area_px"] = int(np.count_nonzero(self.mask))
        return d


@dataclass(frozen=True)
class LetterboxMeta:
    scale: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int
    input_w: int
    input_h: int


def letterbox_preprocess(
    bgr: np.ndarray,
    input_hw: tuple[int, int] = (640, 640),
    dtype: np.dtype | type = np.float16,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize with aspect-preserving letterbox, BGR->RGB, HWC->NCHW, normalize [0, 1]."""
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {bgr.shape}")
    orig_h, orig_w = bgr.shape[:2]
    in_h, in_w = int(input_hw[0]), int(input_hw[1])

    scale = min(in_w / orig_w, in_h / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = (
        cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (orig_w, orig_h)
        else bgr
    )

    dw = (in_w - new_w) / 2.0
    dh = (in_h - new_h) / 2.0
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )
    if padded.shape[0] != in_h or padded.shape[1] != in_w:
        padded = cv2.resize(padded, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    tensor = np.ascontiguousarray(chw, dtype=np.float32) * np.float32(1.0 / 255.0)
    if np.dtype(dtype) != np.float32:
        tensor = np.ascontiguousarray(tensor.astype(dtype))

    meta = LetterboxMeta(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        orig_w=orig_w,
        orig_h=orig_h,
        input_w=in_w,
        input_h=in_h,
    )
    return tensor, meta


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-NumPy greedy NMS on xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


DEFAULT_IGNORE_CLASSES: tuple[str, ...] = ("other_vessel", "other_vessels")


def _ignored_class_ids(class_names: dict[int, str], ignore_classes: Sequence[str] | set[str] | None) -> set[int]:
    if not ignore_classes:
        return set()
    ignored_names = {str(c).strip().lower() for c in ignore_classes if str(c).strip()}
    if not ignored_names:
        return set()
    return {cid for cid, name in class_names.items() if str(name).strip().lower() in ignored_names}


def _per_class_thresholds(
    cls_ids: np.ndarray,
    class_names: dict[int, str],
    default_conf: float,
    class_conf_thresholds: dict[str, float] | None,
) -> np.ndarray | float:
    if not class_conf_thresholds:
        return default_conf
    norm = {str(k).strip().lower(): float(v) for k, v in class_conf_thresholds.items() if str(k).strip()}
    if not norm:
        return default_conf
    thr = np.full(cls_ids.shape, float(default_conf), dtype=np.float32)
    for cid, cname in class_names.items():
        ov = norm.get(str(cname).strip().lower())
        if ov is not None:
            thr[cls_ids == int(cid)] = ov
    return thr


def decode_yolo_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    class_names: dict[int, str],
    conf_threshold: float = 0.75,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
    ignore_classes: Sequence[str] | set[str] | None = None,
    class_conf_thresholds: dict[str, float] | None = None,
) -> list[Detection]:
    """Decode Ultralytics YOLO ONNX/TRT output to original-image Detection list.

    Supports both:
      - Standard anchor-free layout: (1, 4 + C, N) e.g. (1, 7, 8400) -> NMS
      - End-to-end NMS-free layout:  (1, N, 6) [x1, y1, x2, y2, score, class_id]
    """
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    ignored_ids = _ignored_class_ids(class_names, ignore_classes)
    is_end2end = arr.shape[1] == 6 and arr.shape[0] <= 1000 and arr.shape[0] != 6

    if is_end2end:
        scores = arr[:, 4]
        cls_ids_all = arr[:, 5].astype(np.int32)
        thr = _per_class_thresholds(cls_ids_all, class_names, conf_threshold, class_conf_thresholds)
        mask = scores >= thr
        if ignored_ids:
            mask &= ~np.isin(cls_ids_all, list(ignored_ids))
        if not np.any(mask):
            return []
        sel = arr[mask]
        boxes = sel[:, :4].copy()
        scores = sel[:, 4]
        cls_ids = sel[:, 5].astype(np.int32)
        order = scores.argsort()[::-1][:max_detections]
        boxes, scores, cls_ids = boxes[order], scores[order], cls_ids[order]
    else:
        # Layout (4 + C, N) -> transpose to (N, 4 + C)
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        if arr.shape[1] < 5:
            return []
        cls_scores = arr[:, 4:]
        if cls_scores.shape[1] == 1:
            cls_ids = np.zeros(len(arr), dtype=np.int32)
            scores = cls_scores[:, 0]
        else:
            cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
            scores = cls_scores[np.arange(len(arr)), cls_ids]

        thr = _per_class_thresholds(cls_ids, class_names, conf_threshold, class_conf_thresholds)
        mask = scores >= thr
        if ignored_ids:
            mask &= ~np.isin(cls_ids, list(ignored_ids))
        if not np.any(mask):
            return []

        xywh = arr[mask, :4]
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        cx, cy, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
        boxes = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)

        # Class-aware NMS via coordinate offset (avoids per-class Python loops)
        max_wh = float(max(meta.input_w, meta.input_h)) + 16.0
        offsets = cls_ids.astype(np.float32)[:, None] * max_wh
        keep = nms_boxes(boxes + offsets, scores, iou_threshold)[:max_detections]
        boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]

    # Map letterboxed coordinates back to original image pixels
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - meta.pad_x) / meta.scale, 0.0, float(meta.orig_w))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - meta.pad_y) / meta.scale, 0.0, float(meta.orig_h))

    detections: list[Detection] = []
    for box, score, cid in zip(boxes, scores, cls_ids):
        cid_int = int(cid)
        if box[2] - box[0] < 1.0 or box[3] - box[1] < 1.0:
            continue
        detections.append(
            Detection(
                class_id=cid_int,
                class_name=class_names.get(cid_int, f"class_{cid_int}"),
                score=float(score),
                x1=float(box[0]),
                y1=float(box[1]),
                x2=float(box[2]),
                y2=float(box[3]),
            )
        )
    return detections


def _unpad_mask_to_orig(mask_2d: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Remove letterbox padding from a 2D probability/logit map and resize to (orig_h, orig_w)."""
    mh, mw = mask_2d.shape[:2]
    sx = mw / float(meta.input_w)
    sy = mh / float(meta.input_h)
    left = max(0, int(round(meta.pad_x * sx)))
    top = max(0, int(round(meta.pad_y * sy)))
    valid_w = max(1, int(round(meta.orig_w * meta.scale * sx)))
    valid_h = max(1, int(round(meta.orig_h * meta.scale * sy)))
    right = min(mw, left + valid_w)
    bottom = min(mh, top + valid_h)
    cropped = mask_2d[top:bottom, left:right]
    if cropped.size == 0:
        cropped = mask_2d
    return cv2.resize(cropped, (meta.orig_w, meta.orig_h), interpolation=cv2.INTER_LINEAR)


def decode_yolo_seg_output(
    raw_preds: np.ndarray,
    raw_protos: np.ndarray,
    meta: LetterboxMeta,
    class_names: dict[int, str],
    conf_threshold: float = 0.75,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
    mask_threshold: float = 0.5,
    ignore_classes: Sequence[str] | set[str] | None = None,
    class_conf_thresholds: dict[str, float] | None = None,
) -> list[Detection]:
    """Decode Ultralytics YOLO-Seg dual outputs:
      - raw_preds:  (1, 4 + C + M, N) e.g. yolo11m_seg_6class_v5_aux_fp16 (1, 42, 13125)
      - raw_protos: (1, M, Hm, Wm)    e.g. (1, 32, 200, 200)
    """
    preds = np.asarray(raw_preds, dtype=np.float32)
    protos = np.asarray(raw_protos, dtype=np.float32)
    if preds.ndim == 3:
        preds = preds[0]
    if protos.ndim == 4:
        protos = protos[0]
    if preds.ndim != 2 or protos.ndim != 3 or preds.size == 0 or protos.size == 0:
        return []

    num_masks, mh, mw = protos.shape
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # (N, 4 + C + M)
    num_classes = preds.shape[1] - 4 - num_masks
    if num_classes < 1:
        return []

    # Argmax across ALL classes first so auxiliary rejection classes (e.g. 'other_vessel')
    # suppress false positives on non-target objects before being discarded.
    cls_scores = preds[:, 4 : 4 + num_classes]
    if num_classes == 1:
        cls_ids = np.zeros(len(preds), dtype=np.int32)
        scores = cls_scores[:, 0]
    else:
        cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
        scores = cls_scores[np.arange(len(preds)), cls_ids]

    thr = _per_class_thresholds(cls_ids, class_names, conf_threshold, class_conf_thresholds)
    mask_sel = scores >= thr
    ignored_ids = _ignored_class_ids(class_names, ignore_classes)
    if ignored_ids:
        mask_sel &= ~np.isin(cls_ids, list(ignored_ids))
    if not np.any(mask_sel):
        return []

    xywh = preds[mask_sel, :4]
    scores = scores[mask_sel]
    cls_ids = cls_ids[mask_sel]
    mask_coeffs = preds[mask_sel, 4 + num_classes :]

    cx, cy, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    boxes = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)

    max_wh = float(max(meta.input_w, meta.input_h)) + 16.0
    offsets = cls_ids.astype(np.float32)[:, None] * max_wh
    keep = nms_boxes(boxes + offsets, scores, iou_threshold)[:max_detections]
    if not keep:
        return []

    boxes = boxes[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]
    mask_coeffs = mask_coeffs[keep]

    # Map letterboxed boxes back to original image pixels
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - meta.pad_x) / meta.scale, 0.0, float(meta.orig_w))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - meta.pad_y) / meta.scale, 0.0, float(meta.orig_h))

    # Project mask coefficients onto prototype basis: (K, M) @ (M, Hm*Wm) -> (K, Hm, Wm)
    proto_flat = protos.reshape(num_masks, -1)
    raw_masks = mask_coeffs @ proto_flat
    raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -40.0, 40.0)))
    raw_masks = raw_masks.reshape(-1, mh, mw)

    detections: list[Detection] = []
    for box, score, cid, m_proto in zip(boxes, scores, cls_ids, raw_masks):
        cid_int = int(cid)
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        m_full = _unpad_mask_to_orig(m_proto, meta)
        bin_mask = np.zeros((meta.orig_h, meta.orig_w), dtype=bool)
        ix1 = max(0, int(np.floor(x1)))
        iy1 = max(0, int(np.floor(y1)))
        ix2 = min(meta.orig_w, int(np.ceil(x2)))
        iy2 = min(meta.orig_h, int(np.ceil(y2)))
        if ix2 > ix1 and iy2 > iy1:
            bin_mask[iy1:iy2, ix1:ix2] = m_full[iy1:iy2, ix1:ix2] >= mask_threshold
        detections.append(
            Detection(
                class_id=cid_int,
                class_name=class_names.get(cid_int, f"class_{cid_int}"),
                score=float(score),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                mask=bin_mask,
            )
        )
    return detections


def decode_semantic_seg_output(
    raw_logits: np.ndarray,
    meta: LetterboxMeta,
    class_names: dict[int, str],
    conf_threshold: float = 0.75,
    min_area_px: int = 120,
    max_detections: int = 100,
    ignore_classes: Sequence[str] | set[str] | None = None,
) -> list[Detection]:
    """Decode semantic segmentation logits (1, C_with_bg, Hs, Ws) e.g. DeepLabV3+."""
    logits = np.asarray(raw_logits, dtype=np.float32)
    if logits.ndim == 4:
        logits = logits[0]
    if logits.ndim != 3 or logits.shape[0] < 2:
        return []

    # Numerically stable softmax over channels
    logits_shift = logits - np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits_shift, -40.0, 0.0))
    probs = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-8)

    cls_map_small = np.argmax(probs, axis=0).astype(np.uint8)
    conf_map_small = np.max(probs, axis=0).astype(np.float32)

    # Remove letterbox padding and map to original image size
    sh, sw = cls_map_small.shape
    sx = sw / float(meta.input_w)
    sy = sh / float(meta.input_h)
    left = max(0, int(round(meta.pad_x * sx)))
    top = max(0, int(round(meta.pad_y * sy)))
    valid_w = max(1, int(round(meta.orig_w * meta.scale * sx)))
    valid_h = max(1, int(round(meta.orig_h * meta.scale * sy)))
    right = min(sw, left + valid_w)
    bottom = min(sh, top + valid_h)

    cls_crop = cls_map_small[top:bottom, left:right]
    conf_crop = conf_map_small[top:bottom, left:right]
    if cls_crop.size == 0:
        cls_crop, conf_crop = cls_map_small, conf_map_small

    cls_map = cv2.resize(cls_crop, (meta.orig_w, meta.orig_h), interpolation=cv2.INTER_NEAREST)
    conf_map = cv2.resize(conf_crop, (meta.orig_w, meta.orig_h), interpolation=cv2.INTER_LINEAR)

    ignored_ids = _ignored_class_ids(class_names, ignore_classes)
    detections: list[Detection] = []
    for cid in range(1, logits.shape[0]):
        if cid in ignored_ids:
            continue
        fg = ((cls_map == cid) & (conf_map >= conf_threshold)).astype(np.uint8)
        if not np.any(fg):
            continue
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            comp_mask = labels == comp_id
            score = float(np.mean(conf_map[comp_mask]))
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=class_names.get(cid, f"class_{cid}"),
                    score=score,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    mask=comp_mask,
                )
            )
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections[:max_detections]


# ---------------------------------------------------------------------------
# Pure-Python ONNX protobuf metadata inspection (no `onnx` package required)
# ---------------------------------------------------------------------------
_ONNX_DTYPES = {
    1: np.float32,
    2: np.uint8,
    6: np.int32,
    7: np.int64,
    10: np.float16,
    11: np.float64,
}


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    idx = 0
    out: list[tuple[int, int, Any]] = []
    n = len(buf)
    while idx < n:
        tag, idx = _read_varint(buf, idx)
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type == 0:
            val, idx = _read_varint(buf, idx)
        elif wire_type == 2:
            length, idx = _read_varint(buf, idx)
            val = buf[idx : idx + length]
            idx += length
        elif wire_type == 5:
            val = buf[idx : idx + 4]
            idx += 4
        elif wire_type == 1:
            val = buf[idx : idx + 8]
            idx += 8
        else:
            break
        out.append((field_num, wire_type, val))
    return out


def _parse_value_info(buf: bytes) -> dict[str, Any]:
    name = ""
    dtype = np.float32
    dims: list[int | str] = []
    for fn, _, val in _parse_proto_fields(buf):
        if fn == 1:
            name = val.decode("utf-8", "replace")
        elif fn == 2:
            for fn2, _, val2 in _parse_proto_fields(val):
                if fn2 == 1:
                    for fn3, _, val3 in _parse_proto_fields(val2):
                        if fn3 == 1:
                            dtype = _ONNX_DTYPES.get(val3, np.float32)
                        elif fn3 == 2:
                            for fn4, _, val4 in _parse_proto_fields(val3):
                                if fn4 == 1:
                                    for fn5, _, val5 in _parse_proto_fields(val4):
                                        if fn5 == 1:
                                            dims.append(int(val5))
                                        elif fn5 == 2:
                                            dims.append(val5.decode("utf-8", "replace"))
    return {"name": name, "dtype": dtype, "shape": dims}


def read_onnx_model_info(onnx_path: str | Path) -> dict[str, Any]:
    """Read input/output shapes, dtypes, and Ultralytics metadata (`names`, `imgsz`) from ONNX."""
    raw = Path(onnx_path).read_bytes()
    info: dict[str, Any] = {"inputs": [], "outputs": [], "metadata": {}, "names": {}}
    for fn, _, val in _parse_proto_fields(raw):
        if fn == 7:  # GraphProto
            for gfn, _, gval in _parse_proto_fields(val):
                if gfn == 11:
                    info["inputs"].append(_parse_value_info(gval))
                elif gfn == 12:
                    info["outputs"].append(_parse_value_info(gval))
        elif fn == 14:  # StringStringEntryProto metadata_props
            kv = {k: v.decode("utf-8", "replace") for k, wt, v in _parse_proto_fields(val) if wt == 2}
            if 1 in kv and 2 in kv:
                info["metadata"][kv[1]] = kv[2]

    names_str = info["metadata"].get("names") or info["metadata"].get("classes")
    if names_str:
        try:
            parsed = ast.literal_eval(names_str)
            if isinstance(parsed, dict):
                info["names"] = {int(k): str(v) for k, v in parsed.items()}
            elif isinstance(parsed, (list, tuple)):
                info["names"] = {i: str(v) for i, v in enumerate(parsed)}
        except Exception:  # noqa: BLE001
            pass
    return info


# ---------------------------------------------------------------------------
# ROS 2 Image <-> NumPy (no cv_bridge, safe with NumPy 1.x and 2.x)
# ---------------------------------------------------------------------------
def image_msg_to_bgr(msg: Any) -> np.ndarray:
    """Convert sensor_msgs/Image (bgr8, rgb8, bgra8, rgba8, mono8) to HxWx3 uint8 BGR."""
    enc = str(msg.encoding).lower()
    h, w = int(msg.height), int(msg.width)
    step = int(msg.step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("bgr8", "rgb8"):
        rows = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(rows, cv2.COLOR_RGB2BGR) if enc == "rgb8" else rows.copy()
    if enc in ("bgra8", "rgba8"):
        rows = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        code = cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(rows, code)
    if enc in ("mono8", "8uc1"):
        rows = buf.reshape(h, step)[:, :w]
        return cv2.cvtColor(rows, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def depth_msg_to_meters(msg: Any) -> np.ndarray:
    """Convert sensor_msgs/Image depth (16UC1 mm or 32FC1 m) to HxW float32 metres."""
    enc = str(msg.encoding).lower()
    h, w = int(msg.height), int(msg.width)
    step = int(msg.step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("16uc1", "mono16"):
        row_u16 = buf.reshape(h, step)[:, : w * 2].copy().view("<u2").reshape(h, w)
        return row_u16.astype(np.float32) * np.float32(0.001)
    if enc == "32fc1":
        return buf.reshape(h, step)[:, : w * 4].copy().view("<f4").reshape(h, w)
    raise ValueError(f"Unsupported depth encoding: {msg.encoding}")


def bgr_to_image_msg(bgr: np.ndarray, header: Any, msg_cls: type) -> Any:
    """Pack HxWx3 uint8 BGR array into sensor_msgs/Image without cv_bridge."""
    img = np.ascontiguousarray(bgr, dtype=np.uint8)
    msg = msg_cls()
    msg.header = header
    msg.height, msg.width = int(img.shape[0]), int(img.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = int(img.shape[1] * 3)
    msg.data = img.tobytes()
    return msg


def project_bbox_to_3d(
    det: Detection,
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth_m: float = 0.15,
    max_depth_m: float = 6.0,
) -> tuple[float, float, float] | None:
    """Estimate 3D position (camera optical frame, metres) via robust mask or inner-bbox median depth."""
    if fx <= 0.0 or fy <= 0.0:
        return None
    h, w = depth_m.shape[:2]

    valid = np.empty(0, dtype=np.float32)
    if det.mask is not None and det.mask.shape == (h, w):
        masked = depth_m[det.mask]
        valid = masked[np.isfinite(masked) & (masked >= min_depth_m) & (masked <= max_depth_m)]

    if valid.size == 0:
        # Fallback: sample inner 50% of bbox to reject background pixels around edges
        pad_x = 0.25 * det.width
        pad_y = 0.25 * det.height
        x1 = max(0, min(w - 1, int(round(det.x1 + pad_x))))
        x2 = max(x1 + 1, min(w, int(round(det.x2 - pad_x))))
        y1 = max(0, min(h - 1, int(round(det.y1 + pad_y))))
        y2 = max(y1 + 1, min(h, int(round(det.y2 - pad_y))))
        patch = depth_m[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]

    if valid.size == 0:
        return None
    z = float(np.median(valid))
    x = (det.cx - cx) * z / fx
    y = (det.cy - cy) * z / fy
    return (x, y, z)


def project_receptacle_rim_to_3d(
    det: Detection,
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth_m: float = 0.15,
    max_depth_m: float = 6.0,
) -> tuple[float, float, float] | None:
    """Estimate 3D rim/opening point (camera optical frame, metres) for `trash_bin` or `sink`.

    Unlike `project_bbox_to_3d` (which projects the bbox centre and lands on a bin's front wall),
    this samples the upper rim band of the segmentation mask (with percentile filtering to reject
    dark hollow bin interiors, shiny sink reflections, and distant background walls).
    """
    if fx <= 0.0 or fy <= 0.0:
        return None
    h, w = depth_m.shape[:2]

    us = np.empty(0, dtype=np.float32)
    vs = np.empty(0, dtype=np.float32)
    zs = np.empty(0, dtype=np.float32)

    if det.mask is not None and det.mask.shape == (h, w):
        ys_idx, xs_idx = np.nonzero(det.mask)
        if ys_idx.size > 0:
            v_min = int(ys_idx.min())
            v_max = int(ys_idx.max())
            span = max(1, v_max - v_min)
            if det.class_name == "trash_bin":
                # Upper 25% of mask captures the top rim opening cleanly
                band = ys_idx <= (v_min + max(3, int(round(0.25 * span))))
            else:
                # Sink: upper-middle band avoids faucet/backsplash at top and cabinet below
                u_min = int(xs_idx.min())
                u_max = int(xs_idx.max())
                u_pad = int(round(0.15 * max(1, u_max - u_min)))
                band = (
                    (ys_idx >= v_min + int(round(0.10 * span)))
                    & (ys_idx <= v_min + max(4, int(round(0.65 * span))))
                    & (xs_idx >= u_min + u_pad)
                    & (xs_idx <= u_max - u_pad)
                )
                if not np.any(band):
                    band = ys_idx <= (v_min + max(4, int(round(0.55 * span))))

            bx = xs_idx[band]
            by = ys_idx[band]
            bz = depth_m[by, bx]
            ok = np.isfinite(bz) & (bz >= min_depth_m) & (bz <= max_depth_m)
            if np.any(ok):
                us = bx[ok].astype(np.float32)
                vs = by[ok].astype(np.float32)
                zs = bz[ok].astype(np.float32)

    if zs.size == 0:
        # Fallback: sample upper band of bounding box
        x1 = max(0, min(w - 1, int(round(det.x1 + 0.20 * det.width))))
        x2 = max(x1 + 1, min(w, int(round(det.x2 - 0.20 * det.width))))
        if det.class_name == "trash_bin":
            y1 = max(0, min(h - 1, int(round(det.y1))))
            y2 = max(y1 + 1, min(h, int(round(det.y1 + max(4.0, 0.25 * det.height)))))
        else:
            y1 = max(0, min(h - 1, int(round(det.y1 + 0.15 * det.height))))
            y2 = max(y1 + 1, min(h, int(round(det.y1 + max(5.0, 0.60 * det.height)))))
        patch = depth_m[y1:y2, x1:x2]
        py, px = np.nonzero(np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m))
        if py.size == 0:
            return project_bbox_to_3d(det, depth_m, fx, fy, cx, cy, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
        us = (px + x1).astype(np.float32)
        vs = (py + y1).astype(np.float32)
        zs = patch[py, px].astype(np.float32)

    # Percentile window rejects hollow interior / background wall / specular spikes
    z_lo, z_hi = np.percentile(zs, [20.0, 65.0])
    inliers = (zs >= z_lo) & (zs <= z_hi)
    if np.any(inliers):
        u_med = float(np.median(us[inliers]))
        v_med = float(np.median(vs[inliers]))
        z_med = float(np.median(zs[inliers]))
    else:
        u_med = float(np.median(us))
        v_med = float(np.median(vs))
        z_med = float(np.median(zs))

    x = (u_med - cx) * z_med / fx
    y = (v_med - cy) * z_med / fy
    return (x, y, z_med)


_CLASS_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (60, 220, 80),    # 0: can (green)
    (0, 165, 255),    # 1: bowl (orange)
    (255, 190, 40),   # 2: cup (cyan-blue)
    (220, 80, 220),   # 3: trash_bin (magenta)
    (80, 220, 240),   # 4: sink (yellow)
    (120, 120, 255),  # 5: coral
)


def _class_color_bgr(det: Detection) -> tuple[int, int, int]:
    by_name = {
        "can": (60, 220, 80),
        "soda_can": (60, 220, 80),
        "bowl": (0, 165, 255),
        "cup": (255, 190, 40),
        "trash_bin": (220, 80, 220),
        "sink": (80, 220, 240),
    }
    if det.class_name in by_name:
        return by_name[det.class_name]
    return _CLASS_PALETTE_BGR[det.class_id % len(_CLASS_PALETTE_BGR)]


def draw_detections(
    bgr: np.ndarray,
    detections: Sequence[Detection],
    fps: float | None = None,
    backend_label: str = "TensorRT",
    model_label: str = "YOLO",
) -> np.ndarray:
    """Draw segmentation masks (if present), bounding boxes, labels, depth, and FPS overlay."""
    vis = bgr.copy()

    # Pass 1: translucent filled masks + crisp contour outlines
    has_masks = any(d.mask is not None for d in detections)
    if has_masks:
        overlay = vis.copy()
        for det in detections:
            if det.mask is None or det.mask.shape != vis.shape[:2]:
                continue
            color = _class_color_bgr(det)
            overlay[det.mask] = color
        cv2.addWeighted(overlay, 0.42, vis, 0.58, 0.0, dst=vis)
        for det in detections:
            if det.mask is None or det.mask.shape != vis.shape[:2]:
                continue
            contours, _ = cv2.findContours(
                det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                cv2.drawContours(vis, contours, -1, _class_color_bgr(det), 2)

    # Pass 2: bounding boxes and labels on top of masks
    for det in detections:
        p1 = (int(round(det.x1)), int(round(det.y1)))
        p2 = (int(round(det.x2)), int(round(det.y2)))
        color = _class_color_bgr(det)
        cv2.rectangle(vis, p1, p2, color, 2)
        label = f"{det.class_name} {det.score:.2f}"
        if det.position_cam_m is not None:
            label += f" {det.position_cam_m[2]:.2f}m"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 6, p1[1] - 4)
        cv2.rectangle(vis, (p1[0], ly - th - 6), (p1[0] + tw + 6, ly + 2), color, -1)
        cv2.putText(vis, label, (p1[0] + 3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    if fps is not None:
        hud = f"{model_label} [{backend_label}] {fps:.1f} FPS | dets: {len(detections)}"
        cv2.putText(vis, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis
