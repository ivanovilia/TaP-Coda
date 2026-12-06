"""Unit tests for household_perception (pure Python + bundled YOLO11m-seg ONNX model)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from household_perception.postprocess import (
    Detection,
    bgr_to_image_msg,
    decode_semantic_seg_output,
    decode_yolo_output,
    decode_yolo_seg_output,
    depth_msg_to_meters,
    draw_detections,
    image_msg_to_bgr,
    letterbox_preprocess,
    project_bbox_to_3d,
    read_onnx_model_info,
)
from household_perception.trt_engine import (
    DeviceMemoryInfo,
    choose_workspace_mb,
    default_engine_cache_path,
    default_weights_path,
)


def test_bundled_yolo11m_seg_6class_aux_metadata():
    onnx_path = default_weights_path()
    assert onnx_path.is_file(), f"Missing bundled weights: {onnx_path}"
    assert onnx_path.name == "yolo11m_seg_6class_v5_aux_fp16.onnx"
    info = read_onnx_model_info(onnx_path)
    assert info["inputs"][0]["shape"] == [1, 3, 800, 800]
    assert info["outputs"][0]["shape"] == [1, 42, 13125]
    assert info["outputs"][1]["shape"] == [1, 32, 200, 200]
    assert info["names"] == {0: "can", 1: "bowl", 2: "cup", 3: "trash_bin", 4: "sink", 5: "other_vessel"}


def test_decode_yolo_seg_masks_and_aux_class_rejection():
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    _, meta = letterbox_preprocess(bgr, input_hw=(800, 800), dtype=np.float16)
    names = {0: "can", 1: "bowl", 2: "cup", 3: "trash_bin", 4: "sink", 5: "other_vessel"}
    preds = np.zeros((1, 42, 13125), dtype=np.float16)
    # Candidate 0: bowl at center (400, 400) in 800x800
    preds[0, :10, 0] = [400.0, 400.0, 120.0, 100.0, 0.02, 0.92, 0.01, 0.01, 0.01, 0.01]
    preds[0, 10, 0] = 5.0  # strong positive weight on prototype 0
    # Candidate 1: non-target vessel where 6th aux class 'other_vessel' wins over 'cup' (0.94 vs 0.80)
    # Must suppress 'cup' via argmax AND be completely excluded from returned detections!
    preds[0, :10, 1] = [200.0, 350.0, 100.0, 100.0, 0.01, 0.02, 0.80, 0.01, 0.01, 0.94]
    preds[0, 10, 1] = 5.0
    # Candidate 2: trash_bin (class 3) should survive
    preds[0, :10, 2] = [600.0, 400.0, 110.0, 140.0, 0.01, 0.01, 0.01, 0.91, 0.02, 0.01]
    preds[0, 10, 2] = 5.0

    protos = np.full((1, 32, 200, 200), -2.0, dtype=np.float16)
    protos[0, 0, 85:115, 85:115] = 2.0
    protos[0, 0, 85:115, 135:165] = 2.0

    dets = decode_yolo_seg_output(
        preds, protos, meta, names, conf_threshold=0.75, ignore_classes=("other_vessel", "other_vessels")
    )
    assert len(dets) == 2
    assert {d.class_name for d in dets} == {"bowl", "trash_bin"}
    bowl = next(d for d in dets if d.class_name == "bowl")
    assert bowl.mask is not None
    assert bowl.mask.shape == (480, 640)
    assert np.count_nonzero(bowl.mask) > 500
    assert not bool(bowl.mask[10, 10])
    vis = draw_detections(bgr, dets, fps=20.0, backend_label="TensorRT", model_label="yolo11m_seg_6class_v5_aux")
    assert vis.shape == bgr.shape
    assert int(vis.sum()) > 0

    # Per-class confidence override: bowl at 0.62 passes with bowl=0.58, while can at 0.71 stays rejected by 0.75
    preds2 = np.zeros((1, 42, 64), dtype=np.float16)
    preds2[0, :10, 0] = [400.0, 400.0, 120.0, 120.0, 0.01, 0.62, 0.01, 0.01, 0.01, 0.01]  # bowl 0.62
    preds2[0, 10, 0] = 5.0
    preds2[0, :10, 1] = [200.0, 350.0, 80.0, 100.0, 0.71, 0.01, 0.01, 0.01, 0.01, 0.01]   # can 0.71
    preds2[0, 10, 1] = 5.0
    dets2 = decode_yolo_seg_output(
        preds2, protos, meta, names, conf_threshold=0.75, class_conf_thresholds={"bowl": 0.58}
    )
    assert [d.class_name for d in dets2] == ["bowl"]


def test_decode_semantic_seg_output():
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    _, meta = letterbox_preprocess(bgr, input_hw=(512, 512), dtype=np.float16)
    names = {0: "background", 1: "can", 2: "bowl", 3: "cup"}
    logits = np.zeros((1, 4, 512, 512), dtype=np.float16)
    logits[0, 0, :, :] = 4.0  # background everywhere
    # Strong 'cup' (class 3) patch inside valid letterbox region
    logits[0, 0, 200:260, 200:260] = -4.0
    logits[0, 3, 200:260, 200:260] = 6.0

    dets = decode_semantic_seg_output(logits, meta, names, conf_threshold=0.75)
    assert len(dets) == 1
    assert dets[0].class_name == "cup"
    assert dets[0].mask is not None and dets[0].mask.shape == (480, 640)
    assert dets[0].score > 0.95


def test_multiclass_decode_3class_layout():
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    _, meta = letterbox_preprocess(bgr, input_hw=(640, 640), dtype=np.float16)
    names = {0: "can", 1: "bowl", 2: "cup"}
    raw = np.zeros((1, 7, 8400), dtype=np.float16)
    # Overlapping 'can' and 'bowl' should BOTH survive class-aware NMS:
    raw[0, :, 0] = [320.0, 320.0, 100.0, 80.0, 0.91, 0.05, 0.02]  # can
    raw[0, :, 1] = [322.0, 320.0, 100.0, 80.0, 0.04, 0.85, 0.03]  # bowl
    # Separate 'cup' right above 0.75 threshold + one below 0.75:
    raw[0, :, 2] = [100.0, 180.0, 40.0, 40.0, 0.01, 0.02, 0.78]   # cup
    raw[0, :, 3] = [500.0, 300.0, 40.0, 40.0, 0.70, 0.10, 0.05]   # below default 0.75

    dets = decode_yolo_output(raw, meta, names)
    assert [d.class_name for d in dets] == ["can", "bowl", "cup"]


def test_letterbox_and_decode_standard_layout_with_nms():
    # 640x480 image -> letterboxed to 640x640 with scale=1.0, pad_y=80
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, meta = letterbox_preprocess(bgr, input_hw=(640, 640), dtype=np.float16)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float16
    assert abs(meta.scale - 1.0) < 1e-6
    assert meta.pad_x == 0.0 and meta.pad_y == 80.0

    # Build synthetic [1, 5, 8400] output (same layout as yolo26s_fp16.onnx):
    # two overlapping boxes (one should be suppressed by NMS) + one separate box.
    raw = np.zeros((1, 5, 8400), dtype=np.float16)
    # Candidate 0: center (320, 240+80=320), size 100x80 -> orig [270, 200, 370, 280], score 0.92
    raw[0, :, 0] = [320.0, 320.0, 100.0, 80.0, 0.92]
    # Candidate 1: heavily overlapping duplicate, score 0.70 -> suppressed
    raw[0, :, 1] = [325.0, 322.0, 100.0, 80.0, 0.70]
    # Candidate 2: separate box at (100, 180) in 640x640 -> orig cy=100, score 0.60
    raw[0, :, 2] = [100.0, 180.0, 40.0, 40.0, 0.60]
    # Candidate 3: below threshold
    raw[0, :, 3] = [500.0, 300.0, 40.0, 40.0, 0.20]

    dets = decode_yolo_output(raw, meta, {0: "soda_can"}, conf_threshold=0.35, iou_threshold=0.45)
    assert len(dets) == 2
    assert dets[0].class_name == "soda_can"
    assert abs(dets[0].score - 0.92) < 1e-2
    assert abs(dets[0].x1 - 270.0) < 1.0 and abs(dets[0].y1 - 200.0) < 1.0
    assert abs(dets[0].x2 - 370.0) < 1.0 and abs(dets[0].y2 - 280.0) < 1.0
    assert abs(dets[1].cx - 100.0) < 1.0 and abs(dets[1].cy - 100.0) < 1.0


def test_decode_end2end_layout():
    bgr = np.zeros((640, 640, 3), dtype=np.uint8)
    _, meta = letterbox_preprocess(bgr, input_hw=(640, 640), dtype=np.float32)
    raw = np.zeros((1, 300, 6), dtype=np.float32)
    raw[0, 0] = [50.0, 60.0, 150.0, 260.0, 0.88, 0.0]
    dets = decode_yolo_output(raw, meta, {0: "soda_can"}, conf_threshold=0.5)
    assert len(dets) == 1
    assert dets[0].class_id == 0
    assert (dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2) == (50.0, 60.0, 150.0, 260.0)


def test_vram_workspace_selection_and_cache_path():
    # Unknown VRAM -> safest 256 MiB
    assert choose_workspace_mb(0, 0) == 256
    # Jetson Orin Nano 4 GB -> 256 MiB
    assert choose_workspace_mb(4096, 3200) == 256
    # RTX 2070 8 GB / Orin Nano 8 GB -> 512 MiB
    assert choose_workspace_mb(8192, 7400) == 512
    # Orin NX 16 GB / high-VRAM GPU -> 1024 MiB
    assert choose_workspace_mb(16384, 13000) == 1024
    # Explicit override respected
    assert choose_workspace_mb(8192, 7400, explicit_mb=384) == 384

    rtx = DeviceMemoryInfo("NVIDIA GeForce RTX 2070", 8192, 7500, is_jetson=False)
    orin = DeviceMemoryInfo("Orin", 8192, 6500, is_jetson=True)
    p_rtx = default_engine_cache_path(Path("yolo26s_fp16.onnx"), rtx, "10.3.0", True, 512, cache_dir="/tmp/c")
    p_orin = default_engine_cache_path(Path("yolo26s_fp16.onnx"), orin, "10.3.0", True, 512, cache_dir="/tmp/c")
    assert p_rtx != p_orin
    assert p_rtx.suffix == ".engine"


def test_image_depth_and_3d_projection_without_cv_bridge():
    @dataclass
    class FakeImage:
        header: object = None
        height: int = 0
        width: int = 0
        encoding: str = ""
        is_bigendian: int = 0
        step: int = 0
        data: bytes = b""

    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200  # R channel
    msg = FakeImage(height=10, width=20, encoding="rgb8", step=60, data=rgb.tobytes())
    bgr = image_msg_to_bgr(msg)
    assert bgr.shape == (10, 20, 3)
    assert int(bgr[0, 0, 2]) == 200 and int(bgr[0, 0, 0]) == 0

    back = bgr_to_image_msg(bgr, header="hdr", msg_cls=FakeImage)
    assert back.encoding == "bgr8" and back.step == 60 and len(back.data) == 600

    # 16UC1 depth (mm) -> metres + 3D projection ignoring zeros
    depth_mm = np.full((480, 640), 1500, dtype=np.uint16)
    depth_mm[200:220, 300:310] = 0  # missing depth pixels inside bbox
    dmsg = FakeImage(height=480, width=640, encoding="16UC1", step=640 * 2, data=depth_mm.tobytes())
    depth_m = depth_msg_to_meters(dmsg)
    assert abs(float(depth_m[0, 0]) - 1.5) < 1e-4

    det = Detection(0, "soda_can", 0.9, 280.0, 200.0, 360.0, 280.0)
    pos = project_bbox_to_3d(det, depth_m, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    assert pos is not None
    assert abs(pos[0]) < 1e-4 and abs(pos[1]) < 1e-4 and abs(pos[2] - 1.5) < 1e-4

    vis = draw_detections(np.zeros((480, 640, 3), dtype=np.uint8), [det], fps=55.0)
    assert vis.shape == (480, 640, 3)
