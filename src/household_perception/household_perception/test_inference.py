#!/usr/bin/env python3
"""Standalone YOLO26s TensorRT test inference & benchmark CLI (RTX 2070 / Jetson Orin).

Works without ROS 2 running so you can verify engine build, VRAM budget, latency,
and real camera/image detections on any NVIDIA target before launching the robot.

Examples:
    # 1. Pure GPU benchmark (synthetic 640x640 frames, measures build time + p50/p95 ms + FPS):
    ros2 run household_perception test_yolo_trt --source benchmark --iters 100

    # 2. Single image or directory of images:
    ros2 run household_perception test_yolo_trt --source test.jpg --save-dir /tmp/yolo_out

    # 3. Live USB webcam or video file:
    ros2 run household_perception test_yolo_trt --source 0 --show
    ros2 run household_perception test_yolo_trt --source clip.mp4 --save-dir /tmp/yolo_out
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from household_perception.postprocess import draw_detections
from household_perception.trt_engine import YoloTensorRTDetector, default_weights_path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test YOLO26s TensorRT inference on NVIDIA GPUs.")
    parser.add_argument(
        "--source",
        type=str,
        default="benchmark",
        help="'benchmark', image path, image directory, video path, or camera index (e.g. '0').",
    )
    parser.add_argument("--onnx", type=Path, default=default_weights_path(), help="Path to yolo11m_seg_6class_v5_aux_fp16.onnx.")
    parser.add_argument("--engine", type=Path, default=None, help="Optional explicit .engine path.")
    parser.add_argument(
        "--backend",
        choices=("tensorrt", "onnxruntime", "auto"),
        default="auto",
        help="Inference backend (default: auto -> TensorRT if available, else ONNX Runtime).",
    )
    parser.add_argument("--workspace-mb", type=int, default=0, help="TensorRT workspace MiB (0 = auto by VRAM).")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ID.")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 flag.")
    parser.add_argument("--conf", type=float, default=0.75, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument(
        "--ignore-classes",
        type=str,
        default="other_vessel,other_vessels",
        help="Comma-separated auxiliary/rejection classes to exclude from outputs and drawing.",
    )
    parser.add_argument("--max-fps", type=float, default=20.0, help="Max FPS for camera/video streams (0 = unlimited).")
    parser.add_argument("--iters", type=int, default=100, help="Number of iterations for --source benchmark.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations before measuring.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Save annotated image(s) or video here.")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window (press q / Esc to quit).")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _run_benchmark(det: YoloTensorRTDetector, iters: int) -> None:
    frame = np.random.default_rng(42).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    latencies_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        det.predict(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    print(
        f"Benchmark ({iters} frames, 640x480 -> {det.input_hw[1]}x{det.input_hw[0]}): "
        f"mean={mean_ms:.2f} ms ({1000.0 / mean_ms:.1f} FPS) | p50={p50_ms:.2f} ms | p95={p95_ms:.2f} ms"
    )


def _run_images(det: YoloTensorRTDetector, paths: list[Path], save_dir: Path | None, show: bool) -> None:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    for img_path in paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Cannot read image: {img_path}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        dets = det.predict(bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"{img_path.name}: {len(dets)} detections in {dt_ms:.2f} ms ({1000.0 / dt_ms:.1f} FPS)")
        for d in dets:
            print(f"  - {d.class_name} ({d.score:.3f}) bbox={[round(v, 1) for v in (d.x1, d.y1, d.x2, d.y2)]}")
        vis = draw_detections(bgr, dets, fps=1000.0 / dt_ms, backend_label=det.backend_name, model_label=det.model_label)
        if save_dir is not None:
            out_path = save_dir / img_path.name
            cv2.imwrite(str(out_path), vis)
        if show:
            cv2.imshow("YOLO26s TensorRT Test", vis)
            if cv2.waitKey(0) in (27, ord("q")):
                break
    if show:
        cv2.destroyAllWindows()


def _run_stream(
    det: YoloTensorRTDetector,
    source: int | str,
    save_dir: Path | None,
    show: bool,
    max_fps: float = 20.0,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open video/camera source: {source}")

    writer = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if max_fps > 0.0:
            fps = min(fps, max_fps)
        out_vid = save_dir / ("camera_out.mp4" if isinstance(source, int) else f"{Path(source).stem}_out.mp4")
        writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"Saving annotated video to: {out_vid}")

    min_period = (1.0 / max_fps) if max_fps > 0.0 else 0.0
    frames = 0
    total_ms = 0.0
    last_loop = 0.0
    try:
        while True:
            t_loop = time.monotonic()
            ok, bgr = cap.read()
            if not ok:
                break
            if min_period > 0.0 and last_loop > 0.0 and (t_loop - last_loop) < min_period:
                time.sleep(min_period - (t_loop - last_loop))
                t_loop = time.monotonic()
            last_loop = t_loop

            t0 = time.perf_counter()
            dets = det.predict(bgr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            frames += 1
            total_ms += dt_ms
            fps_now = 1000.0 / max(dt_ms, 1e-3)
            if max_fps > 0.0:
                fps_now = min(fps_now, max_fps)
            if frames % 30 == 1:
                summary = ", ".join(f"{d.class_name}:{d.score:.2f}" for d in dets) or "none"
                print(f"frame {frames}: {dt_ms:.1f} ms ({fps_now:.1f} FPS) | {summary}")
            vis = draw_detections(bgr, dets, fps=fps_now, backend_label=det.backend_name, model_label=det.model_label)
            if writer is not None:
                writer.write(vis)
            if show:
                cv2.imshow("YOLO26s TensorRT Test", vis)
                if cv2.waitKey(1) in (27, ord("q")):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if frames:
        avg = total_ms / frames
        print(f"Processed {frames} frames: avg={avg:.2f} ms ({1000.0 / avg:.1f} FPS)")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_load = time.perf_counter()
    ignore_classes = [c.strip() for c in args.ignore_classes.split(",") if c.strip()]
    det = YoloTensorRTDetector(
        onnx_path=args.onnx,
        engine_path=args.engine,
        fp16=not args.fp32,
        workspace_mb=args.workspace_mb,
        device_id=args.device,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        ignore_classes=ignore_classes,
        backend=args.backend,
        verbose=args.verbose,
    )
    det.warmup(runs=args.warmup)
    dev = det.device_info
    print(f"Backend:   {det.backend_name}")
    print(f"GPU:       {dev.name} (total={dev.total_mb} MiB, free={dev.free_mb} MiB, jetson={dev.is_jetson})")
    print(f"Workspace: {det.workspace_mb} MiB | Engine: {det.engine_path or 'n/a'}")
    print(
        f"Classes:   {det.active_class_names} (ignored={list(det.ignore_classes)}) | "
        f"Init+warmup: {time.perf_counter() - t_load:.2f} s"
    )

    try:
        src = args.source
        if src == "benchmark":
            _run_benchmark(det, args.iters)
        elif src.isdigit():
            _run_stream(det, int(src), args.save_dir, args.show, max_fps=args.max_fps)
        else:
            path = Path(src).expanduser()
            if path.is_dir():
                imgs = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
                if not imgs:
                    sys.exit(f"No images found in {path}")
                _run_images(det, imgs, args.save_dir, args.show)
            elif path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                _run_images(det, [path], args.save_dir, args.show)
            elif path.is_file():
                _run_stream(det, str(path), args.save_dir, args.show, max_fps=args.max_fps)
            else:
                sys.exit(f"Source not found: {src}")
    finally:
        det.close()


if __name__ == "__main__":
    main(sys.argv[1:])
