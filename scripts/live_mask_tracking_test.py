"""
Seed SAM 3.1 with an initial binary mask on one frame, then propagate it through a video.

Usage:
  python3 scripts/live_mask_tracking_test.py \
    --video /path/to/video.mp4 \
    --mask /path/to/frame0_mask.png \
    --frame-index 0 \
    --output-dir /tmp/sam3_mask_tracking
"""

import argparse
import gc
import os
import queue
import shutil
import sys
import time
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# Allow running the script directly via `python scripts/live_mask_tracking_test.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sam3.model_builder import build_sam3_predictor


def ensure_clean_dir(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def get_video_metadata(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0:
        source_fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return source_fps, frame_count


class VideoFrameReader:
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {video_path}")
        self.next_frame_idx = 0

    def read(self, frame_idx):
        if frame_idx < 0:
            return None
        if frame_idx != self.next_frame_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.next_frame_idx = frame_idx
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.next_frame_idx = frame_idx + 1
        return frame

    def close(self):
        self.cap.release()


class CameraFrameSource:
    """
    Capture camera frames on a background thread and keep only the newest sampled
    frame in a small queue so we can prefer low latency over backlog.
    """

    def __init__(
        self,
        camera_index,
        sample_every=1,
        output_size=None,
        capture_width=None,
        capture_height=None,
        capture_fps=None,
        queue_size=1,
    ):
        self.camera_index = camera_index
        self.sample_every = max(1, int(sample_every))
        self.output_size = output_size
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}")

        if capture_width is not None and capture_width > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(capture_width))
        if capture_height is not None and capture_height > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(capture_height))
        if capture_fps is not None and capture_fps > 0:
            self.cap.set(cv2.CAP_PROP_FPS, float(capture_fps))

        self.queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self.stop_event = threading.Event()
        self.closed = False
        self.raw_frame_idx = 0
        self.working_frame_idx = 0
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _put_latest(self, item):
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            self.queue.put_nowait(item)

    def _capture_loop(self):
        while not self.stop_event.is_set():
            ok, frame_bgr = self.cap.read()
            if not ok:
                break

            if self.raw_frame_idx % self.sample_every == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if self.output_size is not None:
                    frame_rgb = cv2.resize(
                        frame_rgb,
                        (self.output_size, self.output_size),
                        interpolation=cv2.INTER_AREA,
                    )
                self._put_latest((self.working_frame_idx, frame_rgb))
                self.working_frame_idx += 1

            self.raw_frame_idx += 1

        self.closed = True

    def read(self, timeout=0.1):
        try:
            item = self.queue.get(timeout=timeout)
            while True:
                try:
                    item = self.queue.get_nowait()
                except queue.Empty:
                    break
            return item
        except queue.Empty:
            if self.closed:
                return None
            return None

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


def export_frame_indices(video_path, output_dir, frame_indices):
    ensure_clean_dir(output_dir)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    written = 0
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        out_path = os.path.join(output_dir, f"{written:05d}.jpg")
        cv2.imwrite(out_path, frame)
        written += 1
    cap.release()

    if written == 0:
        raise RuntimeError(
            "No frames were written. Check the requested frame range and stride."
        )
    return written


def export_sampled_frames(video_path, output_dir, start_frame, end_frame, frame_stride):
    frame_indices = list(range(start_frame, end_frame + 1, frame_stride))
    written = export_frame_indices(video_path, output_dir, frame_indices)
    print(
        f"Exported {written} sampled frames to {output_dir} "
        f"from source range [{start_frame}, {end_frame}] stride={frame_stride}"
    )
    return written


def load_binary_mask(mask_path):
    mask = np.array(Image.open(mask_path).convert("L"))
    return (mask > 127).astype(np.float32)


def overlay_mask(frame_bgr, mask, color=(0, 255, 0), alpha=0.45):
    out = frame_bgr.copy().astype(np.float32)
    mask_bool = mask.astype(bool)
    color_arr = np.array(color, dtype=np.float32)
    out[mask_bool] = out[mask_bool] * (1.0 - alpha) + color_arr * alpha
    return out.astype(np.uint8)


def build_video_writer(output_path, fps, frame_shape):
    height, width = frame_shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_path}")
    return writer


def clear_torch_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def extract_mask_for_object(outputs, obj_id):
    obj_ids = outputs.get("out_obj_ids", [])
    masks = outputs.get("out_binary_masks", [])
    for idx, candidate_obj_id in enumerate(obj_ids):
        if int(candidate_obj_id) != obj_id:
            continue
        mask = masks[idx]
        if mask.ndim == 3:
            mask = mask[0]
        return mask.astype(np.float32)
    return None


def iter_chunk_ranges(total_frames, chunk_size, chunk_overlap):
    if chunk_size is None or chunk_size <= 0 or chunk_size >= total_frames:
        yield 0, total_frames
        return

    if chunk_overlap < 0:
        raise RuntimeError("--chunk-overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise RuntimeError("--chunk-overlap must be smaller than --chunk-size")

    start = 0
    step = chunk_size - chunk_overlap
    while start < total_frames:
        end = min(total_frames, start + chunk_size)
        yield start, end
        if end >= total_frames:
            break
        start += step


def run_window_tracking_session(
    predictor,
    window_frames,
    seed_mask,
    obj_id,
    seed_frame_index=0,
    offload_video_to_cpu=True,
    max_frame_num_to_track=None,
):
    """
    Run a single window through SAM 3.1 and return the masks keyed by local frame idx.
    The window can be a temporary image-folder path or a list of PIL images.
    """
    if max_frame_num_to_track is None:
        if isinstance(window_frames, str) and os.path.isdir(window_frames):
            max_frame_num_to_track = len(
                [
                    name
                    for name in os.listdir(window_frames)
                    if os.path.splitext(name)[-1].lower()
                    in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
                ]
            )
        else:
            max_frame_num_to_track = len(window_frames)

    response = predictor.handle_request(
        {
            "type": "start_session",
            "resource_path": window_frames,
            "offload_video_to_cpu": offload_video_to_cpu,
        }
    )
    session_id = response["session_id"]

    try:
        predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": seed_frame_index,
                "obj_id": obj_id,
                "mask": torch.as_tensor(seed_mask, dtype=torch.float32),
            }
        )

        window_masks = {}
        for response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "forward",
                "start_frame_index": 0,
                "max_frame_num_to_track": max_frame_num_to_track,
            }
        ):
            local_frame_idx = response["frame_index"]
            outputs = response["outputs"]
            obj_mask = extract_mask_for_object(outputs, obj_id)
            if obj_mask is not None:
                window_masks[local_frame_idx] = obj_mask

        return window_masks
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
        clear_torch_memory()


def main():
    run_start_time = time.perf_counter()

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None, help="Path to video file")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Optional live camera index. If set, the script streams from camera instead of video.",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=None,
        help="Optional width hint for the live camera capture.",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=None,
        help="Optional height hint for the live camera capture.",
    )
    parser.add_argument(
        "--camera-fps",
        type=float,
        default=None,
        help="Optional FPS hint for the live camera capture.",
    )
    parser.add_argument("--mask", required=True, help="Path to binary mask image")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Inclusive source end frame for the working window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to propagate forward from the seed frame",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Use every Nth source frame inside the selected window",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional number of working frames per chunk",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=0,
        help="Number of working frames to overlap between adjacent chunks",
    )
    parser.add_argument("--obj-id", type=int, default=1)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="/tmp/sam3_mask_tracking")
    parser.add_argument(
        "--image-size",
        type=int,
        default=1008,
        help="Internal square resize used by SAM3. Lower this on small GPUs, e.g. 640 or 512.",
    )
    parser.add_argument(
        "--use-fa3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable FlashAttention 3 path. Keep this disabled on older GPUs such as RTX 2060.",
    )
    parser.add_argument(
        "--offload-video-to-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep preprocessed video frames on CPU instead of GPU during session init",
    )
    parser.add_argument(
        "--save-overlays",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save overlaid output as individual JPEG frames",
    )
    parser.add_argument(
        "--save-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save overlaid output as a single MP4 video",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile path for faster steady-state inference",
    )
    parser.add_argument(
        "--direction",
        choices=["forward", "backward", "both"],
        default="forward",
        help="Propagation direction. 'backward' tracks from seed frame to frame 0. "
             "'both' runs forward then backward in one call.",
    )
    parser.add_argument(
        "--save-masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save per-frame B&W mask JPEGs to <output-dir>/masks/",
    )
    parser.add_argument(
        "--save-frames-1080",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save every frame at 1920x1080 to <output-dir>/frames_1080/",
    )
    parser.add_argument(
        "--seed-masks",
        nargs="*",
        metavar="FRAME:MASK_PATH",
        default=[],
        help="Clean seed masks at specific frames, e.g. --seed-masks 600:mask_600.png 900:mask_900.png. "
             "These override carry-masks at chunk boundaries, preventing occlusion drift.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SAM 3.1 inference.")

    overlays_dir = os.path.join(args.output_dir, "overlays")
    overlay_video_path = os.path.join(args.output_dir, "overlay.mp4")
    masks_dir = os.path.join(args.output_dir, "masks")
    frames_1080_dir = os.path.join(args.output_dir, "frames_1080")
    sampled_frames_dir = os.path.join(args.output_dir, "sampled_frames")
    if args.save_masks:
        os.makedirs(masks_dir, exist_ok=True)
    if args.save_frames_1080:
        os.makedirs(frames_1080_dir, exist_ok=True)
    chunk_frames_root = os.path.join(args.output_dir, "chunk_frames")
    use_camera_stream = args.camera_index is not None
    if use_camera_stream and args.chunk_size is None:
        args.chunk_size = 8
    if use_camera_stream and args.chunk_overlap == 0 and args.chunk_size > 1:
        args.chunk_overlap = args.chunk_size - 1
    if args.frame_index < 0:
        raise RuntimeError("--frame-index must be >= 0")
    if args.image_size <= 0:
        raise RuntimeError("--image-size must be >= 1")
    if args.frame_stride <= 0:
        raise RuntimeError("--frame-stride must be >= 1")
    if not use_camera_stream and not args.video:
        raise RuntimeError("--video is required when not using --camera-index")
    if args.save_overlays:
        ensure_clean_dir(overlays_dir)

    predictor = build_sam3_predictor(
        version="sam3.1",
        checkpoint_path=args.checkpoint,
        compile=args.compile,
        use_fa3=args.use_fa3,
        image_size=args.image_size,
    )
    seed_mask = torch.from_numpy(load_binary_mask(args.mask))

    # Parse --seed-masks FRAME:PATH pairs into a dict {frame_idx: mask_tensor}
    checkpoint_masks = {}
    for entry in (args.seed_masks or []):
        parts = entry.split(":", 1)
        if len(parts) != 2:
            raise ValueError(f"--seed-masks entry must be FRAME:PATH, got: {entry!r}")
        frame_idx, mask_path = int(parts[0]), parts[1]
        checkpoint_masks[frame_idx] = torch.from_numpy(load_binary_mask(mask_path))
        print(f"[seed] checkpoint mask at frame {frame_idx}: {mask_path}")

    propagation_start_time = time.perf_counter()
    propagated_frame_count = 0
    video_writer = None
    frame_reader = None
    camera_source = None
    carry_masks = {}
    last_mask_fallback = None
    last_emitted_working_idx = -1

    try:
        if use_camera_stream:
            camera_source = CameraFrameSource(
                camera_index=args.camera_index,
                sample_every=args.frame_stride,
                output_size=args.image_size,
                capture_width=args.camera_width,
                capture_height=args.camera_height,
                capture_fps=args.camera_fps,
            )
            source_fps = (
                args.camera_fps
                if args.camera_fps is not None and args.camera_fps > 0
                else camera_source.cap.get(cv2.CAP_PROP_FPS) or 30.0
            )
            if not source_fps or source_fps <= 0:
                source_fps = 30.0
            output_fps = source_fps / args.frame_stride
            window_overlap = max(0, min(args.chunk_overlap, args.chunk_size - 1))
            live_buffer = deque()
            live_buffer_indices = deque()

            print(
                f"Running live camera streaming on camera {args.camera_index} "
                f"with window_size={args.chunk_size}, overlap={window_overlap}, "
                f"sample_every={args.frame_stride}, image_size={args.image_size}"
            )

            while True:
                if args.max_frames is not None and propagated_frame_count >= args.max_frames:
                    break

                item = camera_source.read(timeout=0.1)
                if item is None:
                    if camera_source.closed:
                        break
                    continue

                working_frame_idx, frame_rgb = item
                live_buffer.append(frame_rgb)
                live_buffer_indices.append(working_frame_idx)

                if len(live_buffer) < args.chunk_size:
                    continue

                window_frames = list(live_buffer)[-args.chunk_size :]
                window_indices = list(live_buffer_indices)[-args.chunk_size :]

                seed_frame_local_idx = 0
                seed_mask_array = None
                seed_working_idx = window_indices[0]
                for local_idx, working_idx in enumerate(window_indices):
                    mask_to_seed = carry_masks.get(working_idx, None)
                    if mask_to_seed is not None:
                        seed_frame_local_idx = local_idx
                        seed_mask_array = mask_to_seed
                        seed_working_idx = working_idx
                        break

                if seed_mask_array is None:
                    if last_mask_fallback is not None:
                        seed_mask_array = last_mask_fallback
                    else:
                        seed_mask_array = seed_mask

                print(
                    f"Processing live window ending at working frame {window_indices[-1]} "
                    f"seeded from frame {seed_working_idx}"
                )
                window_pils = [Image.fromarray(frame_rgb) for frame_rgb in window_frames]
                window_masks = run_window_tracking_session(
                    predictor=predictor,
                    window_frames=window_pils,
                    seed_mask=seed_mask_array,
                    obj_id=args.obj_id,
                    seed_frame_index=seed_frame_local_idx,
                    offload_video_to_cpu=args.offload_video_to_cpu,
                    max_frame_num_to_track=len(window_pils),
                )

                if window_masks:
                    last_mask_fallback = window_masks[max(window_masks.keys())]

                for local_frame_idx in sorted(window_masks.keys()):
                    mask = window_masks[local_frame_idx]
                    working_idx = window_indices[local_frame_idx]
                    carry_masks[working_idx] = mask

                    if working_idx <= last_emitted_working_idx:
                        continue

                    overlay = cv2.cvtColor(window_frames[local_frame_idx], cv2.COLOR_RGB2BGR)
                    overlay = overlay_mask(overlay, mask)
                    if args.save_overlays:
                        out_path = os.path.join(overlays_dir, f"{working_idx:05d}.jpg")
                        cv2.imwrite(out_path, overlay)
                    if args.save_video:
                        if video_writer is None:
                            video_writer = build_video_writer(
                                overlay_video_path, output_fps, overlay.shape
                            )
                        video_writer.write(overlay)

                    propagated_frame_count += 1
                    last_emitted_working_idx = working_idx

                if window_overlap > 0:
                    live_buffer = deque(list(live_buffer)[-window_overlap:])
                    live_buffer_indices = deque(list(live_buffer_indices)[-window_overlap:])
                else:
                    live_buffer.clear()
                    live_buffer_indices.clear()

                keep_indices = set(live_buffer_indices)
                carry_masks = {
                    working_idx: mask
                    for working_idx, mask in carry_masks.items()
                    if working_idx in keep_indices
                }

                clear_torch_memory()
        else:
            source_fps, source_frame_count = get_video_metadata(args.video)
            if args.frame_index < 0:
                raise RuntimeError("--frame-index must be >= 0")
            if source_frame_count and args.frame_index >= source_frame_count:
                raise RuntimeError(
                    f"--frame-index {args.frame_index} is outside the video frame range {source_frame_count}"
                )
            end_frame = (
                args.end_frame
                if args.end_frame is not None
                else (source_frame_count - 1 if source_frame_count > 0 else args.frame_index)
            )
            if args.direction not in ("backward",):
                if end_frame < args.frame_index:
                    raise RuntimeError("--end-frame must be >= --frame-index")
                if source_frame_count and end_frame >= source_frame_count:
                    raise RuntimeError(
                        f"--end-frame {end_frame} is outside the video frame range {source_frame_count}"
                    )

            # Build frame index list based on direction
            if args.direction == "backward":
                # Reverse: from seed frame down to 0
                working_source_indices = list(
                    range(args.frame_index, -1, -args.frame_stride)
                )
            elif args.direction == "both":
                # Forward first, then backward (combined)
                fwd = list(range(args.frame_index, end_frame + 1, args.frame_stride))
                bwd = list(range(args.frame_index - args.frame_stride, -1, -args.frame_stride))
                working_source_indices = fwd + bwd
            else:
                working_source_indices = list(
                    range(args.frame_index, end_frame + 1, args.frame_stride)
                )
            if args.max_frames is not None:
                working_source_indices = working_source_indices[: args.max_frames]
            if len(working_source_indices) == 0:
                raise RuntimeError("No working frames selected after applying range and stride")

            use_chunking = args.chunk_size is not None and args.chunk_size > 0
            use_sampled_window = args.frame_stride > 1 or args.end_frame is not None
            if use_chunking:
                output_fps = source_fps / args.frame_stride
            elif use_sampled_window:
                existing = sorted(os.listdir(sampled_frames_dir)) if os.path.isdir(sampled_frames_dir) else []
                expected = len(range(args.frame_index, end_frame + 1, args.frame_stride))
                if len(existing) == expected:
                    print(f"[cache] reusing {len(existing)} already-extracted frames in {sampled_frames_dir}")
                    sampled_frame_count = len(existing)
                else:
                    sampled_frame_count = export_sampled_frames(
                        args.video,
                        sampled_frames_dir,
                        start_frame=args.frame_index,
                        end_frame=end_frame,
                        frame_stride=args.frame_stride,
                    )
                resource_path = sampled_frames_dir
                seed_frame_index = 0
                propagate_start_frame_index = 0
                propagate_max_frames = sampled_frame_count
                output_fps = source_fps / args.frame_stride
            else:
                resource_path = args.video
                seed_frame_index = args.frame_index
                propagate_start_frame_index = args.frame_index
                propagate_max_frames = args.max_frames
                output_fps = source_fps

            if args.save_overlays or args.save_video or args.save_masks or args.save_frames_1080:
                frame_reader = VideoFrameReader(args.video)

            if use_chunking:
                ensure_clean_dir(chunk_frames_root)
                chunk_ranges = list(
                    iter_chunk_ranges(
                        total_frames=len(working_source_indices),
                        chunk_size=args.chunk_size,
                        chunk_overlap=args.chunk_overlap,
                    )
                )
                print(
                    f"Running chunked propagation over {len(working_source_indices)} working frames "
                    f"with {len(chunk_ranges)} chunks (chunk_size={args.chunk_size}, overlap={args.chunk_overlap})"
                )

                for chunk_idx, (chunk_start, chunk_end) in enumerate(chunk_ranges):
                    clear_torch_memory()
                    chunk_source_indices = working_source_indices[chunk_start:chunk_end]
                    chunk_dir = os.path.join(chunk_frames_root, f"chunk_{chunk_idx:04d}")
                    export_frame_indices(args.video, chunk_dir, chunk_source_indices)

                    # Check if a clean checkpoint mask exists for any frame in this chunk.
                    # If so, use it instead of carry_masks to avoid occlusion drift.
                    chunk_checkpoint_mask = None
                    chunk_checkpoint_local_idx = None
                    chunk_checkpoint_source_frame = None
                    for local_idx, src_frame in enumerate(chunk_source_indices):
                        if src_frame in checkpoint_masks:
                            chunk_checkpoint_mask = checkpoint_masks[src_frame]
                            chunk_checkpoint_local_idx = local_idx
                            chunk_checkpoint_source_frame = src_frame
                            break

                    if chunk_idx == 0:
                        seed_for_chunk = seed_mask
                        seed_local_idx = 0
                        seed_global_working_idx = args.frame_index
                        print(
                            f"Seeded first chunk from source frame {args.frame_index}"
                        )
                    else:
                        seed_local_idx = None
                        seed_for_chunk = None
                        seed_global_working_idx = None

                        # Prefer clean checkpoint mask over carry mask
                        if chunk_checkpoint_mask is not None:
                            seed_local_idx = chunk_checkpoint_local_idx
                            seed_for_chunk = chunk_checkpoint_mask
                            seed_global_working_idx = chunk_start + chunk_checkpoint_local_idx
                            print(
                                f"[seed] chunk {chunk_idx}: using checkpoint mask at source frame {chunk_checkpoint_source_frame}"
                            )
                        else:
                            for global_working_idx in range(chunk_start, chunk_end):
                                mask_to_seed = carry_masks.get(global_working_idx, None)
                                if mask_to_seed is not None:
                                    seed_local_idx = global_working_idx - chunk_start
                                    seed_for_chunk = mask_to_seed
                                    seed_global_working_idx = global_working_idx
                                    break

                        if seed_for_chunk is None and last_mask_fallback is not None:
                            seed_local_idx = 0
                            seed_for_chunk = last_mask_fallback
                            seed_global_working_idx = chunk_start

                        if seed_for_chunk is None:
                            raise RuntimeError(
                                "Chunked propagation could not find any carry-over mask to seed the next chunk."
                            )

                        print(
                            f"Seeded chunk {chunk_idx} from overlap frame {seed_global_working_idx}"
                        )

                    chunk_masks = run_window_tracking_session(
                        predictor=predictor,
                        window_frames=chunk_dir,
                        seed_mask=seed_for_chunk,
                        obj_id=args.obj_id,
                        seed_frame_index=seed_local_idx,
                        offload_video_to_cpu=args.offload_video_to_cpu,
                        max_frame_num_to_track=len(chunk_source_indices),
                    )

                    if chunk_masks:
                        last_mask_fallback = chunk_masks[max(chunk_masks.keys())]

                    for local_frame_idx in sorted(chunk_masks.keys()):
                        global_working_idx = chunk_start + local_frame_idx
                        obj_mask = chunk_masks[local_frame_idx]
                        carry_masks[global_working_idx] = obj_mask

                        if global_working_idx <= last_emitted_working_idx:
                            continue

                        if frame_reader is not None:
                            source_frame_idx = working_source_indices[global_working_idx]
                            frame = frame_reader.read(source_frame_idx)
                            if frame is None:
                                continue

                            name = f"{source_frame_idx:05d}.jpg"

                            # 1080p frame export
                            if args.save_frames_1080:
                                fh, fw = frame.shape[:2]
                                if fw != 1920 or fh != 1080:
                                    f1080 = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
                                else:
                                    f1080 = frame
                                cv2.imwrite(os.path.join(frames_1080_dir, name), f1080,
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                            # B&W mask export
                            if args.save_masks and obj_mask is not None and obj_mask.any():
                                m = (obj_mask > 0.5).astype(np.uint8) * 255
                                m_1080 = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                                cv2.imwrite(os.path.join(masks_dir, name), m_1080,
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                            overlay = frame
                            if obj_mask is not None:
                                overlay = overlay_mask(overlay, obj_mask)

                            if args.save_overlays:
                                out_path = os.path.join(
                                    overlays_dir, f"{source_frame_idx:05d}.jpg"
                                )
                                cv2.imwrite(out_path, overlay)

                            if args.save_video:
                                if video_writer is None:
                                    video_writer = build_video_writer(
                                        overlay_video_path, output_fps, overlay.shape
                                    )
                                video_writer.write(overlay)

                        propagated_frame_count += 1
                        last_emitted_working_idx = global_working_idx

                    next_chunk_start = chunk_end
                    if chunk_idx + 1 < len(chunk_ranges):
                        next_chunk_start = chunk_ranges[chunk_idx + 1][0]
                    carry_masks = {
                        working_idx: chunk_masks[working_idx]
                        for working_idx in range(next_chunk_start, chunk_end)
                        if working_idx in chunk_masks
                    }
            else:
                clear_torch_memory()
                response = predictor.handle_request(
                    {
                        "type": "start_session",
                        "resource_path": resource_path,
                        "offload_video_to_cpu": args.offload_video_to_cpu,
                    }
                )
                session_id = response["session_id"]

                try:
                    predictor.handle_request(
                        {
                            "type": "add_prompt",
                            "session_id": session_id,
                            "frame_index": seed_frame_index,
                            "obj_id": args.obj_id,
                            "mask": seed_mask,
                        }
                    )
                    print(
                        f"Seeded object {args.obj_id} on source frame {args.frame_index} and starting propagation"
                    )

                    for response in predictor.handle_stream_request(
                        {
                            "type": "propagate_in_video",
                            "session_id": session_id,
                            "propagation_direction": "forward",
                            "start_frame_index": propagate_start_frame_index,
                            "max_frame_num_to_track": propagate_max_frames,
                        }
                    ):
                        frame_idx = response["frame_index"]
                        outputs = response["outputs"]
                        obj_mask = extract_mask_for_object(outputs, args.obj_id)

                        if frame_reader is not None:
                            if use_sampled_window:
                                source_frame_idx = working_source_indices[frame_idx]
                            else:
                                source_frame_idx = frame_idx
                            frame = frame_reader.read(source_frame_idx)
                            if frame is None:
                                continue

                            name = f"{source_frame_idx:05d}.jpg"

                            # 1080p frame export
                            if args.save_frames_1080:
                                fh, fw = frame.shape[:2]
                                if fw != 1920 or fh != 1080:
                                    f1080 = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
                                else:
                                    f1080 = frame
                                cv2.imwrite(os.path.join(frames_1080_dir, name), f1080,
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                            # B&W mask export
                            if args.save_masks and obj_mask is not None and obj_mask.any():
                                m = (obj_mask > 0.5).astype(np.uint8) * 255
                                m_1080 = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                                cv2.imwrite(os.path.join(masks_dir, name), m_1080,
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                            overlay = frame
                            if obj_mask is not None:
                                overlay = overlay_mask(overlay, obj_mask)

                            if args.save_overlays:
                                out_path = os.path.join(
                                    overlays_dir, f"{source_frame_idx:05d}.jpg"
                                )
                                cv2.imwrite(out_path, overlay)

                            if args.save_video:
                                if video_writer is None:
                                    video_writer = build_video_writer(
                                        overlay_video_path, output_fps, overlay.shape
                                    )
                                video_writer.write(overlay)

                        propagated_frame_count += 1
                finally:
                    predictor.handle_request(
                        {"type": "close_session", "session_id": session_id}
                    )
                    clear_torch_memory()
    finally:
        if video_writer is not None:
            video_writer.release()
        if frame_reader is not None:
            frame_reader.close()
        if camera_source is not None:
            camera_source.close()

    propagation_elapsed_sec = time.perf_counter() - propagation_start_time
    total_elapsed_sec = time.perf_counter() - run_start_time
    propagation_fps = (
        propagated_frame_count / propagation_elapsed_sec
        if propagation_elapsed_sec > 0
        else 0.0
    )
    end_to_end_fps = (
        propagated_frame_count / total_elapsed_sec if total_elapsed_sec > 0 else 0.0
    )

    if args.save_overlays:
        print(f"Wrote overlay frames to {overlays_dir}")
    if args.save_video:
        print(f"Wrote overlay video to {overlay_video_path}")
    print(
        f"Processed {propagated_frame_count} propagated frames in {propagation_elapsed_sec:.2f}s"
    )
    print(f"Propagation FPS: {propagation_fps:.2f}")
    print(f"End-to-end FPS: {end_to_end_fps:.2f}")


if __name__ == "__main__":
    main()
