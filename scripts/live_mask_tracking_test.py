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
import shutil
import sys
import time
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


def main():
    run_start_time = time.perf_counter()

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to video file")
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
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SAM 3.1 inference.")

    overlays_dir = os.path.join(args.output_dir, "overlays")
    overlay_video_path = os.path.join(args.output_dir, "overlay.mp4")
    sampled_frames_dir = os.path.join(args.output_dir, "sampled_frames")
    chunk_frames_root = os.path.join(args.output_dir, "chunk_frames")
    source_fps, source_frame_count = get_video_metadata(args.video)
    if args.frame_index < 0:
        raise RuntimeError("--frame-index must be >= 0")
    if args.image_size <= 0:
        raise RuntimeError("--image-size must be >= 1")
    if args.frame_stride <= 0:
        raise RuntimeError("--frame-stride must be >= 1")
    if source_frame_count and args.frame_index >= source_frame_count:
        raise RuntimeError(
            f"--frame-index {args.frame_index} is outside the video frame range {source_frame_count}"
        )
    end_frame = (
        args.end_frame
        if args.end_frame is not None
        else (source_frame_count - 1 if source_frame_count > 0 else args.frame_index)
    )
    if end_frame < args.frame_index:
        raise RuntimeError("--end-frame must be >= --frame-index")
    if source_frame_count and end_frame >= source_frame_count:
        raise RuntimeError(
            f"--end-frame {end_frame} is outside the video frame range {source_frame_count}"
        )
    if args.save_overlays:
        ensure_clean_dir(overlays_dir)

    working_source_indices = list(range(args.frame_index, end_frame + 1, args.frame_stride))
    if args.max_frames is not None:
        working_source_indices = working_source_indices[: args.max_frames]
    if len(working_source_indices) == 0:
        raise RuntimeError("No working frames selected after applying range and stride")

    use_chunking = args.chunk_size is not None and args.chunk_size > 0
    use_sampled_window = args.frame_stride > 1 or args.end_frame is not None
    if use_chunking:
        output_fps = source_fps / args.frame_stride
    elif use_sampled_window:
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

    predictor = build_sam3_predictor(
        version="sam3.1",
        checkpoint_path=args.checkpoint,
        compile=args.compile,
        use_fa3=args.use_fa3,
        image_size=args.image_size,
    )
    seed_mask = torch.from_numpy(load_binary_mask(args.mask))

    propagation_start_time = time.perf_counter()
    propagated_frame_count = 0
    video_writer = None
    frame_reader = None
    carry_masks = {}
    last_mask_fallback = None
    last_emitted_working_idx = -1

    try:
        if args.save_overlays or args.save_video:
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

                response = predictor.handle_request(
                    {
                        "type": "start_session",
                        "resource_path": chunk_dir,
                        "offload_video_to_cpu": args.offload_video_to_cpu,
                    }
                )
                session_id = response["session_id"]

                try:
                    if chunk_idx == 0:
                        predictor.handle_request(
                            {
                                "type": "add_prompt",
                                "session_id": session_id,
                                "frame_index": 0,
                                "obj_id": args.obj_id,
                                "mask": seed_mask,
                            }
                        )
                        print(
                            f"Seeded first chunk from source frame {args.frame_index}"
                        )
                    else:
                        seed_global_working_idx = None
                        seed_mask_array = None
                        for global_working_idx in range(chunk_start, chunk_end):
                            mask_to_seed = carry_masks.get(global_working_idx, None)
                            if mask_to_seed is not None:
                                seed_global_working_idx = global_working_idx
                                seed_mask_array = mask_to_seed
                                break

                        if seed_mask_array is None and last_mask_fallback is not None:
                            seed_global_working_idx = chunk_start
                            seed_mask_array = last_mask_fallback

                        if seed_mask_array is not None:
                            predictor.handle_request(
                                {
                                    "type": "add_prompt",
                                    "session_id": session_id,
                                    "frame_index": max(
                                        0, seed_global_working_idx - chunk_start
                                    ),
                                    "obj_id": args.obj_id,
                                    "mask": torch.from_numpy(seed_mask_array),
                                }
                            )
                            seeded_local_frames = 1
                        else:
                            seeded_local_frames = 0

                        if seeded_local_frames == 0:
                            raise RuntimeError(
                                "Chunked propagation could not find any carry-over mask to seed the next chunk."
                            )

                        print(
                            f"Seeded chunk {chunk_idx} from overlap frame {seed_global_working_idx}"
                        )

                    chunk_masks = {}
                    for response in predictor.handle_stream_request(
                        {
                            "type": "propagate_in_video",
                            "session_id": session_id,
                            "propagation_direction": "forward",
                            "start_frame_index": 0,
                            "max_frame_num_to_track": len(chunk_source_indices),
                        }
                    ):
                        local_frame_idx = response["frame_index"]
                        global_working_idx = chunk_start + local_frame_idx
                        outputs = response["outputs"]

                        obj_mask = extract_mask_for_object(outputs, args.obj_id)
                        if obj_mask is not None:
                            chunk_masks[global_working_idx] = obj_mask
                            last_mask_fallback = obj_mask

                        if global_working_idx <= last_emitted_working_idx:
                            continue

                        if frame_reader is not None:
                            source_frame_idx = working_source_indices[global_working_idx]
                            frame = frame_reader.read(source_frame_idx)
                            if frame is None:
                                continue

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
                finally:
                    predictor.handle_request(
                        {"type": "close_session", "session_id": session_id}
                    )
                    clear_torch_memory()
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
                predictor.handle_request({"type": "close_session", "session_id": session_id})
                clear_torch_memory()
    finally:
        if video_writer is not None:
            video_writer.release()
        if frame_reader is not None:
            frame_reader.close()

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
