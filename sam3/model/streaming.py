# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

"""
Low-latency streaming helpers for SAM 3 / 3.1.

These utilities wrap the existing session-based video predictor with a small
rolling window so callers can push frames as they arrive from an external
camera pipeline, OpenCV, video files, or JPEG frame folders.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class StreamPrediction:
    """A single per-frame prediction emitted by a streaming window."""

    frame_index: int
    mask: Optional[np.ndarray]
    metadata: Dict


def _mask_to_numpy(mask) -> np.ndarray:
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    return np.asarray(mask, dtype=np.float32)


def _resize_image(image: Image.Image, image_size: Optional[int]) -> Image.Image:
    if image_size is None:
        return image
    if image_size <= 0:
        raise ValueError("image_size must be > 0 when provided")
    resampling = getattr(Image, "Resampling", Image)
    return image.resize((image_size, image_size), resampling.BICUBIC)


def _frame_to_pil(
    frame,
    frame_format: str = "bgr",
    image_size: Optional[int] = None,
) -> Image.Image:
    if isinstance(frame, Image.Image):
        return _resize_image(frame.convert("RGB"), image_size)

    if not isinstance(frame, np.ndarray):
        raise TypeError(
            f"Unsupported frame type {type(frame)!r}; expected numpy array or PIL image"
        )
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"Expected an HxWx3 frame, got shape {frame.shape if hasattr(frame, 'shape') else None}"
        )

    if frame_format == "bgr":
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    elif frame_format == "rgb":
        pass
    else:
        raise ValueError(f"Unsupported frame_format={frame_format!r}")

    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return _resize_image(Image.fromarray(frame), image_size)


def _extract_mask_for_object(outputs, obj_id):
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


class Sam3RollingWindowStreamer:
    """
    Push-based streaming wrapper around the session-based video predictor.

    Workflow:
    1. Create the streamer with a predictor and a seed mask.
    2. Call `prime(...)` with the first frame you want to track.
    3. Call `push_frame(...)` for each subsequent frame as it arrives.
    4. Call `finalize()` once the stream ends to process the tail of the buffer.

    The streamer only keeps a small overlap window in memory, which helps bound
    latency and memory usage when frames arrive faster than the model can process.
    """

    def __init__(
        self,
        predictor,
        seed_mask,
        obj_id: int = 1,
        window_size: int = 8,
        window_overlap: Optional[int] = None,
        offload_video_to_cpu: bool = True,
        image_size: Optional[int] = None,
    ):
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        if window_overlap is None:
            window_overlap = max(0, window_size - 1)
        if window_overlap < 0:
            raise ValueError("window_overlap must be >= 0")
        if window_overlap >= window_size:
            raise ValueError("window_overlap must be smaller than window_size")

        self.predictor = predictor
        self.obj_id = obj_id
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.offload_video_to_cpu = offload_video_to_cpu
        self.image_size = image_size
        self.seed_mask = _mask_to_numpy(seed_mask)

        self._buffer_frames: Deque[Image.Image] = deque()
        self._buffer_indices: Deque[int] = deque()
        self._carry_masks: Dict[int, np.ndarray] = {}
        self._last_mask_fallback: Optional[np.ndarray] = None
        self._last_emitted_frame_index = -1
        self._next_frame_index = 0
        self._primed = False

    def reset(self, seed_mask=None):
        """Clear stream state so the object can be reused for a new segment."""
        if seed_mask is not None:
            self.seed_mask = _mask_to_numpy(seed_mask)
        self._buffer_frames.clear()
        self._buffer_indices.clear()
        self._carry_masks.clear()
        self._last_mask_fallback = None
        self._last_emitted_frame_index = -1
        self._next_frame_index = 0
        self._primed = False

    def prime(self, seed_frame, frame_index: int = 0, frame_format: str = "bgr"):
        """
        Prime the stream with the first frame containing the seed mask.

        The frame will stay in the window buffer until enough later frames arrive
        to reach `window_size`.
        """
        self._buffer_frames.clear()
        self._buffer_indices.clear()
        self._carry_masks.clear()
        self._last_mask_fallback = None
        self._last_emitted_frame_index = -1
        self._buffer_frames.append(
            _frame_to_pil(
                seed_frame,
                frame_format=frame_format,
                image_size=self.image_size,
            )
        )
        self._buffer_indices.append(frame_index)
        self._next_frame_index = frame_index + 1
        self._primed = True

    def push_frame(
        self,
        frame,
        frame_index: Optional[int] = None,
        frame_format: str = "bgr",
    ) -> List[StreamPrediction]:
        """
        Push one frame into the stream.

        Returns a list because a future implementation may emit more than one frame
        from a single window. In the current rolling-window mode, this is usually
        either empty or a single newest prediction.
        """
        if not self._primed:
            raise RuntimeError("Call prime(...) before pushing frames")

        if frame_index is None:
            frame_index = self._next_frame_index
        self._next_frame_index = frame_index + 1

        self._buffer_frames.append(
            _frame_to_pil(frame, frame_format=frame_format, image_size=self.image_size)
        )
        self._buffer_indices.append(frame_index)

        if len(self._buffer_frames) < self.window_size:
            return []

        return self._process_window(force=False)

    def push_frames(
        self,
        frames: Sequence,
        start_frame_index: Optional[int] = None,
        frame_format: str = "bgr",
    ) -> List[StreamPrediction]:
        """
        Push a batch of frames in order.

        This is a convenience wrapper around repeated `push_frame(...)` calls.
        """
        outputs: List[StreamPrediction] = []
        next_index = start_frame_index
        for frame in frames:
            outputs.extend(
                self.push_frame(
                    frame,
                    frame_index=next_index,
                    frame_format=frame_format,
                )
            )
            if next_index is not None:
                next_index += 1
        return outputs

    def finalize(self) -> List[StreamPrediction]:
        """
        Process the tail of the buffer and clear the streaming state.

        Use this at end-of-stream if you want predictions for the final partial
        window.
        """
        if not self._primed or not self._buffer_frames:
            self.reset()
            return []

        outputs = self._process_window(force=True)
        self.reset(seed_mask=self.seed_mask)
        return outputs

    def _process_window(self, force: bool) -> List[StreamPrediction]:
        if not self._buffer_frames:
            return []
        if not force and len(self._buffer_frames) < self.window_size:
            return []

        window_frames = list(self._buffer_frames)[-self.window_size :]
        window_indices = list(self._buffer_indices)[-self.window_size :]

        seed_frame_local_idx = 0
        seed_mask_array = None
        seed_working_idx = window_indices[0]
        for local_idx, working_idx in enumerate(window_indices):
            mask_to_seed = self._carry_masks.get(working_idx, None)
            if mask_to_seed is not None:
                seed_frame_local_idx = local_idx
                seed_mask_array = mask_to_seed
                seed_working_idx = working_idx
                break

        if seed_mask_array is None:
            if self._last_mask_fallback is not None:
                seed_mask_array = self._last_mask_fallback
            else:
                seed_mask_array = self.seed_mask

        window_masks = self._run_window_session(
            window_frames=window_frames,
            seed_mask=seed_mask_array,
            seed_frame_index=seed_frame_local_idx,
        )

        if window_masks:
            self._last_mask_fallback = window_masks[max(window_masks.keys())]

        emitted: List[StreamPrediction] = []
        for local_frame_idx in sorted(window_masks.keys()):
            mask = window_masks[local_frame_idx]
            working_idx = window_indices[local_frame_idx]
            self._carry_masks[working_idx] = mask

            if working_idx <= self._last_emitted_frame_index:
                continue

            emitted.append(
                StreamPrediction(
                    frame_index=working_idx,
                    mask=mask,
                    metadata={
                        "seeded_from_frame_index": seed_working_idx,
                        "window_frame_indices": window_indices,
                    },
                )
            )
            self._last_emitted_frame_index = working_idx

        self._prune_state(window_indices)
        return emitted

    def _run_window_session(self, window_frames, seed_mask, seed_frame_index):
        response = self.predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": window_frames,
                "offload_video_to_cpu": self.offload_video_to_cpu,
            }
        )
        session_id = response["session_id"]

        try:
            self.predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": seed_frame_index,
                    "obj_id": self.obj_id,
                    "mask": torch.as_tensor(seed_mask, dtype=torch.float32),
                }
            )

            window_masks = {}
            for response in self.predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": 0,
                    "max_frame_num_to_track": len(window_frames),
                }
            ):
                local_frame_idx = response["frame_index"]
                outputs = response["outputs"]
                obj_mask = _extract_mask_for_object(outputs, self.obj_id)
                if obj_mask is not None:
                    window_masks[local_frame_idx] = obj_mask

            return window_masks
        finally:
            self.predictor.handle_request({"type": "close_session", "session_id": session_id})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _prune_state(self, keep_indices):
        keep = set(keep_indices[-self.window_overlap :]) if self.window_overlap > 0 else set()
        if not keep:
            self._buffer_frames.clear()
            self._buffer_indices.clear()
            self._carry_masks = {
                idx: mask
                for idx, mask in self._carry_masks.items()
                if idx == self._last_emitted_frame_index
            }
            return

        self._buffer_frames = deque(
            frame
            for frame, idx in zip(self._buffer_frames, self._buffer_indices)
            if idx in keep
        )
        self._buffer_indices = deque(idx for idx in self._buffer_indices if idx in keep)
        self._carry_masks = {
            idx: mask for idx, mask in self._carry_masks.items() if idx in keep
        }
