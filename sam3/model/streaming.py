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


class Sam3PersistentStreamer:
    """
    Push-based streaming wrapper that maintains a single persistent session.

    Unlike Sam3RollingWindowStreamer which creates/destroys a session per window
    (~400ms overhead), this keeps one session alive and appends frames
    incrementally. The actual propagation is ~30-50ms per frame.

    Workflow:
    1. Create with a predictor and seed mask.
    2. Call prime() with the first frame — creates the session and adds the seed mask.
    3. Call push_frame() for each subsequent frame — appends and propagates.
    4. Call finalize() to close the session.
    """

    def __init__(
        self,
        predictor,
        seed_mask,
        obj_id: int = 1,
        offload_video_to_cpu: bool = True,
        image_size: Optional[int] = None,
        max_frames_in_memory: int = 16,
    ):
        self.predictor = predictor
        self.obj_id = obj_id
        self.offload_video_to_cpu = offload_video_to_cpu
        self.image_size = image_size
        self.seed_mask = _mask_to_numpy(seed_mask)
        self.max_frames_in_memory = max_frames_in_memory

        self._session_id: Optional[str] = None
        self._frame_count: int = 0
        self._frame_index_map: Dict[int, int] = {}  # local_idx -> caller's frame_index
        self._primed: bool = False

    def _pil_to_tensor(self, pil_img: Image.Image) -> torch.Tensor:
        """Convert a PIL image to the normalized float16 tensor format that SAM3 expects."""
        img_size = self.image_size or self.predictor.model.image_size
        img_np = np.array(pil_img.convert("RGB").resize((img_size, img_size)))
        img = torch.from_numpy(img_np / 255.0).permute(2, 0, 1).to(dtype=torch.float16)
        img_mean = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float16)[:, None, None]
        img_std = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float16)[:, None, None]
        img = (img - img_mean) / img_std
        return img

    def prime(self, seed_frame, frame_index: int = 0, frame_format: str = "bgr"):
        """Prime the stream: create a persistent session and seed with the first frame."""
        pil_frame = _frame_to_pil(seed_frame, frame_format=frame_format, image_size=self.image_size)

        resp = self.predictor.handle_request({
            "type": "start_session",
            "resource_path": [pil_frame],
            "offload_video_to_cpu": self.offload_video_to_cpu,
        })
        self._session_id = resp["session_id"]
        self._frame_count = 1
        self._frame_index_map = {0: frame_index}

        self.predictor.handle_request({
            "type": "add_prompt",
            "session_id": self._session_id,
            "frame_index": 0,
            "obj_id": self.obj_id,
            "mask": torch.as_tensor(self.seed_mask, dtype=torch.float32),
        })
        self._primed = True

    def _extend_session_state(self, state: dict, img_tensor: torch.Tensor) -> None:
        """Append a single frame to the multiplex model's inference state.

        Extends input_batch (NestedTensor + FindStage list), all per-frame
        arrays, AND any existing SAM2 tracker sub-states so that
        propagate_in_video can process the new frame index.
        """
        from sam3.model.data_misc import (
            BatchedPointer,
            FindStage,
            convert_my_tensors,
        )
        from sam3.model.sam3_multiplex_tracking import recursive_to

        device = state["device"]
        local_idx = state["num_frames"]

        # 1) Extend the image tensor inside NestedTensor
        input_batch = state["input_batch"]
        old_images = input_batch.img_batch.tensors
        new_frame = img_tensor.unsqueeze(0).to(old_images.device, dtype=old_images.dtype)
        input_batch.img_batch.tensors = torch.cat([old_images, new_frame], dim=0)

        # 2) Append a new FindStage for this frame index
        input_box_embedding_dim = 258
        input_points_embedding_dim = 257
        dummy_ptrs = BatchedPointer(
            stage_ids=[], query_ids=[], object_ids=[], ptr_mask=[], ptr_types=[]
        )
        new_stage = FindStage(
            img_ids=[local_idx],
            img_ids_np=np.array([local_idx]),
            text_ids=[0],
            input_boxes=[torch.zeros(input_box_embedding_dim)],
            input_boxes_before_embed=[torch.empty(0, 4)],
            input_boxes_mask=[torch.empty(0, dtype=torch.bool)],
            input_boxes_label=[torch.empty(0, dtype=torch.long)],
            input_points=[torch.empty(0, input_points_embedding_dim)],
            input_points_before_embed=[torch.empty(0, 3)],
            input_points_mask=[torch.empty(0)],
            ptrs=dummy_ptrs,
            ptrs_seg=dummy_ptrs,
            object_ids=[],
        )
        new_stage = convert_my_tensors(new_stage)
        new_stage = recursive_to(new_stage, device, non_blocking=True)
        input_batch.find_inputs.append(new_stage)
        input_batch.find_targets.append(None)
        if input_batch.find_metadatas is not None:
            input_batch.find_metadatas.append(None)

        # 3) Extend top-level per-frame arrays
        new_num_frames = local_idx + 1
        state["num_frames"] = new_num_frames
        state["previous_stages_out"].append(None)
        state["per_frame_raw_point_input"].append(None)
        state["per_frame_raw_box_input"].append(None)
        state["per_frame_visual_prompt"].append(None)
        state["per_frame_geometric_prompt"].append(None)
        state["per_frame_cur_step"].append(0)

        # 4) Extend SAM2 tracker sub-states so propagate_in_video
        #    knows the new frame exists
        for sam2_state in state.get("sam2_inference_states", []):
            sam2_state["num_frames"] = new_num_frames

    def push_frame(
        self,
        frame,
        frame_index: Optional[int] = None,
        frame_format: str = "bgr",
    ) -> List[StreamPrediction]:
        """Push one frame, propagate the mask, and return predictions."""
        if not self._primed:
            raise RuntimeError("Call prime() before pushing frames")

        local_idx = self._frame_count
        if frame_index is None:
            frame_index = local_idx
        self._frame_index_map[local_idx] = frame_index

        pil_frame = _frame_to_pil(frame, frame_format=frame_format, image_size=self.image_size)
        img_tensor = self._pil_to_tensor(pil_frame)

        # Extend session state with the new frame
        session = self.predictor._all_inference_states[self._session_id]
        state = session["state"]
        self._extend_session_state(state, img_tensor)
        self._frame_count += 1

        model = self.predictor.model
        tracker = model.tracker
        predictions = []

        with torch.inference_mode():
            # Run backbone to extract image features for the new frame
            model._prepare_backbone_feats(state, local_idx, reverse=False)

            # Propagate tracker on the new frame using existing memory
            for sam2_state in state.get("sam2_inference_states", []):
                output_dict = sam2_state["output_dict"]
                batch_size = tracker._get_obj_num(sam2_state)
                if batch_size == 0:
                    continue
                current_out, pred_masks = tracker._run_single_frame_inference(
                    inference_state=sam2_state,
                    output_dict=output_dict,
                    frame_idx=local_idx,
                    batch_size=batch_size,
                    is_init_cond_frame=False,
                    point_inputs=None,
                    mask_inputs=None,
                    reverse=False,
                    run_mem_encoder=True,
                )
                # Store output for future memory attention
                output_dict["non_cond_frame_outputs"][local_idx] = current_out
                sam2_state["frames_already_tracked"][local_idx] = {"reverse": False}

                # Extract mask at original video resolution
                _, video_res_masks = tracker._get_orig_video_res_output(
                    sam2_state, pred_masks
                )
                obj_ids = sam2_state["obj_ids"]
                binary_masks = (video_res_masks > 0.0).cpu().numpy()
                for idx, oid in enumerate(obj_ids):
                    if int(oid) != self.obj_id:
                        continue
                    mask = binary_masks[idx]
                    if mask.ndim == 3:
                        mask = mask[0]
                    predictions.append(StreamPrediction(
                        frame_index=frame_index,
                        mask=mask.astype(np.float32),
                        metadata={"local_frame_index": local_idx},
                    ))

        return predictions

    def finalize(self) -> List[StreamPrediction]:
        """Close the persistent session and clean up."""
        if self._session_id is not None:
            self.predictor.handle_request({
                "type": "close_session",
                "session_id": self._session_id,
            })
            self._session_id = None
        self._primed = False
        self._frame_count = 0
        self._frame_index_map.clear()
        return []

    def reset(self, seed_mask=None):
        """Close session and reset state for reuse."""
        self.finalize()
        if seed_mask is not None:
            self.seed_mask = _mask_to_numpy(seed_mask)
