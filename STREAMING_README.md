# SAM 3 Streaming Guide

This guide shows how to use SAM 3 / SAM 3.1 in low-latency streaming setups.

The core idea is simple:

1. Keep a small rolling window of recent frames.
2. Feed that window into the predictor.
3. Reuse the most recent mask as the seed for the next window.
4. Emit predictions as frames arrive.

This repository now includes a reusable push-based wrapper in
[`sam3/model/streaming.py`](sam3/model/streaming.py):

- `Sam3RollingWindowStreamer`
- `StreamPrediction`

## When To Use This

Use the streaming wrapper when:

- frames arrive from a camera pipeline
- you want to drop stale frames instead of building latency
- you only want SAM to see a small recent history window
- you already have OpenCV, ROS, gstreamer, or custom ingestion code

Use the existing batch/video paths when:

- you already have a complete video file
- you already have a JPEG frame folder
- you want the simplest offline evaluation path

## Key Parameters

The most important settings are:

- `image_size`: internal square size SAM uses, such as `640` or `512` for lower latency
- `window_size`: how many recent frames SAM sees at once
- `window_overlap`: how many frames are reused from the previous window
- `offload_video_to_cpu`: keep window frames on CPU memory between windows

Recommended starting point for live use:

- `image_size=640`
- `window_size=8`
- `window_overlap=7`
- `offload_video_to_cpu=True`

That setup usually gives the lowest latency because each new frame reuses almost
the whole previous window and only one new frame enters the window at a time.

The returned mask is at the model's working resolution. If you want to overlay
it on the original camera frame, resize the mask back to the source frame size
before drawing.

## 1. OpenCV Camera Streaming

If you want SAM to own the camera capture, use the existing demo script:

```bash
python scripts/live_mask_tracking_test.py \
  --camera-index 0 \
  --mask /path/to/seed_mask.png \
  --image-size 640 \
  --chunk-size 8 \
  --chunk-overlap 7
```

That mode:

- opens the camera with OpenCV
- resizes each frame to `image_size`
- keeps only a small live queue
- re-runs SAM on the latest rolling window

This is the easiest option if you do not already have a camera pipeline.

## 2. Push API From Your Own Pipeline

Use this when your application already captures frames and you want to hand
frames to SAM yourself.

### Basic Pattern

```python
import cv2

from sam3.model_builder import build_sam3_predictor
from sam3.model.streaming import Sam3RollingWindowStreamer


def load_seed_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    return (mask > 127).astype("float32")


predictor = build_sam3_predictor(
    version="sam3.1",
    image_size=640,
)

streamer = Sam3RollingWindowStreamer(
    predictor=predictor,
    seed_mask=load_seed_mask("/path/to/seed_mask.png"),
    obj_id=1,
    window_size=8,
    window_overlap=7,
    image_size=640,
    offload_video_to_cpu=True,
)

# Prime the streamer with the first frame that has the seed mask.
seed_frame = cv2.imread("/path/to/first_frame.jpg")
streamer.prime(seed_frame, frame_index=0)

# Push subsequent frames as they arrive.
for frame_index, frame_bgr in enumerate(frame_source, start=1):
    predictions = streamer.push_frame(frame_bgr, frame_index=frame_index)
    for pred in predictions:
        mask = pred.mask
        if mask is None:
            continue
        mask_for_display = cv2.resize(
            mask,
            (frame_bgr.shape[1], frame_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        overlay = frame_bgr.copy()
        overlay[mask_for_display > 0.5] = (0, 255, 0)
        # publish overlay or store mask here

# End of stream: process any remaining tail frames.
tail_predictions = streamer.finalize()
```

### What `prime(...)` Does

- stores the first frame in the rolling buffer
- records the frame index for that seed frame
- keeps the seed mask ready for the first window

### What `push_frame(...)` Returns

`push_frame(...)` returns a list of `StreamPrediction` objects.

Each prediction contains:

- `frame_index`
- `mask`
- `metadata`

In the current rolling-window mode, that list is usually empty until the buffer
fills, and then it usually contains one new prediction per new frame.

### Why This Helps Latency

If your camera runs at 4K 60 FPS, the important part is to avoid buffering the
entire stream. The push API lets you:

- resize frames before they are buffered
- keep only the newest few frames
- drop stale frames when the model falls behind
- run SAM on a compact recent context instead of the full history

## 3. Existing Video File

If you already have a video file, you can still use the same push API.

```python
import cv2

cap = cv2.VideoCapture("/path/to/video.mp4")
ok, seed_frame = cap.read()
if not ok:
    raise RuntimeError("Could not read seed frame")

streamer.prime(seed_frame, frame_index=0)

frame_index = 1
while True:
    ok, frame_bgr = cap.read()
    if not ok:
        break
    predictions = streamer.push_frame(frame_bgr, frame_index=frame_index)
    frame_index += 1
    for pred in predictions:
        # consume pred.mask here
        pass

tail_predictions = streamer.finalize()
cap.release()
```

If you do not need push behavior, you can also use the existing batch video
workflow in `scripts/live_mask_tracking_test.py` with `--video`.

## 4. Existing JPEG Frames

If you already have extracted JPEG frames, loop over them in order and push each
one into the streamer.

```python
from pathlib import Path

import cv2

frame_paths = sorted(Path("/path/to/frames").glob("*.jpg"))
if not frame_paths:
    raise RuntimeError("No frames found")

seed_frame = cv2.imread(str(frame_paths[0]))
streamer.prime(seed_frame, frame_index=0)

for frame_index, frame_path in enumerate(frame_paths[1:], start=1):
    frame_bgr = cv2.imread(str(frame_path))
    predictions = streamer.push_frame(frame_bgr, frame_index=frame_index)
    for pred in predictions:
        # consume pred.mask here
        pass

tail_predictions = streamer.finalize()
```

## Practical Tuning Tips

- Start with `image_size=640` or `512` if you need lower latency.
- Keep `window_size` small.
- Use `window_overlap = window_size - 1` if you want the smoothest frame-by-frame
  output.
- If your upstream pipeline is faster than SAM, drop stale frames rather than
  queueing endlessly.
- Keep the seed mask aligned with the seed frame resolution.
- If your model falls behind, downsample earlier in the pipeline instead of
  waiting until just before inference.

## Suggested Operating Modes

### Lowest Latency

- `image_size=512`
- `window_size=6`
- `window_overlap=5`
- `offload_video_to_cpu=True`

### Balanced Quality

- `image_size=640`
- `window_size=8`
- `window_overlap=7`
- `offload_video_to_cpu=True`

### More Context

- `image_size=640` or `1008`
- `window_size=12`
- `window_overlap=11`

## Notes

- The streaming wrapper is still window-based. It does not yet mutate the model
  state frame-by-frame inside SAM itself.
- That means the model still reprocesses the current window each time a new frame
  arrives.
- Even so, this is a good fit for real-time pipelines because it keeps memory
  bounded and preserves temporal context.

## Related Files

- [`scripts/live_mask_tracking_test.py`](scripts/live_mask_tracking_test.py)
- [`sam3/model/streaming.py`](sam3/model/streaming.py)
- [`README.md`](README.md)
