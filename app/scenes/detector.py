"""
Scene-boundary detection.

Uses OpenCV to do content-aware cut detection: frames are sampled at a
reduced analysis rate (NOT the video's native frame rate - decoding every
frame of a 2-hour movie at 24fps means ~170,000 frames, unnecessary and
slow), and consecutive sampled frames are compared in HSV color space. A
cut is flagged when the average per-pixel difference exceeds `threshold`.
This is the same family of algorithm PySceneDetect's default
ContentDetector uses.

Per AGENTS.md's free-first/local-first rules: no AI/vision model is used
here. A pixel/color-histogram difference heuristic is standard and
sufficient for finding hard cuts. It will by design miss slow
dissolves/fades (a different, softer detector would be needed for those)
and may over- or under-segment stylistically unusual footage - it is a
heuristic retrieval signal, not a guarantee, exactly like every other
signal in this project's search pipeline.

OpenCV/NumPy are optional dependencies (see pyproject.toml's [scenes]
extra) so the rest of the tool keeps working without them - the import
is deferred to inside detect_scenes(), not done at module load time, so
importing this module (or main.py) never requires them unless scene
detection is actually used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class SceneDetectionError(RuntimeError):
    """Raised for any scene-detection failure, including missing
    OpenCV/NumPy - the message says exactly what to install."""


@dataclass(frozen=True)
class Scene:
    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def detect_scenes(
    video_path: str | Path,
    *,
    threshold: float = 30.0,
    analysis_fps: float = 3.0,
    min_scene_len: float = 0.5,
) -> list[Scene]:
    """Detect hard-cut scene boundaries in video_path.

    threshold: average per-pixel HSV difference (roughly 0-255 scale)
        above which consecutive sampled frames are considered a cut.
        Higher = less sensitive (fewer, more confident cuts). The default
        is a reasonable starting point for typical footage, not a tuned
        constant - inspect results on real content and adjust.
    analysis_fps: frames-per-second actually decoded and compared - NOT
        the video's native frame rate. Sampling down (e.g. from 24fps to
        3fps) is what makes this tractable on a feature-length film.
    min_scene_len: minimum seconds between consecutive cuts; a candidate
        cut detected too soon after the previous one is discarded rather
        than producing tiny fragments nothing downstream can use.

    Raises SceneDetectionError if OpenCV/NumPy aren't installed, the
    video can't be opened, or its FPS can't be determined.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise SceneDetectionError(
            "Scene detection requires opencv-python and numpy, which aren't "
            "installed. Install with: pip install opencv-python numpy "
            "(or `pip install -e \".[scenes]\"` from the project root)."
        ) from e

    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SceneDetectionError(f"OpenCV could not open video: {video_path}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        reported_frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if not native_fps or native_fps <= 0:
            raise SceneDetectionError(f"Could not determine FPS for {video_path}")

        stride = max(1, round(native_fps / analysis_fps))

        cut_timestamps: list[float] = []
        prev_hsv = None
        last_cut_time = 0.0
        frame_index = 0
        last_seen_timestamp = 0.0

        while True:
            ok = cap.grab()
            if not ok:
                break

            if frame_index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break

                timestamp = frame_index / native_fps
                last_seen_timestamp = timestamp

                # Downscale before comparing - the exact resolution doesn't
                # matter for a coarse cut signal, and it keeps this fast
                # enough to run on a feature-length film.
                small = cv2.resize(frame, (100, 56), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)

                if prev_hsv is not None:
                    diff = float(np.mean(np.abs(hsv - prev_hsv)))
                    if diff >= threshold and (timestamp - last_cut_time) >= min_scene_len:
                        cut_timestamps.append(timestamp)
                        last_cut_time = timestamp

                prev_hsv = hsv

            frame_index += 1

        if reported_frame_count and reported_frame_count > 0:
            duration = reported_frame_count / native_fps
        else:
            # Some containers don't report a reliable frame count - fall
            # back to the last timestamp actually decoded rather than
            # guessing, so a scene never claims to extend past what we saw.
            duration = last_seen_timestamp
    finally:
        cap.release()

    boundaries = [0.0] + [t for t in cut_timestamps if 0.0 < t < duration] + [duration]
    scenes = [
        Scene(index=i + 1, start=boundaries[i], end=boundaries[i + 1])
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] > boundaries[i]
    ]
    return scenes
