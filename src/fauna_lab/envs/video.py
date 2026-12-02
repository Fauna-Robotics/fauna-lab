# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference video recording.

Frames come from Isaac Lab's Kit visualizer (``render_rgb_array``), which renders headless too, and
are piped to ffmpeg as raw RGB. Isaac Lab 3's ``env.render()`` returns no frames, so gymnasium's
``RecordVideo`` cannot be used.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

FrameSource = Callable[[], np.ndarray]


def find_ffmpeg() -> str:
    """Path to an ffmpeg executable: the one bundled with ``imageio-ffmpeg`` (shipped with Isaac Sim),
    else ``ffmpeg`` on ``PATH``."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        pass
    found = shutil.which("ffmpeg")
    if found is None:
        raise RuntimeError("Video recording needs ffmpeg: install imageio-ffmpeg or put ffmpeg on PATH.")
    return found


class Mp4Writer:
    """Encode ``(height, width, 3)`` uint8 RGB frames to an H.264 mp4 through an ffmpeg pipe."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int, ffmpeg: str | None = None):
        self.path = Path(path)
        self.shape = (height, width, 3)
        self.frames = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg or find_ffmpeg(),
            "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            # yuv420p needs even dimensions.
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(self.path),
        ]  # fmt: skip
        # -loglevel error keeps stderr far below a pipe buffer, so it is read only at the end.
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame)
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 frame of shape {self.shape}, got {frame.dtype} {frame.shape}.")
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            self.close()
            raise
        self.frames += 1

    def close(self) -> None:
        if self._process.stdin.closed:
            return
        with contextlib.suppress(BrokenPipeError):
            self._process.stdin.close()
        message = self._process.stderr.read().decode(errors="replace").strip()
        code = self._process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with status {code} writing {self.path}: {message}")


def clip_starts_at(step: int, interval: int) -> bool:
    """Whether a clip starts at env step ``step``: every ``interval`` steps, or only at 0 when ``interval`` is 0."""
    return step % interval == 0 if interval > 0 else step == 0


def kit_frame_source(env, video_cfg: dict) -> FrameSource:
    """Frames of the env's Kit visualizer (see :func:`add_video_visualizer`), its camera placed at
    ``camera_eye`` looking at ``camera_lookat``, both relative to ``camera_asset`` of env 0."""
    visualizers = list(getattr(env.unwrapped.sim, "visualizers", None) or [])
    kit = [
        v for v in visualizers if getattr(v.cfg, "visualizer_type", None) == "kit" and hasattr(v, "render_rgb_array")
    ]
    if not kit:
        active = [getattr(v.cfg, "visualizer_type", type(v).__name__) for v in visualizers]
        raise RuntimeError(
            f"inference_video needs a Kit visualizer to record from, but the active visualizers are {active}. "
            "Leave --viz unset or include kit in it."
        )
    visualizer = kit[0]
    asset = env.unwrapped.scene[video_cfg["camera_asset"]]
    eye = np.asarray(video_cfg["camera_eye"], dtype=float)
    lookat = np.asarray(video_cfg["camera_lookat"], dtype=float)

    def frame() -> np.ndarray:
        root_pos = asset.data.root_pos_w
        origin = np.asarray(getattr(root_pos, "torch", root_pos)[0].tolist(), dtype=float)
        visualizer.set_camera_view(tuple(eye + origin), tuple(lookat + origin))
        try:
            return visualizer.render_rgb_array()
        except ModuleNotFoundError as error:
            if "replicator" not in str(error):
                raise
            raise RuntimeError(
                "inference_video renders through omni.replicator, which Isaac Sim loads only when it is "
                "started with cameras enabled (AppLauncher enable_cameras=True)."
            ) from error

    return frame


def add_video_visualizer(env_cfg, video_cfg: dict, headless: bool):
    """Add the Kit visualizer that :func:`kit_frame_source` records from."""
    from isaaclab_visualizers.kit import KitVisualizerCfg

    width, height = video_cfg["resolution"]
    visualizer = KitVisualizerCfg(headless=headless, window_width=int(width), window_height=int(height))
    configured = env_cfg.sim.visualizer_cfgs
    if configured is None:
        configured = []
    elif not isinstance(configured, list):
        configured = [configured]
    env_cfg.sim.visualizer_cfgs = [*configured, visualizer]
    return env_cfg


class ClipRecorder:
    """Record ``length``-frame clips, one frame per :meth:`capture`, starting as :func:`clip_starts_at` says.

    A clip start that falls inside a clip still being recorded is skipped. Clips are written to
    ``<folder>/<name_prefix>-step-<step>.mp4``.
    """

    def __init__(
        self,
        frame_source: FrameSource,
        folder: str | Path,
        length: int,
        interval: int,
        name_prefix: str,
        fps: int,
        ffmpeg: str | None = None,
    ):
        if length < 1:
            raise ValueError(f"inference_video.length must be positive, got {length}.")
        self.folder = Path(folder)
        self.length = length
        self.interval = interval
        self.name_prefix = name_prefix
        self.fps = fps
        self.clips: list[Path] = []
        self._frame_source = frame_source
        self._ffmpeg = ffmpeg
        self._writer: Mp4Writer | None = None
        self._step = 0

    def capture(self) -> None:
        """Record the frame of the env step that just ran, if a clip covers it."""
        if self._writer is None and clip_starts_at(self._step, self.interval):
            frame = self._frame()
            height, width = frame.shape[:2]
            path = self.folder / f"{self.name_prefix}-step-{self._step}.mp4"
            self._writer = Mp4Writer(path, width, height, self.fps, ffmpeg=self._ffmpeg)
            self._writer.write(frame)
        elif self._writer is not None:
            self._writer.write(self._frame())
        self._step += 1
        if self._writer is not None and self._writer.frames >= self.length:
            self._finish_clip()

    def _frame(self) -> np.ndarray:
        return np.asarray(self._frame_source())[..., :3]

    def _finish_clip(self) -> None:
        writer, self._writer = self._writer, None
        writer.close()
        self.clips.append(writer.path)

    def close(self) -> None:
        """Finish the clip being recorded, if any."""
        if self._writer is not None:
            self._finish_clip()
