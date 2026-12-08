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
    from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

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
        camera_eye, camera_target = tuple(eye + origin), tuple(lookat + origin)
        visualizer.set_camera_view(camera_eye, camera_target)
        # Headless, set_camera_view only re-poses the USD camera prim, which the Fabric-backed RTX renderer
        # does not see. This moves the renderer's camera too, as the visualizer's own asset tracking does. With a
        # GUI, set_camera_view has already moved it.
        set_kit_renderer_camera_view(eye=camera_eye, target=camera_target)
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


class Clip:
    """One mp4 at ``path``, sized from its first frame: the renderer, not the config, decides the frame size."""

    def __init__(self, path: str | Path, fps: int, ffmpeg: str | None = None):
        self.path = Path(path)
        self.fps = fps
        self._ffmpeg = ffmpeg
        self._writer: Mp4Writer | None = None

    @property
    def frames(self) -> int:
        return 0 if self._writer is None else self._writer.frames

    def write(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame)[..., :3]
        if self._writer is None:
            height, width = frame.shape[:2]
            self._writer = Mp4Writer(self.path, width, height, self.fps, ffmpeg=self._ffmpeg)
        self._writer.write(frame)

    def close(self) -> Path | None:
        """Finish the mp4; returns its path, or None (and no file) when no frame was written."""
        if self._writer is None:
            return None
        self._writer.close()
        return self.path

    def discard(self) -> None:
        """Stop encoding and remove whatever was written."""
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
        self.path.unlink(missing_ok=True)


class ClipRecorder:
    """Record ``length``-frame clips, one frame per :meth:`capture`, starting as :func:`clip_starts_at` says.

    A clip start that falls inside a clip still being recorded is skipped. A clip starting at step
    ``step`` is written to ``<folder>/<clip_name(step)>.mp4``, by default
    ``<folder>/<name_prefix>-step-<step>.mp4``, and its path is passed to ``on_clip`` once written.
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
        clip_name: Callable[[int], str] | None = None,
        on_clip: Callable[[Path], None] | None = None,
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
        self._clip_name = clip_name or (lambda step: f"{name_prefix}-step-{step}")
        self._on_clip = on_clip
        self._clip: Clip | None = None
        self._step = 0

    def capture(self) -> None:
        """Record the frame of the env step that just ran, if a clip covers it."""
        if self._clip is None and clip_starts_at(self._step, self.interval):
            self._clip = Clip(self.folder / f"{self._clip_name(self._step)}.mp4", self.fps, ffmpeg=self._ffmpeg)
        if self._clip is not None:
            self._clip.write(self._frame_source())
        self._step += 1
        if self._clip is not None and self._clip.frames >= self.length:
            self._finish_clip()

    def _finish_clip(self) -> None:
        clip, self._clip = self._clip, None
        path = clip.close()
        if path is None:
            return
        self.clips.append(path)
        if self._on_clip is not None:
            self._on_clip(path)

    def close(self) -> None:
        """Finish the clip being recorded, if any."""
        if self._clip is not None:
            self._finish_clip()
