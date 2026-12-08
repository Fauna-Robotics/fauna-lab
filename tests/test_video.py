# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference video: clip scheduling and the ffmpeg pipe, against a stand-in ffmpeg that keeps its input, and the
Kit frame source's camera."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fauna_lab.envs.video import Clip, ClipRecorder, Mp4Writer, clip_starts_at, kit_frame_source

# Writes its stdin to the output path (the last argument) and its arguments next to it.
FAKE_FFMPEG = f"""#!{sys.executable}
import json, sys
out = sys.argv[-1]
with open(out, "wb") as f:
    f.write(sys.stdin.buffer.read())
with open(out + ".args.json", "w") as f:
    json.dump(sys.argv[1:], f)
"""


@pytest.fixture
def fake_ffmpeg(tmp_path: Path) -> str:
    path = tmp_path / "ffmpeg"
    path.write_text(FAKE_FFMPEG)
    path.chmod(0o755)
    return str(path)


def _frame(value: int, height: int = 4, width: int = 6) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_clip_starts():
    assert [s for s in range(10) if clip_starts_at(s, 0)] == [0]
    assert [s for s in range(10) if clip_starts_at(s, 4)] == [0, 4, 8]


def test_writer_pipes_raw_rgb_frames(tmp_path, fake_ffmpeg):
    writer = Mp4Writer(tmp_path / "out" / "clip.mp4", width=6, height=4, fps=50, ffmpeg=fake_ffmpeg)
    writer.write(_frame(1))
    writer.write(_frame(2))
    writer.close()
    data = np.frombuffer((tmp_path / "out" / "clip.mp4").read_bytes(), dtype=np.uint8).reshape(2, 4, 6, 3)
    assert (data[0] == 1).all() and (data[1] == 2).all()
    args = json.loads((tmp_path / "out" / "clip.mp4.args.json").read_text())
    assert args[args.index("-s") + 1] == "6x4" and args[args.index("-r") + 1] == "50"
    assert args[args.index("-pix_fmt") + 1] == "rgb24"


def test_writer_rejects_a_frame_of_another_shape(tmp_path, fake_ffmpeg):
    writer = Mp4Writer(tmp_path / "clip.mp4", width=6, height=4, fps=50, ffmpeg=fake_ffmpeg)
    with pytest.raises(ValueError, match="shape"):
        writer.write(_frame(1, height=5))
    writer.close()


def test_writer_reports_an_ffmpeg_failure(tmp_path):
    failing = tmp_path / "ffmpeg"
    failing.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.buffer.read()\nsys.exit('no encoder')\n")
    failing.chmod(0o755)
    writer = Mp4Writer(tmp_path / "clip.mp4", width=6, height=4, fps=50, ffmpeg=str(failing))
    writer.write(_frame(1))
    with pytest.raises(RuntimeError, match="no encoder"):
        writer.close()


def test_clip_drops_alpha_and_is_sized_from_its_first_frame(tmp_path, fake_ffmpeg):
    clip = Clip(tmp_path / "clip.mp4", fps=50, ffmpeg=fake_ffmpeg)
    for value in (1, 2, 3):
        clip.write(np.full((4, 6, 4), value, dtype=np.uint8))
    assert clip.close() == tmp_path / "clip.mp4"
    assert clip.frames == 3
    data = np.frombuffer((tmp_path / "clip.mp4").read_bytes(), dtype=np.uint8).reshape(3, 4, 6, 3)
    assert [int(f[0, 0, 0]) for f in data] == [1, 2, 3]
    args = json.loads((tmp_path / "clip.mp4.args.json").read_text())
    assert args[args.index("-s") + 1] == "6x4"


def test_clip_without_frames_writes_no_file(tmp_path, fake_ffmpeg):
    clip = Clip(tmp_path / "clip.mp4", fps=50, ffmpeg=fake_ffmpeg)
    assert clip.close() is None
    assert clip.frames == 0
    assert not (tmp_path / "clip.mp4").exists()


def test_clip_discard_removes_the_partial_file(tmp_path, fake_ffmpeg):
    clip = Clip(tmp_path / "clip.mp4", fps=50, ffmpeg=fake_ffmpeg)
    clip.write(_frame(1))
    clip.discard()
    assert not (tmp_path / "clip.mp4").exists()


def test_recorder_writes_scheduled_clips(tmp_path, fake_ffmpeg):
    frames = iter(range(1, 100))
    recorder = ClipRecorder(
        frame_source=lambda: _frame(next(frames)),
        folder=tmp_path,
        length=3,
        interval=5,
        name_prefix="run",
        fps=50,
        ffmpeg=fake_ffmpeg,
    )
    for _ in range(12):
        recorder.capture()
    recorder.close()
    assert [p.name for p in recorder.clips] == ["run-step-0.mp4", "run-step-5.mp4", "run-step-10.mp4"]
    sizes = [p.stat().st_size // (4 * 6 * 3) for p in recorder.clips]
    assert sizes == [3, 3, 2]  # the last clip is cut short by close()
    first = np.frombuffer(recorder.clips[0].read_bytes(), dtype=np.uint8).reshape(3, 4, 6, 3)
    assert [int(f[0, 0, 0]) for f in first] == [1, 2, 3]


def test_recorder_skips_a_start_inside_a_clip(tmp_path, fake_ffmpeg):
    recorder = ClipRecorder(
        lambda: _frame(0), tmp_path, length=4, interval=2, name_prefix="run", fps=50, ffmpeg=fake_ffmpeg
    )
    for _ in range(8):
        recorder.capture()
    recorder.close()
    assert [p.name for p in recorder.clips] == ["run-step-0.mp4", "run-step-4.mp4"]


def test_recorder_names_clips_and_hands_on_each_once_written(tmp_path, fake_ffmpeg):
    written = []
    recorder = ClipRecorder(
        lambda: _frame(0),
        tmp_path,
        length=2,
        interval=4,
        name_prefix="run",
        fps=50,
        ffmpeg=fake_ffmpeg,
        clip_name=lambda step: f"video_{step // 4}",
        on_clip=lambda path: written.append((path.name, path.stat().st_size // (4 * 6 * 3))),
    )
    for _ in range(5):
        recorder.capture()
    assert written == [("video_0.mp4", 2)]
    recorder.close()
    assert written == [("video_0.mp4", 2), ("video_1.mp4", 1)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
def test_real_ffmpeg_writes_an_mp4(tmp_path):
    writer = Mp4Writer(tmp_path / "clip.mp4", width=33, height=17, fps=25, ffmpeg=shutil.which("ffmpeg"))
    for value in range(10):
        writer.write(_frame(value * 20, height=17, width=33))
    writer.close()
    probe = subprocess.run(
        [shutil.which("ffmpeg"), "-i", str(tmp_path / "clip.mp4"), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Video: h264" in probe.stderr


def test_kit_frames_move_the_renderer_camera_to_the_asset(monkeypatch):
    synced = []
    viewport_utils = types.ModuleType("isaaclab_physx.renderers.kit_viewport_utils")
    viewport_utils.set_kit_renderer_camera_view = lambda eye, target: synced.append((eye, target))
    monkeypatch.setitem(sys.modules, "isaaclab_physx", types.ModuleType("isaaclab_physx"))
    monkeypatch.setitem(sys.modules, "isaaclab_physx.renderers", types.ModuleType("isaaclab_physx.renderers"))
    monkeypatch.setitem(sys.modules, "isaaclab_physx.renderers.kit_viewport_utils", viewport_utils)
    visualizer = SimpleNamespace(
        cfg=SimpleNamespace(visualizer_type="kit"),
        set_camera_view=lambda eye, target: None,
        render_rgb_array=lambda: _frame(0),
    )
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=np.array([[1.0, 2.0, 0.5]])))
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(sim=SimpleNamespace(visualizers=[visualizer]), scene={"robot": robot})
    )
    frame = kit_frame_source(
        env, {"camera_asset": "robot", "camera_eye": [2.5, -2.5, 1.5], "camera_lookat": [0.0, 0.0, 0.0]}
    )
    frame()
    assert synced == [((3.5, -0.5, 2.0), (1.0, 2.0, 0.5))]
