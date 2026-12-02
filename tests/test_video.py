# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference video clips: scheduling and the ffmpeg pipe, against a stand-in ffmpeg that keeps its input."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fauna_lab.envs.video import ClipRecorder, Mp4Writer, clip_starts_at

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
