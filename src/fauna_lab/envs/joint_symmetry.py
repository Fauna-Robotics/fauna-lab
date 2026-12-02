# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sagittal-plane mirror tables and joint-index resolution.

For a given robot variant: which joints swap left/right under mirror reflection, and which of
those flip sign in the process. The tensor flips themselves live with the code that applies them.

Robot variants are inferred from joint count (:data:`ROBOT_TYPES_BY_NUM_JOINTS`):

- 27 DoF: ``"sprout"``

Every table is keyed by variant, so another robot is added by adding an entry to each.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JointSymmetryIndices:
    """Index sets for a sagittal-plane swap-and-flip operation.

    Fields match the kwargs of ``flip_joint_or_action`` so callers can unpack
    directly with ``**dataclasses.asdict(indices)``.
    """

    mirrored_medial_idx: list[int]
    left_idx: list[int]
    right_idx: list[int]
    mirrored_left_idx: list[int]
    mirrored_right_idx: list[int]


# Medial joints that are not bilateral pairs but still flip sign under mirror
# reflection across the sagittal plane (e.g. neck yaw, waist yaw). Per-variant
# because newer robots add e.g. waist_roll while keeping waist_pitch unflipped.
MIRRORED_MEDIAL_JOINTS: dict[str, list[str]] = {
    "sprout": ["waist_yaw_joint", "neck_yaw_joint"],
}

# Bilateral joints (left_*/right_* pairs) that should swap but NOT negate after
# the swap. These are robot-specific because they depend on motor mounting
# orientation conventions: a motor whose +axis already points the same way for
# left and right doesn't need a sign flip.
_COMMON_UNMIRRORED_BILATERAL_JOINTS: list[str] = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_joint",
    "right_ankle_joint",
]

UNMIRRORED_BILATERAL_JOINTS: dict[str, list[str]] = {
    "sprout": list(_COMMON_UNMIRRORED_BILATERAL_JOINTS),
}

# Substring tags that identify left vs right joints in the joint name. Stored
# as a per-variant table so future robots can override (e.g. ``"_l_"`` vs
# ``"left_"``) without changing call sites.
LEFT_RIGHT_TAGS: dict[str, tuple[str, str]] = {"sprout": ("left_", "right_")}

# Joint count -> variant tag, read by :func:`get_robot_type`.
ROBOT_TYPES_BY_NUM_JOINTS: dict[int, str] = {27: "sprout"}

# Variants whose base frame is x-forward, y-left, z-up, so a sagittal mirror negates the roll and
# yaw rates and the lateral component of projected gravity.
FLU_BASE_FRAME_ROBOT_TYPES: set[str] = {"sprout"}


def get_robot_type(joint_names: list[str]) -> str:
    """Infer robot variant tag from a flat joint-name list.

    Args:
        joint_names: Ordered list of joint names from the robot model. Length
            determines the variant.

    Returns:
        Variant tag (key into :data:`MIRRORED_MEDIAL_JOINTS` etc.).

    Raises:
        ValueError: For an unsupported joint count.
    """
    n_joints = len(joint_names)
    if n_joints in ROBOT_TYPES_BY_NUM_JOINTS:
        return ROBOT_TYPES_BY_NUM_JOINTS[n_joints]
    raise ValueError(f"Unsupported number of joints ({n_joints}) for symmetry operations.")


def get_left_right_idx(
    joint_names: list[str],
    left_tag: str = "left_",
    right_tag: str = "right_",
    unmirrored_bilateral_joints: list[str] | None = None,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Resolve indices of left/right joints for swap-and-flip mirror.

    Args:
        joint_names: Ordered joint-name list.
        left_tag: Substring identifying left-side joints.
        right_tag: Substring identifying right-side joints.
        unmirrored_bilateral_joints: Bilateral joints whose values should be
            swapped without sign-flipping (motor-axis conventions). ``None``
            means flip all bilateral joints.

    Returns:
        Tuple ``(left_idx, right_idx, mirrored_left_idx, mirrored_right_idx)``:
        ``left_idx`` / ``right_idx`` are the swap indices (parallel lists);
        ``mirrored_left_idx`` / ``mirrored_right_idx`` are the subset that also
        sign-flips after the swap.
    """
    if unmirrored_bilateral_joints is None:
        unmirrored_bilateral_joints = []

    left_joints = [part for part in joint_names if left_tag in part]
    mirrored_left_joints = [
        part for part in joint_names if part not in unmirrored_bilateral_joints and left_tag in part
    ]
    left_idx = [joint_names.index(part) for part in left_joints]
    mirrored_left_idx = [joint_names.index(part) for part in mirrored_left_joints]

    right_idx = [joint_names.index(left_name.replace(left_tag, right_tag)) for left_name in left_joints]
    mirrored_right_idx = [
        joint_names.index(left_name.replace(left_tag, right_tag)) for left_name in mirrored_left_joints
    ]
    return left_idx, right_idx, mirrored_left_idx, mirrored_right_idx


def get_joint_symmetry_indices(joint_names: list[str], robot_type: str) -> JointSymmetryIndices:
    """One-shot index resolver: full set needed by a swap-and-flip op.

    Combines :func:`get_robot_type`-derived sign tables with
    :func:`get_left_right_idx` to return everything a per-joint flip needs.

    Args:
        joint_names: Ordered joint-name list.
        robot_type: Variant tag (see :func:`get_robot_type`).

    Returns:
        A frozen :class:`JointSymmetryIndices` with attribute access. Callers
        that need a dict (e.g. for ``**kwargs`` unpacking) can use
        ``dataclasses.asdict(result)``.
    """
    left_tag, right_tag = LEFT_RIGHT_TAGS[robot_type]
    unmirrored_bilateral = UNMIRRORED_BILATERAL_JOINTS[robot_type]
    left_idx, right_idx, mirrored_left_idx, mirrored_right_idx = get_left_right_idx(
        joint_names,
        left_tag=left_tag,
        right_tag=right_tag,
        unmirrored_bilateral_joints=unmirrored_bilateral,
    )
    mirrored_medial_idx = [
        joint_names.index(part) for part in joint_names if part in MIRRORED_MEDIAL_JOINTS[robot_type]
    ]
    return JointSymmetryIndices(
        mirrored_medial_idx=mirrored_medial_idx,
        left_idx=left_idx,
        right_idx=right_idx,
        mirrored_left_idx=mirrored_left_idx,
        mirrored_right_idx=mirrored_right_idx,
    )
