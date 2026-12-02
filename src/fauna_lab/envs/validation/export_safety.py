# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export-time safety checks. Interrogate an exported policy bridge before
shipping it to hardware."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch

from fauna_lab.envs import deploy_params
from fauna_lab.rl.inference.policy_wrapper import PolicyWrapper

if TYPE_CHECKING:
    from fauna_lab.rl.bridge import SimEnvInferenceBridge

# Action terms whose offset is recomputed every step from a policy input, and the PolicyWrapper
# methods that apply such an offset, each mapped to the input it reads. Packages that define them
# register them here.
DYNAMIC_OFFSET_ACTION_TERMS: list[type] = []
DYNAMIC_OFFSET_WRAPPER_METHODS: dict[str, str] = {}

# Action terms that overwrite ``_fixed_joint_names`` with ``cfg.fixed_joint_actions`` after the
# affine transform. Packages that define them register them here.
FIXED_JOINT_ACTION_TERMS: list[type] = []


def check_valid_current_limit(robot_type, max_current_lim: float) -> None:
    """Check that the provided max total current limit is within acceptable bounds."""
    if (max_current_lim <= deploy_params.CURRENT_LIMIT_BOUNDS[robot_type][0]) or (
        max_current_lim > deploy_params.CURRENT_LIMIT_BOUNDS[robot_type][1]
    ):
        raise ValueError(
            f"Exported policies for {robot_type} must have a max_total_current between {deploy_params.CURRENT_LIMIT_BOUNDS[robot_type]}."  # noqa
        )


def check_current_limiting_enabled(exp_cfg: dict, exported_policy: SimEnvInferenceBridge) -> None:
    """Check that current limiting is enabled during export.

    Exported policies must have current limiting active to ensure safe operation on hardware.
    The warn_max_current flag disables current limiting and should only be used for debugging.

    Args:
        exp_cfg: The experiment configuration dictionary.
        exported_policy: The exported policy bridge containing joint parameters.
    """
    if exp_cfg["inference"].get("warn_max_current", False):
        raise ValueError(
            "Cannot export policy with warn_max_current enabled. "
            "Current limiting must be active for exported policies. "
            "Set warn_max_current: false in the inference config before exporting."
        )

    joint_params = exported_policy.joint_params

    apply_current_limits: bool = joint_params.get("apply_current_limits")
    if not apply_current_limits:
        raise ValueError(
            f"Cannot export policy with apply_current_limits={apply_current_limits}. "
            "Current limiting must be active for exported policies."
        )


def check_motor_targets_match_action_terms(
    env,
    exported_policy: SimEnvInferenceBridge,
    sample_inputs: dict[str, torch.Tensor],
    sample_outputs: dict[str, torch.Tensor],
    atol: float = 1e-4,
) -> None:
    """Validate that PolicyWrapper motor_targets match ActionTerm-processed actions.

    The play pathway feeds raw "actions" through IsaacLab ActionTerms,
    while the deploy runtime uses "motor_targets" from the ONNX model. This check
    ensures both pathways would produce the same joint position targets.

    First checks for an offset strategy mismatch: if the PolicyWrapper uses a
    dynamic offset (``DYNAMIC_OFFSET_WRAPPER_METHODS``) but the ActionTerm
    uses a static default offset, these can never agree and the check raises
    immediately with a clear diagnostic.

    Then recomputes the ActionTerm affine transform (raw_actions * scale + offset)
    and compares against the PolicyWrapper's motor_targets. For a dynamic-offset
    ActionTerm (``DYNAMIC_OFFSET_ACTION_TERMS``), the offset input from sample_inputs
    is used instead of the ActionTerm's stale stored offset.

    Current limiting does not affect this check — it only modifies stiffness and
    damping, never joint position targets.

    Args:
        env: The IsaacLab environment.
        exported_policy: The exported policy bridge.
        sample_inputs: Policy inputs from one inference step (needed for the offset
            input of a dynamic-offset ActionTerm).
        sample_outputs: Policy outputs from one inference step (must include
            "actions" and "motor_targets").
        atol: Absolute tolerance for the comparison (radians).
    """
    action_manager = env.unwrapped.action_manager

    joint_params = exported_policy.joint_params
    policy_wrapper = exported_policy.policy_wrapper
    if not isinstance(policy_wrapper, PolicyWrapper):
        warnings.warn(
            f"Motor targets vs ActionTerm check is not supported for {type(policy_wrapper).__name__}. "
            "Please verify pathway consistency manually.",
            UserWarning,
            stacklevel=2,
        )
        return

    # joint_pos ActionTerm is always first in action_keys
    action_keys = list(action_manager._terms.keys())
    joint_pos_term = action_manager._terms[action_keys[0]]

    # When action noise is enabled the ActionTerm intentionally perturbs the executed
    # commands (the clean policy output is logged separately), so it can never match the
    # PolicyWrapper's deterministic motor_targets. Skip the consistency check. Action terms
    # that can add noise define ``action_noise_active``; others never noise.
    if getattr(joint_pos_term, "action_noise_active", False):
        warnings.warn(
            "Motor targets vs ActionTerm check skipped because action noise is enabled "
            "(velocity/neck/arm_action_noise_std > 0). The executed actions "
            "are intentionally noised; the clean policy output is logged separately.",
            UserWarning,
            stacklevel=2,
        )
        return

    at_scale = joint_pos_term._scale
    num_action_joints = joint_params["num_action_joints"]
    action_ids = joint_params.get("action_ids")

    # Partial-control terms run at joint_names=[".*"], so their _offset — and the
    # wrapper-expanded motor_targets — are (B, num_all_joints) in articulation order; both need
    # action_ids indexing to compare against the controllable-order raw_actions and
    # joint_pos_offset that _scale_actions uses. Duck-typed (as bridge.py does) so the compliant
    # term qualifies too.
    is_partial_control = getattr(joint_pos_term, "controllable_joint_ids", None) is not None

    # Some PolicyWrappers override _scale_actions to use a dynamic offset instead
    # of the static joint_pos_offset.  Detect this by checking for the method that
    # performs the override — the presence of the offset input in sample_inputs alone
    # is NOT sufficient because the bridge populates it as an observation for every env
    # that has it, even when the PolicyWrapper uses the standard static offset.
    action_term_is_dynamic = isinstance(joint_pos_term, tuple(DYNAMIC_OFFSET_ACTION_TERMS))
    wrapper_dynamic_key = None
    for method, key in DYNAMIC_OFFSET_WRAPPER_METHODS.items():
        if hasattr(policy_wrapper, method):
            wrapper_dynamic_key = key
            break
    wrapper_uses_dynamic = wrapper_dynamic_key is not None

    # Detect offset strategy mismatch: the PolicyWrapper uses a dynamic offset
    # but the ActionTerm uses a static default offset.
    # This means env.step(actions) and the ONNX motor_targets will ALWAYS differ.
    if wrapper_uses_dynamic and not action_term_is_dynamic:
        raise ValueError(
            f"ActionTerm/PolicyWrapper offset strategy mismatch.\n"
            f"PolicyWrapper ({type(policy_wrapper).__name__}) uses dynamic offset "
            f"from '{wrapper_dynamic_key}', but ActionTerm ({type(joint_pos_term).__name__}) "
            f"uses a static default offset.\n"
            f"This means env.step(actions) centers around default_joint_pos while the ONNX model "
            f"centers around {wrapper_dynamic_key} — these produce fundamentally different joint targets.\n"
            f"Fix: use a dynamic-offset ActionTerm (DYNAMIC_OFFSET_ACTION_TERMS) "
            f"in the environment's actions config so that both pathways use the same dynamic offset."
        )

    # For a dynamic-offset ActionTerm, the ActionTerm
    # updates _offset inside process_actions(). At export time process_actions()
    # hasn't been called for this step, so _offset is stale. Use the corresponding
    # input from sample_inputs instead (same value the PolicyWrapper used).
    if action_term_is_dynamic:
        if wrapper_dynamic_key is None or wrapper_dynamic_key not in sample_inputs:
            warnings.warn(
                f"Dynamic-offset ActionTerm detected ({type(joint_pos_term).__name__}) but "
                f"'{wrapper_dynamic_key}' not found in sample_inputs. "
                "Skipping motor_targets vs ActionTerm check.",
                UserWarning,
                stacklevel=2,
            )
            return
        dynamic_offset = sample_inputs[wrapper_dynamic_key].cpu().float()
        at_offset_1d = (
            dynamic_offset[0, action_ids] if action_ids is not None else dynamic_offset[0, :num_action_joints]
        )
    else:
        at_offset = joint_pos_term._offset
        if isinstance(at_offset, (float, int)):
            at_offset_1d = torch.full((num_action_joints,), at_offset, dtype=torch.float32)
        elif at_offset.dim() == 0:
            at_offset_1d = at_offset.float().expand(num_action_joints).cpu()
        elif at_offset.dim() >= 1:
            flat = at_offset.flatten() if at_offset.dim() == 1 else at_offset[0]
            if is_partial_control and action_ids is not None:
                at_offset_1d = flat[action_ids].float().cpu()
            else:
                at_offset_1d = flat[:num_action_joints].float().cpu()
        else:
            at_offset_1d = at_offset.cpu()

    # Recompute what the ActionTerm would produce: raw_actions * scale + offset
    # and compare against motor_targets from PolicyWrapper._scale_actions().
    # The bridge reads the scale/offset from the same ActionTerm at init, so parameter
    # drift isn't possible within a single session — but formula bugs in
    # _scale_actions/_postprocess_actions are.
    raw_actions = sample_outputs["actions"]
    motor_targets = sample_outputs["motor_targets"]

    raw_joint_pos = raw_actions[:, :num_action_joints].cpu().float()

    # Normalize ActionTerm scale to a 1D tensor
    if isinstance(at_scale, (float, int)):
        at_scale_1d = torch.full((num_action_joints,), at_scale, dtype=torch.float32)
    elif at_scale.dim() == 0:
        at_scale_1d = at_scale.float().expand(num_action_joints).cpu()
    elif at_scale.dim() >= 1:
        flat = at_scale.flatten() if at_scale.dim() == 1 else at_scale[0]
        at_scale_1d = flat[:num_action_joints].float().cpu()
    else:
        at_scale_1d = at_scale.cpu()

    expected_targets = raw_joint_pos * at_scale_1d + at_offset_1d

    # The PolicyWrapper's motor_targets already include action_overrides (the deploy-side
    # equivalent of a fixed-joint term), so expected_targets must also reflect the sim-side override.
    if isinstance(joint_pos_term, tuple(FIXED_JOINT_ACTION_TERMS)):
        action_joint_names = joint_params.get("action_joint_names", [])
        name_to_idx = {name: i for i, name in enumerate(action_joint_names)}
        # strict=True: names and actions are a positional pairing, so a length mismatch is a
        # malformed cfg — fail loudly here rather than silently truncating to the shorter list.
        for fname, fval in zip(
            joint_pos_term._fixed_joint_names,
            joint_pos_term.cfg.fixed_joint_actions,
            strict=True,
        ):
            idx = name_to_idx.get(fname)
            if idx is not None and idx < num_action_joints:
                expected_targets[:, idx] = fval

    # Compare all joints (including overrides — the ActionTerm is responsible
    # for applying overrides too, so both pathways should agree on all joints).
    if is_partial_control and action_ids is not None:
        motor_targets_cmp = motor_targets[:, action_ids].cpu().float()
    else:
        motor_targets_cmp = motor_targets[:, :num_action_joints].cpu().float()

    if not torch.allclose(motor_targets_cmp, expected_targets, atol=atol):
        diff = (motor_targets_cmp - expected_targets).abs()
        max_diff = diff.max().item()
        joint_names = joint_params.get("action_joint_names", [])
        per_joint_max = diff.max(dim=0).values
        mismatched = per_joint_max > atol
        mismatch_info = [
            f"  {joint_names[i]}: diff={per_joint_max[i]:.6f} rad" for i in range(len(joint_names)) if mismatched[i]
        ]
        raise ValueError(
            f"Motor targets from PolicyWrapper do not match ActionTerm affine transform.\n"
            f"Max absolute difference: {max_diff:.6f} rad (tolerance: {atol})\n"
            f"Mismatched joints:\n"
            + "\n".join(mismatch_info)
            + "\nThis means the exported ONNX model would produce different joint commands "
            "than what the simulation sees during play."
        )
