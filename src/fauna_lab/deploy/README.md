# Deploy bundle, schema version 1

`scripts/export.py` writes a bundle directory. `python -m fauna_lab.deploy <bundle>` checks it
against the rules below on the training machine; `bundle.py` is the reference implementation. The
robot runs a bundle from a [custom state machine](#custom-state-machine) the same way as its own
policies.

## Files

| File | Contents |
|---|---|
| `policy.onnx` | The policy graph. It includes observation normalization, history, action scaling and current limiting. |
| `policy.onnx.data` | External weights, written when the exporter stores them outside the graph. |
| `settings.json` | What the runtime needs to feed the graph and use its outputs. |
| `metadata.json` | Provenance: the exporter version, the checkpoint and the hashes of the ONNX files. |

## `settings.json`

| Field | Rule |
|---|---|
| `bundle_schema_version` | `1`. The runtime refuses versions newer than it supports. |
| `control_dt` | `0.02`. The runtime steps every policy at 50 Hz. |
| `robot_generation` | The robot the policy was trained for. Must match the robot that loads it. |
| `policy_inputs` | Graph inputs the runtime computes, in feed order. Each must be an observation in `DEPLOY_RUNTIME_OBS`. |
| `carry` | Graph inputs fed back each step, as `name: [dims]`. Each needs an `updated_<name>` output. |
| `policy_outputs` | Graph outputs to read. Must include `motor_targets`, `stiffness` and `damping`. |
| `policy_joint_names` | The joint order of every per-joint input and output. |
| `default_pose`, `default_pose_kp`, `default_pose_kd` | One entry per joint. Gains are finite and non-negative. |
| `joint_pos_action_scale` | Positive. Defaults to `0.25`. |
| `vx_range`, `vy_range`, `wz_range` | Command ranges, low to high. Other `*_range` fields are optional. |
| `use_onnx` | Not `false`. |

The graph's inputs must be exactly `policy_inputs` plus the carries: the runtime feeds every graph
input, and refuses a bundle with an input it does not feed. Every `policy_outputs` entry must be a
graph output, and `motor_targets`, `stiffness` and `damping` must each have one value per
`policy_joint_names` entry.

## Observations the runtime computes

- `joint_pos` is measured relative to `default_pose`, in `policy_joint_names` order.
- `velocity_commands` is the operator command after an exponential moving average.
- `base_ang_vel` and `projected_gravity` come from the IMU.
- `joint_vel` is measured in `policy_joint_names` order.
- `measured_total_current` is the sum of the measured currents of the policy joints.

Train with the same definitions, and model sensor latency in simulation. The runtime does not
compensate for it.

Versions within a major schema version add only optional fields. Breaking changes increment
`bundle_schema_version`.

## Custom state machine

The robot's `custom-motor-control` service runs bundles from a custom policies folder:
`state_machine.json` next to the bundles, copied to the robot's `/var/lib/fauna/custom_policies/`.
`state_machine.schema.json` is its JSON Schema, and `state_machine.py` writes it
(`scripts/export.py --custom-policies DIR`) and checks it with the rules the schema cannot express
(`python -m fauna_lab.deploy DIR`). `"schema_version": 1` is required; the robot refuses a newer version than it
reads. Every other key is a mode name; a mode is:

| Field | Rule |
|---|---|
| `policy` | Required. The bundle's folder on the robot: `/workspace/custom_policies/<folder>/`. |
| `transitions` | `{target: {}}` for each mode it can switch to, all in the same file. A transition may set `preconditions` (`commanded_velocity_limit`, `commanded_roll_pitch_height_limit`, `joint_pos_limit`) and `steps`, bundles run on the way (`policy`, `terminations`). |
| `finish_transition` | The mode to return to when the policy finishes. A mode needs `transitions` or `finish_transition`. |
| `gamepad_index` | `0` to `15`, once each. One mode must have `0`: the robot damps with its policy before a mode is selected. |
| `terminations` | `bad_projected_gravity` (`threshold_rad`), `joint_position` (`{joint: [min, max]}`), `joint_velocity` (`threshold_rads`). |
| `display_name`, `description`, `tags` | Shown in the robot's mode graph. |
| `entry_crossfade_steps`, `max_exit_crossfade_steps` | Crossfade into and out of the policy, in policy steps. |
| `allow_motor_disconnects`, `allow_collision_avoidance`, `override_gripper_from_teleop`, `arm_gravity_compensation`, `arm_self_collision` | Optional flags, off by default. |
