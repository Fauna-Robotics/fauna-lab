# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sim 6.0 compatibility shim.

Sim 6.0 ships ``isaacsim.core.utils`` / ``isaacsim.core.prims`` as kit
extensions that are NOT auto-loaded by AppLauncher; importing them raises
ModuleNotFoundError until ``omni.kit.app``'s extension manager enables them.

In Sim 5.x these were eagerly enabled, so existing code did
``import isaacsim.core.utils.stage as stage_utils`` directly. Rather than
rewrite every call site, modules that touch these can ``from
fauna_lab.envs._isaacsim_compat import enable_isaacsim_core`` first.

Also installs aliases for paths that Lab develop targets but Sim 6.0.0-dev2
doesn't actually expose yet (notably ``omni.physics.tensors.api``).

Idempotent: subsequent calls are no-ops.
"""

from __future__ import annotations

_enabled = False


_appwindow_enabled = False


def enable_omni_appwindow() -> None:
    """Force-enable ``omni.appwindow`` (kit ext) so non-headless code can import it.

    Lab v3 / Sim 6.0 doesn't auto-enable ``omni.appwindow`` even when running with
    a window — controllable command modules (gamepad, keyboard) need it for
    keyboard handles. Call before the ``import omni.appwindow`` line. No-op if
    already enabled.
    """
    global _appwindow_enabled
    if _appwindow_enabled:
        return

    import omni.kit.app  # noqa: PLC0415

    em = omni.kit.app.get_app().get_extension_manager()
    em.set_extension_enabled_immediate("omni.appwindow", True)
    _appwindow_enabled = True


def enable_isaacsim_core() -> None:
    """Enable the kit extensions ``fauna_lab`` imports directly.

    In Isaac Sim 6.0.1 most ``isaacsim.core`` helpers live in ``isaaclab.sim.utils``
    (plain import, no extension), but the batched prim wrapper ``XformPrim`` lives in
    the ``isaacsim.core.experimental.prims`` extension, which AppLauncher does not
    auto-enable. Force-enable it here.

    Must be called *after* ``AppLauncher`` initialization. Safe to call
    repeatedly; a no-op when no app is running (import-only / test contexts).
    """
    global _enabled
    if _enabled:
        return

    try:
        import omni.kit.app  # noqa: PLC0415
    except Exception:
        return

    em = omni.kit.app.get_app().get_extension_manager()
    em.set_extension_enabled_immediate("isaacsim.core.experimental.prims", True)

    _enabled = True
