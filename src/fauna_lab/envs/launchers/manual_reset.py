# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Press R in the GUI to reset every env during inference.

The key press only sets a flag. The next ``env.step()`` then reports a done for every env
from the termination manager, so the env resets through its normal termination path and
every consumer of ``dones`` / ``episode_length_buf`` clears its per-episode state exactly
as it does for an automatic reset.
"""

from __future__ import annotations

import carb  # type: ignore
import torch

from fauna_lab.envs.headless import HEADLESS

RESET_KEY = "R"


class ManualReset:
    def __init__(self, env) -> None:
        self._requested = False
        self._input = None
        self._keyboard = None
        self._sub = None
        self._wrap_termination_term(env.unwrapped.termination_manager)
        self._subscribe_keyboard()

    @property
    def active(self) -> bool:
        return self._sub is not None

    def request(self) -> None:
        self._requested = True

    def _wrap_termination_term(self, term_mgr) -> None:
        # A time-out term makes the manual reset a truncation, like an episode-length reset.
        names = list(term_mgr.active_terms)
        name = next((n for n in names if term_mgr.get_term_cfg(n).time_out), names[0])
        term_cfg = term_mgr.get_term_cfg(name)
        func = term_cfg.func

        def func_with_manual_reset(env, **kwargs):
            dones = func(env, **kwargs)
            if not self._requested:
                return dones
            self._requested = False
            print("Resetting all envs.")
            return torch.ones_like(dones, dtype=torch.bool)

        term_cfg.func = func_with_manual_reset
        term_mgr.set_term_cfg(name, term_cfg)

    def _subscribe_keyboard(self) -> None:
        if HEADLESS:
            return
        try:
            import omni.appwindow  # type: ignore

            self._input = carb.input.acquire_input_interface()
            self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            self._sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)
        except (RuntimeError, AttributeError):
            self._input = self._keyboard = self._sub = None
            return
        print(f"Press {RESET_KEY} in the Isaac Sim window to reset the env(s).")

    def _on_keyboard_event(self, event) -> bool:
        if getattr(event.input, "name", None) == RESET_KEY and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.request()
        return True

    def close(self) -> None:
        if self._sub is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)
            self._input = self._keyboard = self._sub = None
