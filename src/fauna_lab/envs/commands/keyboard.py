# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keyboard subscriptions that do not keep their command term alive."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import carb


def subscribe_keyboard_events(
    input_interface: carb.input.IInput,
    keyboard: carb.input.Keyboard,
    callback: Callable[[carb.input.KeyboardEvent], Any],
) -> int:
    """Subscribe a bound method to keyboard events without a strong reference to its owner.

    carb holds the subscribed callable from C++, where Python's garbage collector
    cannot see it. A bound method there pins its command term, and through the
    term the whole env (scene, PhysX views, GPU buffers), for the life of the
    process. Every env created in one process then stays resident, which a
    config sweep or a repeated eval exhausts GPU memory with.

    The subscription holds a weak method instead, and is released when the owner
    is collected.
    """
    method = weakref.WeakMethod(callback)

    def on_event(event: carb.input.KeyboardEvent, *args: Any) -> Any:
        fn = method()
        # carb reads True as "pass the event to later subscribers" (carb/input/IInput.h),
        # so a collected owner lets every keypress through.
        return fn(event, *args) if fn is not None else True

    subscription = input_interface.subscribe_to_keyboard_events(keyboard, on_event)
    weakref.finalize(callback.__self__, input_interface.unsubscribe_to_keyboard_events, keyboard, subscription)
    return subscription
