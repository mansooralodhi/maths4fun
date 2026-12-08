"""Numerical finite differences for checking automatic derivatives."""

import math
from typing import Any, Callable, Optional, Sequence


def forward_difference(
    function: Callable[..., Any],
    args: Sequence[float],
    wrt_arg: Optional[Sequence[int]] = None,
    h: float = 1e-6,
) -> dict[str, Any]:
    """Approximate a directional derivative using a forward difference.

    ``wrt_arg`` is a direction vector containing zeros and ones. A single 1
    estimates one partial derivative; multiple ones estimate the sum of those
    partial derivatives. Omitting it uses the all-ones direction.
    """
    if not args:
        raise ValueError("Provide at least one input value.")
    if not math.isfinite(h) or h <= 0:
        raise ValueError("h must be a positive finite number.")

    direction = [1] * len(args) if wrt_arg is None else list(wrt_arg)
    if len(args) != len(direction):
        raise ValueError("args and wrt_arg must have the same length.")
    if any(value not in (0, 1) for value in direction):
        raise ValueError("wrt_arg entries must be 0 or 1.")

    shifted_args = [
        value + h * seed for value, seed in zip(args, direction)
    ]
    primal = function(*args)
    derivative = (function(*shifted_args) - primal) / h
    return {"primal": primal, "derivative": derivative}


def froward_difference(*args, **kwargs):
    """Deprecated compatibility alias; use :func:`forward_difference`."""
    return forward_difference(*args, **kwargs)
