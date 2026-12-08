import math
from typing import Union
from numbers import Number
from algDiff.operatorOverloading.tangent_mode.dualNumber import DualNumber


def sin(x: Union[DualNumber, Number]):
    if isinstance(x, Number):
        return math.sin(x)
    elif isinstance(x, DualNumber):
        return DualNumber(
            math.sin(x.primal),
            x.tangent * math.cos(x.primal),
        )
    raise TypeError(f"Operand of type {type(x)} is not supported.")


def cos(x: Union[DualNumber, Number]):
    if isinstance(x, Number):
        return math.cos(x)
    elif isinstance(x, DualNumber):
        return DualNumber(
            math.cos(x.primal),
            -x.tangent * math.sin(x.primal),
        )
    raise TypeError(f"Operand of type {type(x)} is not supported.")
