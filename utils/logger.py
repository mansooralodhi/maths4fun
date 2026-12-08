from typing import Callable
from functools import wraps

DEBUG_Obj = False
DEBUG_Ops = False

"""Logging decorators used by numerical and graph operations."""
def log_new(f: Callable) -> Callable:
    @wraps(f)
    def wrapper(*args, **kwargs):
        if DEBUG_Obj:
            print(f"Module: {f.__module__.split('.')[-1]}, Function: {f.__name__}, "
                  f"Args: ({args[0].__name__}, {args[1:]}), Kwargs: {kwargs}")
        return f(*args, **kwargs)

    return wrapper


def log_fun(f: Callable) -> Callable:
    @wraps(f)
    def wrapper(*args, **kwargs):
        result = f(*args, **kwargs)
        if DEBUG_Ops:
            print(
                f"Module: {f.__module__.split('.')[-1]}, Function {f.__name__}, Input: {args, kwargs}, Output: {result}")
        return result

    return wrapper
