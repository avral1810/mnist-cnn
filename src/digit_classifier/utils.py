from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import Any


def time_execution(func: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = perf_counter()
        result = func(*args, **kwargs)
        elapsed = perf_counter() - start_time

        print(f"{func.__name__} completed in {elapsed:.2f} seconds")
        return result

    return wrapper