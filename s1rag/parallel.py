"""Bounded parallel execution that saves completed items before raising failures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TypeVar

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def map_and_save(
        items: Sequence[_Item],
        worker: Callable[[_Item], _Result],
        on_result: Callable[[_Result], None],
        *,
        max_workers: int,
        error_label: str = "tasks",
) -> list[_Result]:
    """Run `worker` over `items` in parallel, calling `on_result` as each succeeds, then raise any errors."""
    if not items:
        return []
    results: list[_Result] = []
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(worker, item) for item in items]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:  # noqa: BLE001 - keep results already paid for, then raise
                errors.append(error)
                continue
            on_result(result)
            results.append(result)
    if errors:
        raise ExceptionGroup(f"{len(errors)} of {len(items)} {error_label} failed; a rerun retries only those", errors)
    return results
