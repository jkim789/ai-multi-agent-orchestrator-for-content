"""Shared per-task trace context for tool-level logging.

Allows lower-level tool wrappers to emit traces without directly depending
on orchestration code internals.
"""

from contextvars import ContextVar, Token
from typing import Callable, Optional


TraceLogger = Callable[..., None]

_current_task_id: ContextVar[Optional[str]] = ContextVar("current_task_id", default=None)
_trace_logger: ContextVar[Optional[TraceLogger]] = ContextVar("trace_logger", default=None)


def set_trace_context(task_id: str, trace_logger: TraceLogger) -> tuple[Token, Token]:
    """Set the active task and logger for tool-level trace emission."""
    task_token = _current_task_id.set(task_id)
    logger_token = _trace_logger.set(trace_logger)
    return task_token, logger_token


def reset_trace_context(task_token: Optional[Token], logger_token: Optional[Token]) -> None:
    """Reset trace context tokens created by set_trace_context."""
    if task_token is not None:
        _current_task_id.reset(task_token)
    if logger_token is not None:
        _trace_logger.reset(logger_token)


def get_trace_context() -> tuple[Optional[str], Optional[TraceLogger]]:
    """Get the active task id and trace logger callback."""
    return _current_task_id.get(), _trace_logger.get()
