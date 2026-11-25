"""Logging configuration for COPS applications and parallel workflows."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from logging.handlers import QueueHandler, QueueListener
import multiprocessing
import sys
from typing import Any, Iterator, TextIO


_LOGGER_NAME = "cops"
_CONSOLE_HANDLER_NAME = "cops.console"
_QUEUE_HANDLER_NAME = "cops.queue"
DEFAULT_CONSOLE_FORMAT = "%(levelname)s: %(name)s: %(message)s"
OFF_LOG_LEVEL = logging.CRITICAL + 1
_ENVIRONMENT_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
    "OFF": OFF_LOG_LEVEL,
    "NONE": OFF_LOG_LEVEL,
    "FALSE": OFF_LOG_LEVEL,
    "0": OFF_LOG_LEVEL,
}


def _is_output_handler(handler: logging.Handler) -> bool:
    """Return whether *handler* can emit a record."""
    return not isinstance(handler, logging.NullHandler)


def _effective_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Collect handlers that currently receive records from *logger*."""
    handlers: list[logging.Handler] = []
    seen: set[int] = set()
    current: logging.Logger | None = logger

    while current is not None:
        for handler in current.handlers:
            if _is_output_handler(handler) and id(handler) not in seen:
                handlers.append(handler)
                seen.add(id(handler))

        if not current.propagate:
            break
        current = current.parent

    return handlers


def _replace_handlers(
    logger: logging.Logger,
    handlers: list[logging.Handler],
) -> None:
    """Replace handlers using the logger's lock-aware public methods."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    for handler in handlers:
        logger.addHandler(handler)


def configure_logging(
    level: int | str = logging.INFO,
    *,
    stream: TextIO | None = None,
    fmt: str = DEFAULT_CONSOLE_FORMAT,
    force: bool = False,
) -> logging.Logger:
    """Configure an idempotent console handler for COPS loggers only.

    The root logger is left unchanged, so importing COPS does not reconfigure
    logging for Jupyter, NRC-SPIFpy, matplotlib, or an embedding application.
    Repeated calls update the existing COPS-managed handler instead of adding
    duplicate output handlers. Existing application-owned handlers are left
    unchanged unless ``force=True``.
    """
    logger = logging.getLogger(_LOGGER_NAME)

    handler = next(
        (
            existing
            for existing in logger.handlers
            if existing.get_name() == _CONSOLE_HANDLER_NAME
        ),
        None,
    )

    application_handlers = [
        existing
        for existing in logger.handlers
        if existing is not handler and _is_output_handler(existing)
    ]
    if handler is None and application_handlers and not force:
        return logger

    if force:
        for existing in application_handlers:
            logger.removeHandler(existing)

    if handler is None:
        handler = logging.StreamHandler(sys.stdout if stream is None else stream)
        handler.set_name(_CONSOLE_HANDLER_NAME)
        logger.addHandler(handler)
    elif stream is not None and isinstance(handler, logging.StreamHandler):
        handler.setStream(stream)

    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt))
    logger.setLevel(level)
    logger.propagate = False
    return logger


def configure_default_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Install the COPS handler unless the package logger is already configured."""
    logger = logging.getLogger(_LOGGER_NAME)
    if any(_is_output_handler(handler) for handler in logger.handlers):
        return logger
    return configure_logging(level=level)


def environment_flag(name: str, *, default: bool = False) -> bool:
    """Read a conventional boolean environment variable."""
    import os

    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def environment_log_level(
    name: str = "COPS_LOG_LEVEL",
    *,
    default: int = logging.INFO,
) -> int:
    """Resolve a COPS log level from an environment variable.

    Accepted values are the standard level names plus ``OFF``. ``0`` is an
    alias for ``OFF`` so environment files can use a simple boolean-like value.
    Invalid values fall back to ``default`` rather than breaking package import.
    """
    import os

    value = os.environ.get(name)
    if value is None:
        return default
    return _ENVIRONMENT_LOG_LEVELS.get(value.strip().upper(), default)


def configure_worker_logging(queue: Any, level: int) -> None:
    """Route COPS records from a process-pool worker to the main listener."""
    logger = logging.getLogger(_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    queue_handler = QueueHandler(queue)
    queue_handler.set_name(_QUEUE_HANDLER_NAME)
    logger.addHandler(queue_handler)
    logger.setLevel(level)
    logger.propagate = False


@dataclass(frozen=True)
class ProcessPoolLogging:
    """Resources passed to a ``ProcessPoolExecutor``."""

    mp_context: Any
    queue: Any
    level: int


@contextmanager
def process_pool_logging(
    mp_context: Any | None = None,
) -> Iterator[ProcessPoolLogging]:
    """Serialize COPS main/worker records through one main-process listener.

    This context does not configure the root logger. It temporarily routes the
    ``cops`` logger through a manager-backed queue and restores its complete
    state even when worker creation or result collection raises an exception.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if any(
        handler.get_name() == _QUEUE_HANDLER_NAME
        for handler in logger.handlers
    ):
        raise RuntimeError("COPS process-pool logging is already active")

    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    manager = None
    listener = None
    queue_handler = None
    listener_started = False

    try:
        destination_handlers = _effective_handlers(logger)
        if not destination_handlers:
            configure_logging()
            destination_handlers = _effective_handlers(logger)

        context = mp_context or multiprocessing.get_context()
        effective_level = logger.getEffectiveLevel()
        manager = context.Manager()
        queue = manager.Queue(-1)
        listener = QueueListener(
            queue,
            *destination_handlers,
            respect_handler_level=True,
        )
        queue_handler = QueueHandler(queue)
        queue_handler.set_name(_QUEUE_HANDLER_NAME)

        _replace_handlers(logger, [queue_handler])
        logger.setLevel(effective_level)
        logger.propagate = False
        listener.start()
        listener_started = True
        yield ProcessPoolLogging(context, queue, effective_level)
    finally:
        _replace_handlers(logger, original_handlers)
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        try:
            if listener_started and listener is not None:
                listener.stop()
        finally:
            try:
                if queue_handler is not None:
                    queue_handler.close()
            finally:
                if manager is not None:
                    manager.shutdown()
