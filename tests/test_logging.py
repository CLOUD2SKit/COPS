"""Tests for package-specific COPS logging configuration."""

from contextlib import contextmanager
import logging
import os
import queue
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cops
import pytest

from cops._logging import process_pool_logging


def _subprocess_environment(**updates):
    env = os.environ.copy()
    env.pop("COPS_LOG_LEVEL", None)
    env.pop("PYTEST_CURRENT_TEST", None)
    env["COPS_SHOW_BANNER"] = "0"
    env.update(updates)
    return env


def test_import_configures_info_output_without_touching_root_logger():
    script = """
import logging

root_logger = logging.getLogger()
root_handlers = tuple(root_logger.handlers)

import cops

logging.getLogger("cops.smoke").debug("COPS_DEBUG_HIDDEN")
logging.getLogger("cops.smoke").info("COPS_LOG_VISIBLE")
logging.getLogger("cops.smoke").warning("COPS_WARNING_VISIBLE")
print(f"ROOT_UNCHANGED={tuple(root_logger.handlers) == root_handlers}")
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(),
    )

    assert "INFO: cops.smoke: COPS_LOG_VISIBLE" in result.stdout
    assert "WARNING: cops.smoke: COPS_WARNING_VISIBLE" in result.stdout
    assert "COPS_DEBUG_HIDDEN" not in result.stdout
    assert "ROOT_UNCHANGED=True" in result.stdout


@pytest.mark.parametrize(
    ("environment_level", "visible", "hidden"),
    [
        ("ERROR", ("ERROR_MESSAGE",), ("DEBUG_MESSAGE", "INFO_MESSAGE", "WARNING_MESSAGE")),
        ("OFF", (), ("DEBUG_MESSAGE", "INFO_MESSAGE", "WARNING_MESSAGE", "ERROR_MESSAGE")),
        ("0", (), ("DEBUG_MESSAGE", "INFO_MESSAGE", "WARNING_MESSAGE", "ERROR_MESSAGE")),
        ("DEBUG", ("DEBUG_MESSAGE", "INFO_MESSAGE", "WARNING_MESSAGE", "ERROR_MESSAGE"), ()),
    ],
)
def test_environment_log_level_controls_output(environment_level, visible, hidden):
    script = """
import logging
import cops

logger = logging.getLogger("cops.smoke")
logger.debug("DEBUG_MESSAGE")
logger.info("INFO_MESSAGE")
logger.warning("WARNING_MESSAGE")
logger.error("ERROR_MESSAGE")
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(COPS_LOG_LEVEL=environment_level),
    )

    for message in visible:
        assert message in result.stdout
    for message in hidden:
        assert message not in result.stdout


def test_explicit_configuration_overrides_environment_log_level():
    script = """
import logging
import cops

logger = logging.getLogger("cops.smoke")
logger.warning("HIDDEN_WARNING")
cops.configure_logging(level=logging.DEBUG)
logger.debug("EXPLICIT_DEBUG")
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(COPS_LOG_LEVEL="OFF"),
    )

    assert "HIDDEN_WARNING" not in result.stdout
    assert "DEBUG: cops.smoke: EXPLICIT_DEBUG" in result.stdout


def test_banner_is_shown_by_default_and_has_independent_off_switch():
    script = "import cops"
    default_env = _subprocess_environment()
    default_env.pop("COPS_SHOW_BANNER")

    shown = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=default_env,
    )
    hidden = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(COPS_SHOW_BANNER="0"),
    )

    assert "GPL-3.0-or-later" in shown.stdout
    assert "GPL-3.0-or-later" not in hidden.stdout


def test_banner_is_shown_only_in_main_spawn_process(tmp_path):
    script_path = tmp_path / "spawn_banner_smoke.py"
    script_path.write_text(
        textwrap.dedent(
            """
            import multiprocessing

            import cops


            def worker():
                return None


            if __name__ == "__main__":
                context = multiprocessing.get_context("spawn")
                manager = context.Manager()
                manager.shutdown()

                workers = [context.Process(target=worker) for _ in range(2)]
                for process in workers:
                    process.start()
                for process in workers:
                    process.join()
                    assert process.exitcode == 0
            """
        )
    )
    env = _subprocess_environment()
    env.pop("COPS_SHOW_BANNER")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    assert result.stdout.count("Copyright (C)") == 1


def test_import_respects_existing_package_handler():
    script = """
import logging
import sys

logger = logging.getLogger("cops")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("APP:%(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False

import cops

cops.configure_logging(level=logging.DEBUG)
logging.getLogger("cops.smoke").info("APP_OWNS_OUTPUT")
print(f"HANDLER_COUNT={len(logger.handlers)}")
print(f"PROPAGATE={logger.propagate}")
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(),
    )

    assert result.stdout.count("APP:APP_OWNS_OUTPUT") == 1
    assert "HANDLER_COUNT=1" in result.stdout
    assert "PROPAGATE=False" in result.stdout


def test_configure_logging_is_public_and_idempotent():
    logger = cops.configure_logging()
    cops.configure_logging()

    managed_handlers = [
        handler
        for handler in logger.handlers
        if handler.get_name() == "cops.console"
    ]

    assert logger is logging.getLogger("cops")
    assert logger.level == logging.INFO
    assert logger.propagate is False
    assert len(managed_handlers) == 1


def test_configure_logging_does_not_modify_root_handlers():
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)

    cops.configure_logging()

    assert root_logger.handlers == original_handlers


class _TestManager:
    def __init__(self):
        self.was_shutdown = False

    def Queue(self, maxsize):
        return queue.Queue(maxsize)

    def shutdown(self):
        self.was_shutdown = True


class _TestMultiprocessingContext:
    def __init__(self, manager):
        self.manager = manager

    def Manager(self):
        return self.manager


def test_process_pool_logging_restores_logger_after_exception():
    logger = logging.getLogger("cops")
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    manager = _TestManager()

    with pytest.raises(RuntimeError, match="worker failed"):
        with process_pool_logging(_TestMultiprocessingContext(manager)):
            assert [handler.get_name() for handler in logger.handlers] == [
                "cops.queue"
            ]
            raise RuntimeError("worker failed")

    assert logger.handlers == original_handlers
    assert logger.level == original_level
    assert logger.propagate is original_propagate
    assert manager.was_shutdown is True


def test_process_pool_logging_restores_an_unconfigured_logger():
    logger = logging.getLogger("cops")
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    manager = _TestManager()

    try:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
        logger.propagate = False

        with process_pool_logging(_TestMultiprocessingContext(manager)):
            assert [handler.get_name() for handler in logger.handlers] == [
                "cops.queue"
            ]

        assert logger.handlers == []
        assert logger.level == logging.NOTSET
        assert logger.propagate is False
        assert manager.was_shutdown is True
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        for handler in original_handlers:
            logger.addHandler(handler)
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_level2_pool_uses_worker_logging_initializer():
    from cops.analysis import (
        configure_worker_logging,
        parallel_processing_DatasetGroupBy,
    )

    logging_context = SimpleNamespace(
        mp_context=object(),
        queue=object(),
        level=logging.INFO,
    )

    @contextmanager
    def fake_process_pool_logging():
        yield logging_context

    future = MagicMock()
    future.result.return_value = ("processed", "group")
    executor = MagicMock()
    executor.__enter__.return_value.submit.return_value = future

    with patch("cops.analysis.process_pool_logging", fake_process_pool_logging):
        with patch(
            "concurrent.futures.ProcessPoolExecutor",
            return_value=executor,
        ) as pool:
            result = parallel_processing_DatasetGroupBy(
                [("group", object())],
                num_workers=2,
                parallel_method="concurrent_futures",
            )

    assert result == [("processed", "group")]
    pool.assert_called_once_with(
        max_workers=2,
        mp_context=logging_context.mp_context,
        initializer=configure_worker_logging,
        initargs=(logging_context.queue, logging.INFO),
    )


def test_spawned_worker_warning_is_formatted_once(tmp_path):
    script_path = tmp_path / "spawn_logging_smoke.py"
    script_path.write_text(
        textwrap.dedent(
            """
            import logging
            import multiprocessing

            import cops
            from cops.analysis import parallel_processing_images


            def warn_worker(message):
                logging.getLogger("cops.analysis").warning(message)
                return message


            if __name__ == "__main__":
                multiprocessing.set_start_method("spawn", force=True)
                cops.configure_logging(
                    level=logging.INFO,
                    fmt="%(levelname)s: %(processName)s: %(name)s: %(message)s",
                )
                results = parallel_processing_images(
                    [("WORKER_TAS_WARNING",)],
                    num_workers=2,
                    parallel_method="concurrent_futures",
                    worker_fn=warn_worker,
                )
                print(f"RESULTS={results!r}")
            """
        )
    )

    result = subprocess.run(
        [sys.executable, str(script_path)],
        check=True,
        capture_output=True,
        text=True,
        env=_subprocess_environment(COPS_LOG_LEVEL="INFO"),
        timeout=60,
    )

    assert (
        "INFO: MainProcess: cops.analysis: "
        "Processing 1 image task(s) with 2 worker process(es)"
    ) in result.stdout
    worker_warning = re.findall(
        r"WARNING: SpawnProcess-\d+: cops\.analysis: WORKER_TAS_WARNING",
        result.stdout,
    )
    assert len(worker_warning) == 1
    assert "RESULTS=['WORKER_TAS_WARNING']" in result.stdout
