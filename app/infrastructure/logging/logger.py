"""
Session logger — the ONE logging module.

Everything the app logs goes to stdout, one compact line per checkpoint:
in production the deploy redirects stdout+stderr into uvicorn.log, so
`tail -f uvicorn.log` is the live view; in dev it is the console. The app
keeps no log file of its own — history lives in uvicorn.log (append mode
survives restarts).

Handler topology (installed here, idempotent per process):
- `route_assignment` (INFO, propagate=False): all feature logging via
  get_logger() — progress checkpoints, warnings, errors with tracebacks.
- root logger (WARNING): covers the stdlib module loggers that have no
  handlers of their own (app.core.config, pricebook.calculator,
  helpers.routing, …) so their warnings reach the same live view, formatted.
uvicorn's own loggers stop propagating before root and are untouched.
"""

import logging
import sys

_LOGGER_NAME = "route_assignment"
_CONSOLE_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"

_ROOT_CONSOLE_INSTALLED = False


def _install_root_console() -> None:
    """WARNING+ stdout handler on the root logger so the handler-less stdlib
    module loggers reach the live view, formatted. Idempotent per process;
    `route_assignment` has propagate=False, so session records never double
    here."""
    global _ROOT_CONSOLE_INSTALLED
    if _ROOT_CONSOLE_INSTALLED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt=_CONSOLE_DATEFMT))
    logging.getLogger().addHandler(handler)
    _ROOT_CONSOLE_INSTALLED = True


class RouteAssignmentLogger:
    """Thin wrapper over the `route_assignment` stdlib logger. The wrapper
    methods keep the historical call signature (optional file_context prefix,
    exc_info on error) so feature modules don't change."""

    def __init__(self):
        # stdout must be UTF-8 (this codebase logs emoji) and line-buffered
        # (live tail under the production nohup redirect). reconfigure()
        # mutates sys.stdout in place, so every existing reference sees it.
        # Under a redirect stdout can be cp1252 (Windows) or even ASCII
        # (Linux with LANG=C) — without this the first emoji record would
        # raise UnicodeEncodeError inside logging's emit.
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                                   line_buffering=True)

        self.logger = logging.getLogger(_LOGGER_NAME)
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        # propagate=False: with a root handler installed, propagation would
        # print every session record twice.
        self.logger.propagate = False

        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter(
            _CONSOLE_FORMAT, datefmt=_CONSOLE_DATEFMT))
        self.logger.addHandler(console)

        _install_root_console()
        self.logger.info("🚀 ucruise logging ready (stdout; prod tail: uvicorn.log)")

    def info(self, message, file_context=None):
        """Add info method with optional file context"""
        if file_context:
            self.logger.info(f"[{file_context}] {message}")
        else:
            self.logger.info(message)

    def warning(self, message, file_context=None, exc_info=False):
        """Add warning method with optional file context; pass exc_info=True
        from an except block to log the full traceback."""
        if file_context:
            self.logger.warning(f"[{file_context}] {message}", exc_info=exc_info)
        else:
            self.logger.warning(message, exc_info=exc_info)

    def error(self, message, file_context=None, exc_info=False):
        """Add error method with optional file context; pass exc_info=True
        from an except block to log the full traceback."""
        if file_context:
            self.logger.error(f"[{file_context}] {message}", exc_info=exc_info)
        else:
            self.logger.error(message, exc_info=exc_info)

    def critical(self, message, file_context=None):
        """Add critical method with optional file context"""
        if file_context:
            self.logger.critical(f"[{file_context}] {message}")
        else:
            self.logger.critical(message)

    def debug(self, message, file_context=None):
        """Add debug method with optional file context (invisible at the
        default INFO level)."""
        if file_context:
            self.logger.debug(f"[{file_context}] {message}")
        else:
            self.logger.debug(message)


# Global logger singleton
route_logger = None


def get_logger():
    global route_logger
    if route_logger is None:
        route_logger = RouteAssignmentLogger()
    return route_logger


def start_session():
    """Lifespan hook — kept for main.py. The logger (and its handlers) exist
    from first import (feature modules call get_logger() at module level),
    so there is nothing to rebuild per server run."""
    return get_logger()
