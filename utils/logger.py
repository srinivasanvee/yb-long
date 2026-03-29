import logging
import time
from functools import wraps


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def timed_phase(phase_name: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            logger = get_logger("pipeline")
            logger.info(f"=== START: {phase_name} ===")
            start = time.time()
            result = fn(*args, **kwargs)
            elapsed = time.time() - start
            logger.info(f"=== END: {phase_name} ({elapsed:.1f}s) ===")
            return result
        return wrapper
    return decorator
