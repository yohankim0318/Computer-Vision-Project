"""Simple logger setup using loguru."""

from loguru import logger as log
import sys

log.remove()
log.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        level="INFO", colorize=True)
log.add("logs/system.log", rotation="10 MB", retention="7 days", level="DEBUG")
