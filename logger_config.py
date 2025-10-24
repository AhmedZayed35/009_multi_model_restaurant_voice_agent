import logging
import os
from logging.handlers import RotatingFileHandler

# ==============================
# CONFIGURATION
# ==============================
LOG_DIR = "logs"
LOG_FILE = "app.log"
MAX_LOG_SIZE = 5 * 1024 * 1024  # 5 MB per file
BACKUP_COUNT = 5                # keep 5 old log files

# Ensure logs folder exists
os.makedirs(LOG_DIR, exist_ok=True)

# ==============================
# LOG FORMATTERS
# ==============================
LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] — %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ==============================
# HANDLERS
# ==============================

# File Handler (for permanent logs)
file_handler = RotatingFileHandler(
    os.path.join(LOG_DIR, LOG_FILE),
    maxBytes=MAX_LOG_SIZE,
    backupCount=BACKUP_COUNT,
    encoding='utf-8'
)
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
file_handler.setFormatter(file_formatter)

# Console Handler (for real-time readable logs)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
console_formatter = logging.Formatter(
    "\033[92m" + LOG_FORMAT + "\033[0m",  # green text
    datefmt=DATE_FORMAT
)
console_handler.setFormatter(console_formatter)

# ==============================
# LOGGER
# ==============================
logger = logging.getLogger("app_logger")
logger.setLevel(logging.DEBUG)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Prevent duplicate logs if imported multiple times
logger.propagate = False