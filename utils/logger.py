import os
import logging
from logging.handlers import RotatingFileHandler

def setup_logger(name="action_detection", log_file="app.log"):
    """
    Sets up a logger that outputs to both console and a rotating file.
    """
    # Import config inside function to avoid circular import issues
    from config import LOGS_DIR
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    logger = logging.getLogger(name)
    
    # If the logger is already configured, don't add handlers again
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler
    log_path = os.path.join(LOGS_DIR, log_file)
    try:
        file_handler = RotatingFileHandler(log_path, maxBytes=5*1024*1024, backupCount=3)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not create log file handler: {e}")
        
    return logger
