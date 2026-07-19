import os
import time

def get_timestamp():
    """
    Returns a clean timestamp string for log file names or session IDs.
    """
    return time.strftime("%Y%m%d_%H%M%S")

def format_time(seconds):
    """
    Formats a duration in seconds into H:M:S format.
    """
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{int(h)}h {int(m)}m {int(s)}s"
    return f"{int(m)}m {int(s)}s"
