import logging


def setup_logging(log_file=None, level=logging.INFO, fmt="%(message)s"):
    """Send `logging` output to the console (and to `log_file` if given).

    The training engine reports progress with `logging.info`, so call this once
    (e.g. at the top of a notebook) to see it.
    """
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        handlers.insert(0, logging.FileHandler(log_file))
    logging.basicConfig(level=level, handlers=handlers, format=fmt, force=True)
