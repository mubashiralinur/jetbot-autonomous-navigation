"""A stand-in worker for test_sim.py. It does not import torch, so that it starts quickly."""

import os
from pathlib import Path


def fails_to_start_twice(connection, marker, *_):
    """The first two processes die before they send anything."""
    tries = int(Path(marker).read_text())
    Path(marker).write_text(str(tries + 1))
    if tries < 2:
        os._exit(1)
    connection.send(("ready", None))
