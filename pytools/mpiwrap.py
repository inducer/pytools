"""See pytools.prefork for this module's reason for being."""
from __future__ import annotations

import mpi4py.rc


mpi4py.rc.initialize = False

from mpi4py.MPI import *  # ruff:ignore[star-import]

import pytools.prefork


pytools.prefork.enable_prefork()


if Is_initialized():  # ruff:ignore[possibly-undefined-name-with-star-import]
    raise RuntimeError("MPI already initialized before MPI wrapper import")


def InitWithAutoFinalize(*args, **kwargs):  # ruff:ignore[non-lowercase-function-name]
    result = Init(*args, **kwargs)  # ruff:ignore[possibly-undefined-name-with-star-import]
    import atexit
    atexit.register(Finalize)  # # ruff:ignore[possibly-undefined-name-with-star-import]
    return result
