"""Local web app: a FastAPI backend (`server`, `case`, `jobs`) and the hand-written front end in `static/`."""
from __future__ import annotations

import os

import SimpleITK as sitk

THREAD_VARIABLES = ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def limit_threads(count: int | None = None) -> int:
    """Cap the threads of ITK filters in this process and of numerical libraries in the processes it starts.

    Left alone, every ITK filter uses all cores of the machine. The default is at most four."""
    count = count or min(4, os.cpu_count() or 1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(count)
    for name in THREAD_VARIABLES:
        os.environ[name] = str(count)
    return count
