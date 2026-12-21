"""Light mode (D24): keep the laptop usable while songmidi runs.

- CPU: at most CPU_THREADS threads for torch/numpy (set before they start their pools)
- GPU: torch may allocate at most GPU_FRACTION of the card's memory
- Windows: the process runs at below-normal priority, so other apps always come first
"""

from __future__ import annotations

import os
import sys

CPU_THREADS = 4
GPU_FRACTION = 0.5  # 3 GB of the 6 GB RTX 4050
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ  # Kaggle GPUs are not the laptop: no caps


def limit_threads_env() -> None:
    """Call before numpy/torch are imported: their thread pools read these once."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(CPU_THREADS))


def lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        below_normal = 0x00004000
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal)


def limit_torch() -> None:
    import torch

    torch.set_num_threads(CPU_THREADS)
    if torch.cuda.is_available() and not ON_KAGGLE:
        torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
