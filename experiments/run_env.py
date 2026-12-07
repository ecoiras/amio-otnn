"""Record the computing environment in every JSON log.

Results are reproducible statistically but not bit-for-bit across GPUs, drivers or
PyTorch/CUDA versions, so each log states where it was produced.
"""
import platform

import torch


def environment() -> dict:
    """GPU, PyTorch, CUDA and Python versions of the current run."""
    cuda = torch.cuda.is_available()
    return {
        "device": "cuda" if cuda else "cpu",
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def record(results: dict, part: str = None) -> dict:
    """Store the environment in `results`: under "environment" for a whole run, or under
    "environment_by_part"[part] when a script saves one part of a larger log."""
    if part is None:
        results["environment"] = environment()
    else:
        results.setdefault("environment_by_part", {})[part] = environment()
    return results
