from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

_DLL_DIRECTORY_HANDLES: list[object] = []
_LOADED_DLLS: list[object] = []


def prepare_cuda_runtime() -> tuple[bool, str]:
    """Make pip-installed NVIDIA DLLs visible and verify the libraries CT2 needs."""
    if sys.platform != "win32":
        return True, "Windows CUDA DLL preflight is not required on this platform."
    candidate_directories: list[Path] = []
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ModuleNotFoundError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for package_dir in spec.submodule_search_locations:
            binary_dir = Path(package_dir) / "bin"
            if binary_dir.is_dir():
                candidate_directories.append(binary_dir)
    if candidate_directories:
        existing_path = os.environ.get("PATH", "")
        additions = os.pathsep.join(str(path) for path in candidate_directories)
        os.environ["PATH"] = additions + os.pathsep + existing_path
        if hasattr(os, "add_dll_directory"):
            for directory in candidate_directories:
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(directory))
    missing: list[str] = []
    for library in ("cublas64_12.dll", "cudnn64_9.dll"):
        try:
            _LOADED_DLLS.append(ctypes.WinDLL(library))
        except OSError:
            missing.append(library)
    if missing:
        return (
            False,
            "Required CUDA runtime libraries are unavailable: "
            + ", ".join(missing)
            + ". Run scripts\\setup_gpu.bat, then restart the application.",
        )
    return True, "Required CUDA runtime libraries loaded successfully."
