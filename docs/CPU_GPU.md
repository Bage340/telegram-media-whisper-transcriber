# CPU and GPU behavior

The application uses faster-whisper backed by CTranslate2.

## Automatic

Automatic mode resolves a concrete device before the model loads. On Windows it first exposes the
pip-installed NVIDIA `cublas` and `cudnn` binary directories to the process, attempts to load the
required CUDA 12 DLLs, and asks CTranslate2 for usable CUDA devices. Only a successful preflight
selects CUDA; otherwise Automatic selects CPU. A later CUDA inference error is reported and is not
retried on CPU.

## Manual GPU

Manual GPU is strict GPU-only execution. The option is disabled when preflight fails. If CUDA fails
during model loading or inference, processing stops or records the file error as appropriate. This
prevents an apparently GPU job from consuming CPU unnoticed.

Default compute choices are FP16 for CUDA and INT8 for CPU. Advanced users can request compatible
compute types in Settings; invalid device/compute combinations are rejected before processing.

## Recommendations

Recommendations are conservative heuristics, not capacity guarantees. Available VRAM guides the
CUDA model suggestion; system RAM guides the CPU suggestion. Media length and language do not change
model memory in a simple fixed way, and backend releases may change performance.

