# Third-party notices

This repository's own code is licensed under MIT. Runtime dependencies and downloaded models keep
their own licenses and are not relicensed by this project.

Key runtime components include:

- PySide6 / Qt for Python — LGPLv3/GPLv3 or a commercial Qt license.
- faster-whisper — MIT.
- CTranslate2 — MIT.
- PyAV — BSD-3-Clause.
- psutil — BSD-3-Clause.
- platformdirs — MIT.
- NVIDIA cuBLAS and cuDNN Python packages — NVIDIA proprietary software licenses.
- Whisper model weights — the license published with the selected model repository.

The project does not commit or redistribute model weights, Telegram data, NVIDIA runtime wheels,
or a system FFmpeg executable. Review the installed package metadata and upstream license texts
before redistributing a binary build.

