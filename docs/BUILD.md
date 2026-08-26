# Standalone build

After `scripts\setup_and_run.bat`, run `scripts\build.bat`. It installs the optional build dependency
and invokes PyInstaller in `--onedir --windowed` mode. The output is
`dist\TelegramMediaTranscriber\TelegramMediaTranscriber.exe` plus its dependency directory.

Use onedir rather than onefile so large native Qt/CTranslate2 dependencies are not unpacked on every
launch and DLL diagnostics remain understandable. The build intentionally excludes models, caches,
logs, settings, exports, results, and checkpoints. GPU users still need a compatible NVIDIA driver
and CUDA runtime DLLs; package/distribute those only after reviewing their licenses and testing on a
clean Windows machine.

Before distributing a build, run lint, unit tests, an offscreen Qt smoke test, CPU inference, and GPU
inference on the intended hardware. This repository does not create a release automatically.

