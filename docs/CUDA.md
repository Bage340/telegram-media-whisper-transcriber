# NVIDIA CUDA setup on Windows

1. Install a current NVIDIA driver and reboot if the installer requests it.
2. Run `scripts\setup_and_run.bat` once to create the virtual environment.
3. Close the app and run `scripts\setup_gpu.bat`.
4. Restart the app and read the CUDA line in **System and recommendation**.

The GPU extra pins Windows wheels for CUDA 12 cuBLAS and cuDNN runtime libraries. They are installed
inside `.venv`; no global CUDA Toolkit is required for this packaged path. The application prepends
their `nvidia\cublas\bin` and `nvidia\cudnn\bin` directories to the current process's DLL search
path before importing CTranslate2.

If CUDA remains unavailable:

- Confirm `nvidia-smi` runs and lists the expected GPU and driver.
- Re-run `scripts\setup_gpu.bat` and inspect installation errors.
- Confirm 64-bit Python is in use.
- Do not copy DLLs into the project or Windows system directories.
- Try CPU mode to distinguish media/model problems from CUDA runtime problems.

Manual GPU never falls back to CPU. Attach only **Copy diagnostics** output to public issues; raw logs
and exports can contain private data.

