# Telegram Media Whisper Transcriber

A local-first Windows desktop application that finds speech media in Telegram Desktop JSON exports
and transcribes it with `faster-whisper` on NVIDIA CUDA or CPU.

## Highlights

- ZIP drag-and-drop and extracted-folder input; ZIP media is streamed one file at a time.
- Telegram-aware filtering for voice messages, video messages, and ordinary video.
- Small, Medium, and Large-v3 with Auto, Russian, and English language modes.
- Explicit Automatic / GPU (CUDA) / CPU selection. Manual GPU never silently falls back to CPU.
- Responsive PySide6 interface with real model-download progress, current-message context, pause,
  stop, logs, and themes.
- English and Russian interface with **System**, **Русский**, and **English** selection. System mode
  follows the primary Windows UI language (Russian for `ru`; English for every other language).
- Atomic checkpoint/resume after every successful file; failed files remain retryable.
- Structured JSON, derived Markdown, errors, and session metadata.
- No telemetry, analytics, crash upload, transcript upload, or model files in the repository.

![Telegram Media Whisper Transcriber interface](docs/images/gui-screenshot.png)

## Privacy

**This application processes Telegram exports locally. Your messages, media and transcripts are not
uploaded anywhere by the application. Internet access may be required to download transcription
models and dependencies.**

Raw application logs can contain local paths and media filenames. They stay on the computer and are
never sent automatically. The **Copy diagnostics** action uses a strict allowlist and excludes paths,
messages, contact names, transcripts, archives, and the Windows username. You are responsible for
having the legal right to process the selected messages. See [Privacy](docs/PRIVACY.md).

## Requirements

- Windows 10 or Windows 11, 64-bit.
- Python 3.11–3.13 (Python 3.13 is used in CI and was tested locally).
- Enough free disk space for Python packages, the selected model, and results.
- Optional NVIDIA GPU with a current driver. The app also works on CPU.
- FFmpeg CLI is optional: `faster-whisper` normally uses its bundled PyAV decoder.

## Model choices

| Model | Practical role | Relative speed | Relative memory | Suggested use |
|---|---|---:|---:|---|
| Small | Faster, lower accuracy | Fastest | Lowest | Weaker computers and large clear batches |
| Medium | Best general compromise | Balanced | Moderate | Recommended for most users |
| Large-v3 | Highest included quality | Slowest | Highest | Powerful NVIDIA GPUs and quality-first work |

These are relative guidelines, not guarantees. Real memory use, speed, and accuracy depend on the
backend version, compute type, language, recording quality, duration, and hardware.

## CPU vs GPU

- **Automatic** chooses CUDA only after the startup preflight confirms that CTranslate2 can see a GPU
  and the required CUDA 12 libraries can load. Otherwise it selects CPU before the job starts.
- **GPU (CUDA)** is strict. If preflight or model loading fails, the job stops with an error; it is
  never retried on CPU.
- **CPU** defaults to INT8 and works without CUDA. Large-v3 may be impractically slow on many CPUs.

The app recommends Large-v3 on CUDA systems with generous VRAM, Medium on more moderate hardware,
and Small or Medium on CPU. The recommendation never blocks a manual choice. More detail is in
[CPU and GPU](docs/CPU_GPU.md) and [CUDA setup](docs/CUDA.md).

## Windows installation

1. Install 64-bit Python from python.org and enable the Python launcher.
2. Download or clone this repository.
3. Double-click `scripts\setup_and_run.bat`. It creates `.venv`, installs the application once, and
   starts the window without a persistent console.
4. NVIDIA users should close the app, run `scripts\setup_gpu.bat`, and restart it. This installs the
   pinned CUDA runtime DLL packages into the virtual environment; it does not install a GPU driver.

Later launches can use `scripts\run.bat`; dependencies are not reinstalled on every start.

## Quick start and drag-and-drop

1. Drop one Telegram Desktop ZIP export onto the large input area, or use **Choose archive**.
   Extracted exports can be selected with **Choose folder**, which is also the keyboard alternative
   to drag-and-drop.
2. Review the validation summary. Exactly one `result.json` must be present.
3. Choose device, model, and language. Review the hardware recommendation and any warning.
4. Select interface language, output, cache, context, compute, thread, and theme options in
   **Settings**.
5. Select **Start transcription**. On a model's first run, the app shows the exact download size,
   transferred bytes, percentage, speed, remaining time, verification, and local loading stages.
6. Pause safely between media files. Stop cancels an active download or waits for the current native
   inference call, then writes a resumable checkpoint.

## What is transcribed

The parser supports both single-chat `messages` exports and multi-chat `chats.list` JSON exports.
It includes Telegram `voice_message`, `video_message`, and `video_file`/video entries with
supported file extensions. It deliberately excludes stickers, animations/GIFs, photos, and normal
`audio_file` music. A media reference must resolve exactly relative to either the export root or the
single `result.json` directory; ambiguous basename searches are never used.

ZIP validation rejects absolute, drive-qualified, UNC, parent-traversal, duplicate normalized,
encrypted, oversized, and suspiciously compressed entries. CRC/decode corruption in an individual
media file is reported for that file while the remaining queue continues. The archive is not
unpacked as a whole. Temporary media gets a random name outside the repository and is removed after
each file.

## Output

Unless changed in Settings, results are created beside the input:

```text
ExportName_MEDIA_TRANSCRIPTS/
├── transcripts.json   # source of truth for downstream tools and LLM analysis
├── transcripts.md     # human-readable rendering derived from JSON
├── errors.json        # per-file failures; empty when none
├── session.json       # device/model/status and counts
└── checkpoint.json    # successful file keys and parameter fingerprint
```

Each transcript carries the Telegram message ID, date, sender fields, media type and relative path,
duration, recognized text, timestamped segments, available Whisper quality metrics, detected-language
confidence, and optional surrounding text context. Temporary audio/video is never placed in the
result folder.

## Logs and diagnostics

Logs use the platform's per-user application log directory, rotate locally, and include software
versions, hardware, selected runtime, stage timings, file processing, and exception traces. Use
**Open log** or **Open logs folder**. Logs may contain private paths and must be reviewed before any
manual sharing. Model caches use the platform's per-user cache directory, outside the repository;
the exact location is shown in Settings.

## Troubleshooting

- **No result.json / several result.json files:** select one Telegram JSON export at a time.
- **No supported media:** ensure the Telegram export included files, not only messages.
- **Model download fails:** the app reports whether the cause is network, proxy, timeout, access,
  rate limiting, cache permissions, disk space, or an incomplete file. Follow the shown recovery
  step and retry; completed cache files are reused.
- **One corrupt file:** it is recorded in `errors.json`; remaining media continues.
- **Resume rejected:** source contents or recognition parameters changed. Start over into a clean
  result set or restore the original configuration.
- **GPU unavailable:** run `scripts\setup_gpu.bat`, update the NVIDIA driver, restart, and read the
  precise CUDA reason shown by the app.

See [Troubleshooting](docs/TROUBLESHOOTING.md) and [CUDA](docs/CUDA.md).

## FAQ

**Does the app send Telegram data to a server?** No. Model download is the only normal network use.

**How does model download work?** The application explicitly downloads the selected faster-whisper
snapshot over regular HTTPS, displays real byte progress, verifies required files, and then loads
Whisper only from the local snapshot. Xet/CAS transfer is disabled for compatibility with Windows
proxy and VPN configurations. The model remains in the cache for later runs.

**Can pause interrupt the middle of a file?** No. Pause becomes effective after the current backend
call. Stop can cancel an HTTPS model download, but native inference must return before the job can
close safely. Output and checkpoint integrity are preserved.

**Can failed files be considered complete on resume?** No. Only successfully persisted transcripts
enter the checkpoint; failed media remains eligible for a later retry.

## Development

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m pytest
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python -m telegram_media_transcriber
```

The core parser, safety rules, recommendation logic, checkpoint, output, diagnostics, and pipeline
do not import Qt or `faster-whisper`, so unit tests do not download a model. See
[Contributing](CONTRIBUTING.md).

## Build

Run `scripts\build.bat` after setup. PyInstaller produces a windowed, one-directory build under
`dist\TelegramMediaTranscriber`. Models and user data are never bundled. See [Build](docs/BUILD.md).

## License

MIT. See [LICENSE](LICENSE). Third-party packages and downloaded models retain their own licenses;
see [Third-party notices](THIRD_PARTY_NOTICES.md).
