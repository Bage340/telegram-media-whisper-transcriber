# Privacy and local processing

Telegram Media Whisper Transcriber has no telemetry, analytics, account system, crash uploader, or
automatic diagnostic submission. Export parsing, media decoding, speech recognition, checkpointing,
and output generation run on the local machine.

Network access can occur when `pip` installs dependencies or the application downloads a selected
faster-whisper model snapshot from Hugging Face over HTTPS for the first time. The application does
not upload the selected export or transcription to a model provider.

Local logs can include absolute paths, Telegram media filenames, message IDs, and exception text.
They are stored in the per-user platform log directory, not the repository. Treat raw logs as
private. **Copy diagnostics** creates a separate allowlisted report containing only application and
dependency versions, general hardware/OS fields, selected model/device/language/compute values, and
the last application status.

Result folders and checkpoints may contain personal content. Keep them out of public repositories
and review them before sharing. Users are responsible for consent and applicable law when processing
communications involving other people.
