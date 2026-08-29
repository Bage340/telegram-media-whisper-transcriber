# Troubleshooting

## Input validation

Telegram Desktop must export machine-readable JSON and include media files. One selected input must
contain exactly one `result.json`. ZIP safety errors are deliberate: rebuild the export rather than
manually bypassing path, encryption, collision, corruption, or size checks.

## Recognition

The first use of each model requires a network download and enough cache space. The application
checks the local cache first, obtains the exact missing size, checks free space, downloads over
regular HTTPS, and verifies the required model files before CTranslate2 starts. A failed individual
media file is written to `errors.json` with its relative path and exception category while the job
continues. Decoder, model-download, and model-load traces are in the local rotating log.

## Model download does not start or stops

The progress panel shows the current stage, bytes, percentage, transfer speed, and ETA. If it fails,
the dialog identifies the useful category: network, Windows proxy/VPN, timeout, Hugging Face access
or rate limit, cache permissions, disk space, or an incomplete download.

The app deliberately disables the native Hugging Face Xet/CAS transfer path and uses regular HTTPS.
This is more reliable when Windows is configured with a local proxy that is visible to Python but
not to the native Xet downloader. Press **Stop** to cancel an active download safely. To retry, fix
the reported cause and press **Start transcription** again; valid cached files are reused.

Pause and stop cannot preempt native inference safely. They take effect after the current file. A
successful transcript is written atomically before its checkpoint key, so a crash cannot mark an
unwritten item complete.

## Resume

Resume requires the same source fingerprint and recognition parameters. A moved but otherwise
unchanged ZIP retains its fingerprint; a folder fingerprint also observes file size and modification
metadata. Choose **Start over** when source contents, context settings, model, language, device, or
compute type changed.

## Diagnostics

Use **Open log** for local investigation and **Copy diagnostics** for a safe first issue report. Read
raw logs before sharing them because they can contain private absolute paths and filenames.
