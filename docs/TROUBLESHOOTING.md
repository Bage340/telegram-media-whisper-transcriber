# Troubleshooting

## Input validation

Telegram Desktop must export machine-readable JSON and include media files. One selected input must
contain exactly one `result.json`. ZIP safety errors are deliberate: rebuild the export rather than
manually bypassing path, encryption, collision, corruption, or size checks.

## Recognition

The first use of each model requires a network download and enough cache space. A failed individual
media file is written to `errors.json` with its relative path and exception category while the job
continues. Decoder and model traces are in the local rotating log.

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

