# Sentinel audio assets

Place your chosen, licensed/recorded WAV assets here:

- `nilgai.wav`
- `wild_boar.wav`

The backend audio manager expects mono or stereo WAV files readable by ALSA
`aplay`. It uses the Jetson USB audio output `plughw:2,0`.

**Important:** `test_tone.wav` is only a speaker-check tone. It is not an
animal deterrent recording. Do not label arbitrary sounds as proven deterrents.
Playback is disabled by default and is capped at 15 seconds per manual trigger
(default configurable maximum 30 seconds). Validate playback volume safely.
