# TTSMaker Audio Prompt Pack

This directory holds pre-generated Chinese navigation prompts for the board demo.

Workflow:

1. Open https://ttsmaker.com/ .
2. For each row in `manifest.json`, paste the `text` field into TTSMaker.
3. Export as WAV.
4. Rename the downloaded file to the row's `file` value.
5. Place the WAV under `assets/audio_prompts/wav/`.

Runtime behavior:

- The app first tries to match the exact spoken text to a WAV in this pack.
- If the WAV is missing, the app falls back to `espeak`.
- Dynamic text, such as appended destination distance, uses `espeak` unless an exact WAV exists.

Suggested TTSMaker settings:

- Voice: Mandarin Chinese, clear female or neutral voice.
- Speed: normal or slightly slow.
- Output: WAV.
- Volume: keep the downloaded WAV near normal level; board-side volume is controlled by `AUDIO_VOLUME` and `AUDIO_WAV_GAIN`.

