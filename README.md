# Roset Pad

Two people, two languages, one laptop. Each person holds a key, talks, and the other one reads and hears it in their own language. It runs on your own computer: speech, translation and voices, with nothing sent to the internet.

**Early test version.** It works on the laptop it was built on and has not been tried on many others. That is where you come in.

- 14 languages: English, Spanish, French, Italian, Catalan, German, Dutch, Swedish, Norwegian, Danish, Russian, Ukrainian, Armenian, Vietnamese
- Word-by-word help that shows how to say the translation yourself
- Split view for two people facing each other

## Set it up

Windows (64-bit) or a Mac with an Apple chip: install Python, `ffmpeg` and `llama.cpp`
(Windows: `winget install ffmpeg llama.cpp`; Mac: `brew install ffmpeg llama.cpp`), then double-click
`start-windows.bat` or `start-mac.command`. Linux: `python3 start.py`. It asks before downloading about 3.5 GB.
This start has 13 languages (not Armenian) and no speaker labels. **Not yet tried on a real Windows computer or Mac.**

For more voices, Armenian, or tuning to your computer, open this folder in an AI coding agent that can run commands (Claude Code, Codex, Gemini CLI, Cursor…) and paste:

> Read SETUP-WITH-AI.md and fit this translation pad to my computer. Ask me before you download or install anything.

Expect about 5 GB of models and 16 GB of memory. You need Python 3 and ffmpeg.

## Help improve it

Tell us what broke in **Issues**, and send fixes as pull requests. Reports from computers unlike the original (Windows, Mac, NVIDIA, no graphics card) are the most useful.

Translations can be wrong. For medical, legal or other serious matters, ask a human interpreter.

## Credit and licence

Created and designed by **McGuffin**, built with AI assistance. `FINGERPRINT.txt` lets the creator prove it.

Copyright © 2026 McGuffin. Licensed under the [GNU AGPL v3](LICENSE) or later. Additional term under section 7(b): copies and modified versions must keep the notice "Created by McGuffin" visible in the app.

Other people's work included here: country flags from [flag-icons](https://github.com/lipis/flag-icons) (MIT, see `flags/LICENSE`), photos from Wikimedia Commons (authors and licences in `pics/credits.json`), Nunito Sans (SIL Open Font License). Models are downloaded separately and have their own licences; NLLB, XTTS and Silero are for non-commercial use.
