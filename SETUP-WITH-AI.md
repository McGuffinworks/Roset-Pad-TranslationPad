# Set up the pad with your AI

**You:** open this folder in an AI coding agent that can run commands (Claude Code, Codex, Gemini CLI, Cursor…) and paste:

> Read SETUP-WITH-AI.md and fit this translation pad to my computer. Ask me before you download or install anything.

Everything below is for the agent.

---

The pad was built on one laptop: Linux, Intel Core Ultra with an NPU and Arc graphics, 30 GB RAM. Your job is to **port** it to this machine, then **tune** it. The page (`pad.html`) runs in any browser; the work is in the three engines behind it.

| Job | File | On the original laptop |
|---|---|---|
| Hear | `hear.py` | Whisper large-v3-turbo, OpenVINO, on the NPU |
| Translate | `translator.py` | Hy-MT3 1.8B (Q8 GGUF) in LM Studio on the GPU; NLLB 1.3B (CTranslate2) for Armenian |
| Speak | `voice.py` | Kokoro, Piper, Silero, XTTS, VieNeu, on the CPU |

## Quick start first

`python start.py` (or `start-windows.bat` / `start-mac.command`) installs `requirements.txt` into `.venv`, downloads
Whisper (OpenVINO), Kokoro and Piper voices and Hy-MT3 1.8B, starts `llama-server` and the pad. Try that and
`python ci/roundtrip.py` **before porting anything**. It has been run on Linux only. Left out of the quick start:
Armenian, XTTS, Silero, VieNeu, speaker labels, the small "fast" translation models.

## Steps

**1. Inventory.** Record OS, CPU cores, GPU and its memory, NPU, free RAM and free disk in `MACHINE.md`. Ask the user which languages they need.
*Done when* every one of those is written down, measured rather than assumed.

**2. Plan.** Pick one engine per job for the chosen languages. Show the user a table with download size, RAM and licence, and wait for a yes.
*Done when* the user has approved the table.

**3. Port.** Make one language pair work end to end before touching the rest. Replace an engine behind its existing seam and the page needs no change:
- Hear: `hear.py --worker` reads one JSON job per line and prints `{"ready"}`, then `{"partial"}` and `{"text","turns"}`. `armenian_worker.py` is the smallest complete example and runs on any CPU.
- Translate: any OpenAI-compatible server. Set `LMSTUDIO` and `SMART_MODEL`.
- Speak: `voice.speak(text, voice)` returns WAV bytes.

*Done when* the round trip below passes for that pair.

**4. Round trip, every chosen language.** With `python server.py` running:
```
curl -s -X POST -d '{"text":"Good evening, where is the hospital?","voice":"VOICE"}' http://127.0.0.1:8102/api/say -o t.wav
curl -s -X POST --data-binary @t.wav 'http://127.0.0.1:8102/api/hear?lang=en'
curl -s -X POST -d '{"text":"HEARD","direction":"en-es","quality":"smart","live":true}' http://127.0.0.1:8102/api/translate
```
Voice names come from `/api/voices`. Then have the user say one real sentence: synthetic speech is easier to hear than people.
*Done when* `MACHINE.md` lists each language with what was said, what was heard, the translation, and the seconds for each job.

**5. Tune.** Take the slowest job in that table, change one thing, measure again, keep it only if it won.
*Done when* a short sentence goes from speech to spoken translation in a time the user is happy with, or the remaining limit is named in `MACHINE.md`.

## What this machine will trip over

- **Paths.** `WHISPER`, `PHO`, `ARM`, `GIGA`, `CACHE` and `OV_PYTHON` in `hear.py`, `OV_PYTHON` in `voice.py` and `MODEL_DIR` in `kokoro_worker.py` point at the original laptop's layout.
- **Linux only.** `taskset`, `/proc/meminfo` and `/sys/class/thermal` need a substitute on Windows and macOS. `PERF` in `voice.py` names core numbers from one specific chip.
- **No Intel NPU.** Use faster-whisper or whisper.cpp: CUDA on NVIDIA, Metal on Apple, int8 on CPU.
- **Two Python environments.** XTTS needs `transformers<4.58`; the rest uses 5.x. `ffmpeg` must be on the path.
- **Model name.** The translation server must answer to exactly `SMART_MODEL`, and the model must be loaded before the first line.
- **Short prompts.** Hy-MT translates long instructions instead of the sentence. Keep `smart_brief` to one line.
- **NLLB** takes one sentence at a time, and its tokenizer is read from the local Hugging Face cache, so fetch it once first.
- **Whisper** wants pieces of 15–20 s with the language set, and invents words such as "thank you" from silence.
- **Piper** voices go in `models/piper/` and are named after the second part of the file name, so two files sharing that part collide.

## Model sources

Hugging Face: `tencent/Hy-MT3-1.8B-GGUF`, `openai/whisper-large-v3-turbo`, `rhasspy/piper-voices`, `hexgrad/Kokoro-82M`, `facebook/nllb-200-distilled-1.3B`, `hurricup/whisper-large-v3-turbo-armenian-ct2`, `vinai/PhoWhisper-small`. NLLB, XTTS and Silero are non-commercial.

## Guardrails

- Keep the server on `127.0.0.1`. It has no password.
- `takes/` and `events.log` hold people's voices and words. They stay on this machine.
- Keep `LICENSE` and the creator's credit in place, in the files and in the app.

## Give back

When a fix would help other machines, offer the user a pull request with that fix and the machine's row from `MACHINE.md`. Show them the exact diff first.
