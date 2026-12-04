"""XTTS v2 in a child process (run with .venv-xtts; transformers pinned <4.58, newer breaks XTTS).
Protocol: prints {"ready":true} once loaded; then one JSON per line {"text","speaker","lang","out"} -> {"ok":true}|{"error"}.
Licence: Coqui Public Model Licence (non-commercial)."""
import json
import os
import sys

os.environ.setdefault("COQUI_TOS_AGREED", "1")


HOT_C = 95.0


def package_c():
    from pathlib import Path
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() == "x86_pkg_temp":
                return int((z / "temp").read_text()) / 1000
        except OSError:
            pass
    return None


def cool_down():
    """Wait (max 60 s) while the chip is over HOT_C, so a line never pushes it to the 100 C limit."""
    import time
    for _ in range(120):
        t = package_c()
        if t is None or t < HOT_C:
            return
        time.sleep(0.5)


def pieces(text, limit):
    """Sentences packed up to limit chars; a sentence longer than limit is cut at commas, then spaces."""
    import re
    out, cur = [], ""
    for sent in re.findall(r"[^.!?…]+[.!?…]*\s*", text) or [text]:
        while len(sent) > limit:
            cut = max(sent.rfind(", ", 0, limit), sent.rfind(" ", 0, limit))
            cut = cut if cut > limit // 3 else limit
            if cur:
                out.append(cur.strip()); cur = ""
            out.append(sent[:cut + 1].strip()); sent = sent[cut + 1:]
        if cur and len(cur) + len(sent) > limit:
            out.append(cur.strip()); cur = ""
        cur += sent
    if cur.strip():
        out.append(cur.strip())
    return [p for p in out if p]


def main():
    import torch
    torch.set_num_threads(4)   # 6 threads on all cores hit 100 C in one line (2026-11-28 18:49)
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            torch.set_num_threads(int(job.get("threads", 4)))   # the Speed setting
            cool_down()
            # XTTS cuts audio after ~182 chars (ru) / 250 (en): speak sentence pieces and join them
            import numpy as np
            import wave
            parts = []
            for piece in pieces(job["text"], 170 if job["lang"] == "ru" else 230):
                parts.append(np.asarray(tts.tts(text=piece, speaker=job["speaker"], language=job["lang"]), np.float32))
                parts.append(np.zeros(int(24000 * 0.12), np.float32))
            audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
            with wave.open(job["out"], "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            print(json.dumps({"ok": True}), flush=True)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"[:240]}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
