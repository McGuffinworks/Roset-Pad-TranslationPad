"""Kokoro (English) in a child process, run with the openvino venv. Copied from tts/say.py lessons:
- CPU on E-cores, 2 threads, CPU_RUNTIME_CACHE_CAPACITY=1 (each new input length cached buffers; >3 GB on long chunks).
- Chunks <= 200 chars (peak memory scales with chunk length). Never the NPU (no LSTM kernel).
Protocol: one JSON per line on stdin {"text","voice","out"} -> {"ok":true} or {"error":...} on stdout.
"""
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "openvino-models/Kokoro-82M-int8-ov"


def embedding(pipe, voice):
    import openvino as ov
    data = np.fromfile(MODEL_DIR / "voices" / f"{voice}.bin", dtype=np.float32)
    shape = [int(d) for d in pipe.get_speaker_embedding_shape()]
    need = int(np.prod(shape))
    if data.size != need:
        arr = data.reshape((-1, *shape[1:]))
        data = arr[min(len(arr) - 1, 24)]
    return ov.Tensor(np.ascontiguousarray(np.asarray(data, np.float32).reshape(shape)))


def chunks(text, limit=200):
    out, cur = [], ""
    for s in re.findall(r"[^.!?]+[.!?]*\s*", text) or [text]:
        if cur and len(cur) + len(s) > limit:
            out.append(cur.strip()); cur = ""
        cur += s
    if cur.strip():
        out.append(cur.strip())
    return out


def main():
    import openvino_genai as og
    cache = MODEL_DIR / "cache" / "CPU"
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    pipe = og.Text2SpeechPipeline(str(MODEL_DIR), "CPU", CACHE_DIR=str(cache), INFERENCE_NUM_THREADS=threads,
                                  CPU_RUNTIME_CACHE_CAPACITY=1)   # cores come from taskset (the Speed setting)
    embs = {}
    for line in sys.stdin:
        try:
            job = json.loads(line)
            v = job["voice"]
            if v not in embs:
                embs[v] = embedding(pipe, v)
            # Voice id prefix is the Kokoro language: a/b English, e Spanish, f French, i Italian.
            lang = {"b": "en-gb", "e": "es", "f": "fr-fr", "i": "it", "p": "pt", "h": "hi", "j": "ja", "z": "zh"}.get(v[:1], "en-us")
            parts, rate = [], 24000
            for c in chunks(job["text"]):
                r = pipe.generate(c, embs[v], language=lang, speed=1.0)
                rate = int(r.output_sample_rate) or rate
                parts.append(np.nan_to_num(np.array(r.speeches[0].data, np.float32).reshape(-1)))
            audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
            with wave.open(job["out"], "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            print(json.dumps({"ok": True}), flush=True)
        except BrokenPipeError:
            return
        except Exception as e:
            print(json.dumps({"error": str(e)[:240]}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
