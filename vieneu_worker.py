"""VieNeu v3 Turbo, loaded once. One JSON line in, one JSON line out.

The first line is {"ready": true, "voices": [[label, id], ...]}.
Later lines are {"text", "voice", "out"} and the reply is {"ok": true} or {"error": "..."}.
"""
import json
import sys

from vieneu import Vieneu

tts = Vieneu(backend="onnx")
voices = tts.list_preset_voices()
print(json.dumps({"ready": True, "voices": voices}, ensure_ascii=False), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        audio = tts.infer(req["text"], voice=req["voice"])
        tts.save(audio, req["out"])
        print(json.dumps({"ok": True}), flush=True)
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)
