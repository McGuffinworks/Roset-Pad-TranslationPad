#!/usr/bin/env python3
"""Real check with the pad already running: say a sentence, hear it back, translate it, say the translation."""
import json, os, sys, urllib.request

URL = f"http://127.0.0.1:{os.environ.get('TPAD_PORT', '8102')}"


def call(path, data=None):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=data), timeout=600) as r:
        return r.read()


voices = json.loads(call("/api/voices"))
ok = True
for src, dst, text in (("en", "es", "Good evening, where is the hospital?"), ("es", "en", "¿Dónde está la estación de tren?"),
                       ("en", "ru", "I would like a glass of water.")):
    wav = call("/api/say", json.dumps({"text": text, "voice": voices[src][0]}).encode())
    heard = json.loads(call(f"/api/hear?lang={src}", wav))["text"]
    out = json.loads(call("/api/translate", json.dumps({"text": heard, "direction": f"{src}-{dst}", "quality": "smart", "live": True}).encode()))["text"]
    spoken = call("/api/say", json.dumps({"text": out, "voice": voices[dst][0]}).encode())
    print(f"{src}: heard '{heard}' -> {dst}: '{out}' ({len(spoken)} bytes of voice)")
    ok = ok and bool(heard) and bool(out) and len(spoken) > 5000
print("ROUND TRIP OK" if ok else "ROUND TRIP FAILED")
sys.exit(0 if ok else 1)
