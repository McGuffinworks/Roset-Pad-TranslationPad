"""Translation pad server: http://127.0.0.1:8102/ (the speech pad keeps 8101)."""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if os.name == "nt" and not sys.flags.utf8_mode:      # Windows: files and pipes must be UTF-8
    os.environ["PYTHONUTF8"] = "1"
    if __name__ == "__main__":
        raise SystemExit(subprocess.call([sys.executable, *sys.argv]))

import hear
import translator
import voice

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("TPAD_PORT", "8102"))
MAX_BYTES = 40_000_000
LOG = HERE / "events.log"
_cpu_prev = None
_gemma_busy = 0        # translations in flight right now (the GPU's work)
_voices_busy = 0       # voices being made right now (the CPU's work)
_count_lock = threading.Lock()
_unload_timer = None
_unload_lock = threading.Lock()
_httpd = None


def _unload_all():
    hear.unload()
    voice.unload()
    translator.unload()
    log("unloaded")


def _close_pad():
    _unload_all()
    if _httpd is not None:
        threading.Thread(target=_httpd.shutdown, daemon=True).start()


def _cancel_pending_unload():
    global _unload_timer
    with _unload_lock:
        if _unload_timer is not None:
            _unload_timer.cancel()
            _unload_timer = None


def _schedule_unload(delay_s=5.0):
    global _unload_timer
    with _unload_lock:
        if _unload_timer is not None:
            _unload_timer.cancel()
        _unload_timer = threading.Timer(delay_s, _close_pad)
        _unload_timer.daemon = True
        _unload_timer.start()


def _cpu_percent():
    """Whole-CPU busy % since the last call (from /proc/stat)."""
    global _cpu_prev
    if not os.path.exists("/proc/stat"):             # Windows and Mac: not shown
        return 0.0
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle, total = v[3] + v[4], sum(v)
    prev, _cpu_prev = _cpu_prev, (idle, total)
    if not prev or total == prev[1]:
        return 0.0
    return round(100 * (1 - (idle - prev[0]) / (total - prev[1])), 1)


def _busy(name, d):
    global _gemma_busy, _voices_busy
    with _count_lock:
        if name == "gemma":
            _gemma_busy += d
        else:
            _voices_busy += d


def log(kind, **kw):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), "kind": kind, **kw}, ensure_ascii=False)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            _cancel_pending_unload()
            # read on every request: page edits show on reload, no restart (speech pad lesson)
            return self._send(200, (HERE / "pad.html").read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/pics/"):
            f = HERE / "pics" / Path(path).name            # only a bare file name inside pics/
            if f.suffix == ".jpg" and f.is_file() and f.resolve().parent == (HERE / "pics").resolve():
                return self._send(200, f.read_bytes(), "image/jpeg")
            return self._send(404, {"error": "not found"})
        if path.startswith("/flags/"):
            f = HERE / "flags" / Path(path).name           # only a bare file name inside flags/
            if f.suffix == ".svg" and f.is_file() and f.resolve().parent == (HERE / "flags").resolve():
                return self._send(200, f.read_bytes(), "image/svg+xml")
            return self._send(404, {"error": "not found"})
        if path.startswith("/fonts/"):
            name = Path(path).name                         # only a bare file name inside fonts/
            f = HERE / "fonts" / name
            if name.endswith(".woff2") and f.is_file() and f.resolve().parent == (HERE / "fonts").resolve():
                return self._send(200, f.read_bytes(), "font/woff2")
            return self._send(404, {"error": "not found"})
        if path == "/api/load":
            # who is working right now: the page shows it so idle engines are visible (design rule: no idle
            # processor while work waits)
            return self._send(200, {"cpu": _cpu_percent(), "temp_c": hear._package_c() or 0,
                                    "busy": {"whisper": hear.status() == "busy", "gemma": _gemma_busy,
                                             "voices": _voices_busy}})
        if path == "/api/status":
            _cancel_pending_unload()
            return self._send(200, {"whisper": hear.status(), "xtts": voice.xtts_status(), "perf": voice.perf()})
        if path == "/api/voices":
            return self._send(200, {l: voice.voices_for(l) for l in translator.LANG})
        if path == "/api/vieneu/load":
            names = voice.load_vieneu()
            log("vieneu", voices=len(names))
            return self._send(200, {"voices": names})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BYTES:
            return self._send(413, {"error": "Recording too large."})
        raw = self.rfile.read(n)
        try:
            if u.path == "/api/unload":
                if parse_qs(u.query).get("beacon", ["0"])[0] == "1":
                    _schedule_unload()
                    return self._send(200, {"scheduled": True})
                _cancel_pending_unload()
                _unload_all()
                return self._send(200, {"whisper": hear.status(), "xtts": voice.xtts_status(), "unloaded": True})
            _cancel_pending_unload()
            if u.path == "/api/perf":
                voice.set_perf(json.loads(raw or b"{}").get("level", "efficient"))   # before the shared body parse
                log("perf", level=voice.perf())
                return self._send(200, {"perf": voice.perf()})
            if u.path == "/api/preload/xtts":
                t = time.time()
                voice.preload_xtts()
                log("preloaded_xtts", took_s=round(time.time() - t, 1))
                return self._send(200, {"xtts": voice.xtts_status(), "took_s": round(time.time() - t, 1)})
            if u.path == "/api/preload":
                t = time.time()
                body = json.loads(raw or b"{}")
                langs = body.get("langs") or ["en", "ru"]
                hear.preload(langs, body.get("hear") == "giga", body.get("euro") == "parakeet")
                voice.keep_for(langs)
                log("preloaded", took_s=round(time.time() - t, 1), langs=langs)
                return self._send(200, {"whisper": hear.status(), "took_s": round(time.time() - t, 1), "langs": langs})
            if u.path == "/api/hear":
                lang = parse_qs(u.query).get("lang", ["en"])[0]
                engine = parse_qs(u.query).get("engine", [""])[0]
                live = parse_qs(u.query).get("live", ["0"])[0] == "1"
                t = time.time()
                call = parse_qs(u.query).get("call", [""])[0][:64]
                if parse_qs(u.query).get("stream", ["0"])[0] == "1" and call and not live:
                    # one JSON line per 15 s piece, so the page translates while Whisper hears on.
                    # from/to (seconds): work-ahead slices of a take still being recorded.
                    q = parse_qs(u.query)
                    start_s = float(q.get("from", ["0"])[0] or 0)
                    end_s = float(q["to"][0]) if q.get("to", [""])[0] else None
                    if end_s is None and q.get("nosave", ["0"])[0] != "1":   # keep whole takes (not in Listen mode)
                        keep = HERE / "takes"
                        keep.mkdir(exist_ok=True)
                        (keep / f"take-{time.strftime('%H%M%S')}-{lang}.webm").write_bytes(raw)
                        for old in sorted(keep.glob("take-*.webm"))[:-5]:
                            old.unlink()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    n, gone = 0, False
                    try:
                        for piece in hear.hear_turns_stream(raw, lang, call, start_s, end_s, engine):
                            n += len(piece)
                            if gone:
                                continue      # page left (reload): keep reading Whisper's answer, or it would
                                              # land in the next take's reply
                            try:
                                self.wfile.write((json.dumps({"turns": piece}, ensure_ascii=False) + "\n").encode())
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                gone = True
                        if not gone:
                            self.wfile.write(b'{"done": true}\n')
                    except hear.HearError as e:
                        if not gone:
                            self.wfile.write((json.dumps({"error": str(e)}) + "\n").encode())
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    log("heard", lang=lang, bytes=len(raw), took_s=round(time.time() - t, 1), turns=n, streamed=True,
                        **({"from": start_s, "to": end_s} if start_s or end_s else {}))
                    return
                try:
                    total_s = 0
                    if live:
                        q = parse_qs(u.query)
                        start_s = float(q.get("from", ["0"])[0] or 0)
                        # Parakeet live matches the speech pad: hear the unsettled tail, then the
                        # full hear on stop replaces it. Whisper live stays the last 8 seconds.
                        if hear.parakeet_hears(lang, engine):
                            out = hear._hear(raw, lang, None, False, "", engine, start_s)
                        else:
                            out = {"text": hear.hear(raw, lang, tail_s=8, wait=False, engine=engine), "total_s": 0}
                        text, turns, total_s = out.get("text") or "", None, out.get("total_s") or 0
                    else:
                        keep = HERE / "takes"
                        keep.mkdir(exist_ok=True)
                        (keep / f"take-{time.strftime('%H%M%S')}-{lang}.webm").write_bytes(raw)
                        for old in sorted(keep.glob("take-*.webm"))[:-5]:   # only the last 5 (for fixing speaker labels)
                            old.unlink()
                        # "Who's talking" off: no speaker detection at all (saves CPU and time)
                        turns = hear.hear_turns(raw, lang, call, engine) if call else [{"speaker": 0, "text": hear.hear(raw, lang, engine=engine)}]
                        turns = [t for t in turns if t["text"]]
                        text = " ".join(t["text"] for t in turns)
                except hear.Busy:
                    return self._send(200, {"busy": True, "text": ""})
                took = round(time.time() - t, 1)
                if not live:
                    log("heard", lang=lang, bytes=len(raw), took_s=took, speakers=len({t["speaker"] for t in turns}),
                        turns=len(turns), text=text)
                return self._send(200, {"text": text, "turns": turns, "took_s": took, "total_s": total_s})
            body = json.loads(raw or b"{}")
            if u.path == "/api/translate":
                t = time.time()
                _busy("gemma", 1)
                try:
                    out = translator.translate(body["text"], body.get("direction", "en-ru"),
                                               body.get("quality", "fast"), body.get("tone", "neutral"),
                                               body.get("previous") or "", body.get("speaker") or "")
                finally:
                    _busy("gemma", -1)
                took = round(time.time() - t, 2)
                if not body.get("live"):
                    log("translated", dir=body.get("direction"), q=body.get("quality"), tone=body.get("tone"),
                        took_s=took, src=body["text"], out=out.text, gloss_words=len(out.gloss))
                return self._send(200, {"text": out.text, "gloss": out.gloss, "took_s": took})
            if u.path == "/api/gloss":
                t = time.time()
                rows = translator.gloss(body["text"], body.get("lang", "ru"), body.get("quality", "fast"),
                                        body.get("reader") or "en")
                log("glossed", lang=body.get("lang"), q=body.get("quality", "fast"), words=len(rows), took_s=round(time.time() - t, 1))
                return self._send(200, {"gloss": rows, "took_s": round(time.time() - t, 1)})
            if u.path == "/api/say_take":
                # One audio file for a whole take: every turn in its own voice, 0.35 s apart, at 24 kHz.
                # X-Offsets: start second of each part (the page moves its highlight with them).
                import subprocess
                import numpy as np
                pcm, offsets, gap = [], [], np.zeros(int(24000 * 0.35), np.int16)
                for i, part in enumerate(body["parts"]):
                    wav = voice.speak(part["text"], part.get("voice", "irina"))
                    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
                                          "-ar", "24000", "-f", "s16le", "pipe:1"], input=wav, capture_output=True).stdout
                    offsets.append(round(sum(len(x) for x in pcm) / 24000, 3))
                    pcm.append(np.frombuffer(raw, np.int16))
                    pcm.append(gap)
                import io, wave as wv
                buf = io.BytesIO()
                with wv.open(buf, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
                    w.writeframes(np.concatenate(pcm).tobytes() if pcm else b"")
                data, ctype = buf.getvalue(), "audio/wav"
                if parse_qs(u.query).get("fmt", ["wav"])[0] == "mp3":
                    data = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-b:a", "96k",
                                           "-f", "mp3", "pipe:1"], input=data, capture_output=True).stdout
                    ctype = "audio/mpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Offsets", json.dumps(offsets))
                self.send_header("Access-Control-Expose-Headers", "X-Offsets")
                self.end_headers()
                self.wfile.write(data)
                return
            if u.path == "/api/say":
                _busy("voices", 1)
                try:
                    wav = voice.speak(body["text"], body.get("voice", "irina"))
                finally:
                    _busy("voices", -1)
                if parse_qs(u.query).get("fmt", ["wav"])[0] == "mp3":
                    import subprocess
                    mp3 = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                                          "-b:a", "96k", "-f", "mp3", "pipe:1"], input=wav, capture_output=True).stdout
                    return self._send(200, mp3, "audio/mpeg")
                return self._send(200, wav, "audio/wav")
            self._send(404, {"error": "not found"})
        except Exception as e:
            log("error", path=u.path, error=f"{type(e).__name__}: {e}"[:300])
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})


def make(port=PORT):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def _reaper():
    while True:
        time.sleep(30)
        hear.reap_idle()
        voice.reap_idle()


def _warm_vieneu():
    try:
        voice.load_vieneu()
        log("vieneu", voices=len(voice.VIENEU))
    except Exception as e:
        log("error", path="/api/vieneu/load", error=f"{type(e).__name__}: {e}"[:300])


if __name__ == "__main__":
    threading.Thread(target=_reaper, daemon=True).start()
    threading.Thread(target=_warm_vieneu, daemon=True).start()
    print(f"Translation pad on http://127.0.0.1:{PORT}/", file=sys.stderr, flush=True)
    _httpd = make()
    _httpd.serve_forever()
    _httpd.server_close()
