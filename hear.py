"""Hearing seam: hear(audio_bytes, lang) -> text.

Lessons copied from the speech pad (LESSONS.md):
- Whisper runs in a child process; killing the child is what gives the NPU RAM back.
- The child exits after HEAR_IDLE_S unused; reload measured 2-6 s.
- Check heat and free RAM before loading; Whisper hears ~30 s at a time, so clips are cut.
- Silent pieces are skipped (Whisper hallucinates on silence).
"""
import json
import queue
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# YouTube end cards and Whisper's copies of them. "Gatine" is a mishearing of one real bumper.
_BUMPER = re.compile(
    r"hãy\s+subscribe(?:\s+cho\s+kênh(?:\s+ghiền\s+mì\s+gõ)?)?"
    r"|subscribe\s+cho\s+kênh(?:\s+\S+){0,4}"
    r"|ghiền\s+mì\s+gõ"
    r"|để không bỏ lỡ những video hấp dẫn"
    r"|cảm ơn các bạn đã theo dõi(?:\s+và\s+hẹn gặp lại)?"
    r"|hẹn gặp lại"
    r"|thanks for watching|like and subscribe"
    r"|đăng\s*ký\s+(?:kênh|ngay)"
    r"|đừng quên.{0,40}(?:like|subscribe)",
    re.I)


def without_bumper(text):
    """The line with a channel sting removed. Empty when nothing else was said."""
    t = re.sub(r"\s+", " ", text or "").strip()
    prev = None
    while t and t != prev:
        prev = t
        t = _BUMPER.sub(" ", t)
        t = re.sub(r"\s+", " ", t).strip(" .,")
    return t


def is_channel_bumper(text):
    """True when a line is a channel sting, or a sting plus a short misheard name."""
    raw = re.sub(r"\s+", " ", text or "").strip()
    if not raw or not _BUMPER.search(raw):
        return False
    return len(without_bumper(raw).split()) <= 3


HERE = Path(__file__).resolve().parent
OV_PYTHON = Path(os.environ.get("TPAD_OV_PYTHON") or sys.executable)
WHISPER = HERE / "openvino-models/whisper-large-v3-turbo-int8-ov"
# Turbo is strong in English and weak in Vietnamese. PhoWhisper was trained on Vietnamese.
PHO = HERE / "models/PhoWhisper-small"
# Plain Whisper garbles Armenian. This is the same model trained on Armenian.
ARM = HERE / "models/whisper-turbo-armenian-ct2"
# Turbo's Russian error rate is about twice a model trained on Russian. GigaAM-v4 is that model.
GIGA = HERE / "models/GigaAM-v4"
CACHE = str(HERE / "openvino-models/.npucache-words")  # same blob as the pad: no 2 min compile
DEVICE = os.environ.get("TPAD_STT_DEVICE", "NPU" if os.path.exists("/dev/accel/accel0") else "CPU").upper()
HEAR_IDLE_S = 300
MIN_FREE_MB = 3072
HOT_C = 100.0
LANGS = {"en", "ru", "vi", "it", "fr", "es", "ca", "de", "nl", "sv", "no", "da", "hy", "uk"}
# Parakeet TDT 0.6B v3 hears these. Not Catalan, not Vietnamese, not Russian.
PARAKEET_LANGS = {"en", "fr", "es", "it"}
PARAKEET = Path("models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")


def parakeet_hears(lang, engine):
    """Parakeet is off the pad. A request for it hears with Whisper instead."""
    return False


def drop_overlap(previous, heard):
    """The next piece repeats the end of the last one. Drop that copy, keep the new words."""
    if not previous or not heard:
        return heard
    prev = previous.split()
    words = heard.split()
    n = 0
    for k in range(min(len(prev), len(words), 40), 2, -1):
        if [w.lower() for w in prev[-k:]] == [w.lower() for w in words[:k]]:
            n = k
            break
    return " ".join(words[n:]).strip()


def live_lock_from(total_s, live_from, heard, window_s=12):
    """Lock the live line once the unsettled tail is longer than the window and has words.
    The full hear at the end still replaces it. Same rule as the speech pad."""
    if heard and total_s - live_from > window_s:
        return total_s
    return live_from


def parakeet_piece_bounds(n_samples, rate=16000):
    """Parakeet's memory grows with the clip. Twenty seconds is the piece."""
    step = rate * 20
    return [(a, min(a + step, n_samples)) for a in range(0, n_samples, step)]

_proc = None
_state = "off"
_used = 0.0
LOAD_TIMEOUT_S = 180
_lock = threading.Lock()


class HearError(Exception):
    pass


class Busy(HearError):
    """Whisper is hearing something else and the caller asked not to wait (live preview)."""


def decode(blob):
    """Any audio (webm/wav) -> 16 kHz mono float32 bytes."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                       input=blob, capture_output=True)
    if p.returncode or not p.stdout:
        raise HearError(p.stderr.decode(errors="replace").strip()[-240:] or "no audio")
    return p.stdout


def _package_c():
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() == "x86_pkg_temp":
                return int((z / "temp").read_text()) / 1000
        except OSError:
            pass
    return None


def _free_mb():
    if not os.path.exists("/proc/meminfo"):          # Windows and Mac: the system manages memory
        return 1 << 20
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024
    return 0


def _start():
    """Start the worker if needed and wait until Whisper is loaded. Caller holds _lock."""
    global _proc, _state
    if _proc and _proc.poll() is None:
        return _proc
    t = _package_c()
    if t is not None and t >= HOT_C:
        raise HearError(f"Chip is {t:.0f} C. Wait until it cools.")
    if _free_mb() < MIN_FREE_MB:
        raise HearError(f"Only {_free_mb()} MB RAM free; Whisper needs {MIN_FREE_MB}.")
    _state = "loading"
    p = subprocess.Popen([str(OV_PYTHON), "-u", __file__, "--worker"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    p.lines = queue.Queue()

    def reader():
        for line in p.stdout:
            p.lines.put(line)
        p.lines.put("")                       # worker exited
    threading.Thread(target=reader, daemon=True).start()
    try:
        first = p.lines.get(timeout=LOAD_TIMEOUT_S)
    except queue.Empty:
        first = ""
    if '"ready"' not in first:
        p.kill()
        _state = "off"
        raise HearError("Whisper did not load in time.")
    _proc = p
    _state = "ready"
    return p


_pho_proc = None


def _pho_stop():
    global _pho_proc
    if _pho_proc is not None and _pho_proc.poll() is None:
        _pho_proc.terminate()
    _pho_proc = None


def _pho_start():
    """PhoWhisper runs in the translator venv. The Whisper worker is the OpenVINO venv, which has no transformers."""
    global _pho_proc
    if _pho_proc is not None and _pho_proc.poll() is None:
        return _pho_proc
    if not (PHO / "config.json").is_file():
        raise HearError("PhoWhisper is not on disk.")
    p = subprocess.Popen([sys.executable, "-u", __file__, "--pho"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    p.lines = queue.Queue()

    def reader():
        for line in p.stdout:
            p.lines.put(line)
        p.lines.put("")
    threading.Thread(target=reader, daemon=True).start()
    try:
        first = p.lines.get(timeout=180)
    except queue.Empty:
        first = ""
    if '"ready"' not in first:
        p.kill()
        raise HearError("PhoWhisper did not load.")
    _pho_proc = p
    return p


def _pho_lines(path, seconds):
    """Yield each piece as soon as PhoWhisper has it, then the joined line.
    A long song is many pieces. The old single wait gave up at three minutes."""
    p = _pho_start()
    p.stdin.write(json.dumps({"path": path}) + "\n")
    p.stdin.flush()
    deadline = time.time() + max(180, 20 * max(seconds, 1))
    while True:
        try:
            line = p.lines.get(timeout=max(1, min(90, deadline - time.time())))
        except queue.Empty:
            p.kill()
            _pho_stop()
            raise HearError("PhoWhisper took too long.")
        if not line:
            _pho_stop()
            raise HearError("PhoWhisper stopped.")
        out = json.loads(line)
        if "error" in out:
            raise HearError(out["error"])
        yield out
        if "text" in out:
            return


def _pho_hear(path, seconds=30):
    text = ""
    for out in _pho_lines(path, seconds):
        if "text" in out:
            text = (out.get("text") or "").strip()
    return [{"speaker": 1, "text": text}] if text else []


_arm_proc = None


def _arm_stop():
    global _arm_proc
    if _arm_proc is not None and _arm_proc.poll() is None:
        _arm_proc.terminate()
    _arm_proc = None


def _arm_start():
    global _arm_proc
    if _arm_proc is not None and _arm_proc.poll() is None:
        return _arm_proc
    p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("armenian_worker.py")), str(ARM)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.lines = queue.Queue()

    def reader():
        for line in p.stdout:
            p.lines.put(line)
        p.lines.put("")
    threading.Thread(target=reader, daemon=True).start()
    try:
        first = p.lines.get(timeout=180)
    except queue.Empty:
        first = ""
    if '"ready"' not in first:
        p.kill()
        raise HearError("Armenian hearing did not load.")
    _arm_proc = p
    return p


def _arm_lines(path, seconds):
    p = _arm_start()
    p.stdin.write(json.dumps({"path": path}) + "\n")
    p.stdin.flush()
    deadline = time.time() + 90 + 10 * max(seconds, 1)
    while True:
        try:
            line = p.lines.get(timeout=max(1, deadline - time.time()))
        except queue.Empty:
            line = ""
        if not line:
            p.kill()
            _arm_stop()
            raise HearError("Armenian hearing stopped. Your take is kept: press Retry.")
        out = json.loads(line)
        if "error" in out:
            raise HearError(out["error"])
        yield out
        if "text" in out:
            return


def _arm_hear(path, seconds=30):
    text = ""
    for out in _arm_lines(path, seconds):
        text = (out.get("text") or text).strip()
    return [{"speaker": 1, "text": text}] if text else []


_giga_proc = None


def _giga_stop():
    global _giga_proc
    if _giga_proc is not None and _giga_proc.poll() is None:
        _giga_proc.terminate()
    _giga_proc = None


def _giga_start():
    global _giga_proc
    if _giga_proc is not None and _giga_proc.poll() is None:
        return _giga_proc
    if not (GIGA / "config.json").is_file():
        raise HearError("GigaAM is not on disk.")
    p = subprocess.Popen([sys.executable, "-u", __file__, "--giga"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    p.lines = queue.Queue()

    def reader():
        for line in p.stdout:
            p.lines.put(line)
        p.lines.put("")
    threading.Thread(target=reader, daemon=True).start()
    try:
        first = p.lines.get(timeout=180)
    except queue.Empty:
        first = ""
    if '"ready"' not in first:
        p.kill()
        raise HearError("GigaAM did not load.")
    _giga_proc = p
    return p


def _giga_lines(path, seconds):
    """Yield each long-form piece, then the joined line. Same wait rule as PhoWhisper."""
    p = _giga_start()
    p.stdin.write(json.dumps({"path": path}) + "\n")
    p.stdin.flush()
    deadline = time.time() + max(180, 20 * max(seconds, 1))
    while True:
        try:
            line = p.lines.get(timeout=max(1, min(90, deadline - time.time())))
        except queue.Empty:
            p.kill()
            _giga_stop()
            raise HearError("GigaAM took too long.")
        if not line:
            _giga_stop()
            raise HearError("GigaAM stopped.")
        out = json.loads(line)
        if "error" in out:
            raise HearError(out["error"])
        yield out
        if "text" in out:
            return


def _giga_hear(path, seconds=30):
    text = ""
    for out in _giga_lines(path, seconds):
        if "text" in out:
            text = (out.get("text") or "").strip()
    return [{"speaker": 1, "text": text}] if text else []


_parakeet_proc = None


def _parakeet_stop():
    global _parakeet_proc
    if _parakeet_proc is not None and _parakeet_proc.poll() is None:
        _parakeet_proc.terminate()
    _parakeet_proc = None


def _parakeet_start():
    """Parakeet runs in the OpenVINO venv, which has sherpa-onnx. The translator venv does not."""
    global _parakeet_proc
    if _parakeet_proc is not None and _parakeet_proc.poll() is None:
        return _parakeet_proc
    if not (PARAKEET / "tokens.txt").is_file():
        raise HearError("Parakeet is not on disk.")
    p = subprocess.Popen([str(OV_PYTHON), "-u", str(Path(__file__).resolve().parent / "parakeet_npu.py")],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.lines = queue.Queue()

    def reader():
        for line in p.stdout:
            p.lines.put(line)
        p.lines.put("")
    threading.Thread(target=reader, daemon=True).start()
    try:
        first = p.lines.get(timeout=180)
    except queue.Empty:
        first = ""
    if '"ready"' not in first:
        p.kill()
        raise HearError("Parakeet did not load.")
    _parakeet_proc = p
    return p


def _parakeet_lines(path, seconds):
    p = _parakeet_start()
    p.stdin.write(json.dumps({"path": path}) + "\n")
    p.stdin.flush()
    deadline = time.time() + max(180, 8 * max(seconds, 1))
    while True:
        try:
            line = p.lines.get(timeout=max(1, min(90, deadline - time.time())))
        except queue.Empty:
            p.kill()
            _parakeet_stop()
            raise HearError("Parakeet took too long.")
        if not line:
            _parakeet_stop()
            raise HearError("Parakeet stopped.")
        out = json.loads(line)
        if "error" in out:
            raise HearError(out["error"])
        yield out
        if "text" in out:
            return


def _parakeet_hear(path, seconds=30):
    text = ""
    for out in _parakeet_lines(path, seconds):
        if "text" in out:
            text = (out.get("text") or "").strip()
    return [{"speaker": 1, "text": text}] if text else []


def preload(langs=None, giga=False, parakeet=False):
    """Load Whisper now. PhoWhisper loads only when Vietnamese is selected.
    GigaAM loads only when Russian hearing is set to it.
    Parakeet is not loaded."""
    global _used
    _used = time.time()          # else the idle reaper stops it within 30 s
    langs = list(langs or [])
    with _lock:
        _start()
    if "hy" in langs and (ARM / "model.bin").is_file():
        _arm_start()
    else:
        _arm_stop()
    if "vi" in langs:
        _pho_start()
    else:
        _pho_stop()
    if giga and "ru" in langs:
        _giga_start()
    else:
        _giga_stop()
    _parakeet_stop()


def status():
    """off / loading / ready / busy"""
    if _state == "loading":
        return "loading"
    if not (_proc and _proc.poll() is None):
        return "off"
    return "busy" if _lock.locked() else "ready"


def hear_turns(blob, lang="en", call="", engine=""):
    """Speaker turns of a take: [{"speaker": 1, "text": ...}, ...]. Speaker numbers stay the same for one
    call id (forgotten when the worker restarts). One voice -> one turn."""
    return _hear(blob, lang, None, True, call or "solo", engine)["turns"]


def hear_turns_stream(blob, lang="en", call="solo", start_s=0.0, end_s=None, engine=""):
    """Like hear_turns, but yields each 15 s piece's turns as soon as Whisper has heard it.
    start_s/end_s: hear only that slice of the take (work-ahead: the page sends the take so far
    and the part since its last cut; a recording's chunks can't be cut, so the server slices)."""
    global _used
    if lang not in LANGS:
        raise HearError(f"unknown language {lang}")
    with _lock:
        pcm = decode(blob)
        a = int(max(0.0, start_s) * 16000) * 4
        b = len(pcm) if end_s is None else min(len(pcm), int(end_s * 16000) * 4)
        pcm = pcm[a:b]
        if len(pcm) < 16000 * 4 * 0.3:          # under 0.3 s: nothing to hear
            return
        path = f"{tempfile.gettempdir()}/tpad-hear-{os.getpid()}-{threading.get_ident()}.f32"
        Path(path).write_bytes(pcm)
        if lang == "vi" and (PHO / "config.json").is_file():
            try:
                seconds = len(pcm) / 4 / 16000
                for out in _pho_lines(path, seconds):
                    heard = (out.get("partial") or "").strip()
                    if heard:
                        yield [{"speaker": 1, "text": heard}]
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return
        if lang == "hy" and (ARM / "model.bin").is_file():
            try:
                for out in _arm_lines(path, len(pcm) / 4 / 16000):
                    if out.get("partial"):
                        yield [{"speaker": 1, "text": out["partial"]}]
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return
        if lang == "ru" and engine == "giga":
            try:
                seconds = len(pcm) / 4 / 16000
                for out in _giga_lines(path, seconds):
                    heard = (out.get("partial") or "").strip()
                    if heard:
                        yield [{"speaker": 1, "text": heard}]
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return
        if parakeet_hears(lang, engine):
            try:
                seconds = len(pcm) / 4 / 16000
                for out in _parakeet_lines(path, seconds):
                    heard = (out.get("partial") or "").strip()
                    if heard:
                        yield [{"speaker": 1, "text": heard}]
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return
        p = _start()
        p.stdin.write(json.dumps({"path": path, "lang": lang, "call": call, "stream": True}) + "\n")
        p.stdin.flush()
        deadline = time.time() + 90 + 2 * len(pcm) / 4 / 16000
        try:
            while True:
                try:
                    line = p.lines.get(timeout=max(1, deadline - time.time()))
                except queue.Empty:
                    p.kill()
                    raise HearError("Whisper stopped or took too long. Your take is kept: press Retry.")
                if not line:
                    raise HearError("Whisper stopped. Your take is kept: press Retry.")
                out = json.loads(line)
                if "error" in out:
                    raise HearError(out["error"])
                if "partial" in out:
                    yield out["partial"]
                    continue
                return                       # the final line: everything was already yielded
        finally:
            _used = time.time()
            Path(path).unlink(missing_ok=True)


def hear(blob, lang="en", tail_s=None, wait=True, engine=""):
    """Text of the clip. tail_s: hear only the last N seconds (live preview).
    wait=False: raise Busy at once instead of queueing behind another clip."""
    return _hear(blob, lang, tail_s, wait, "", engine)["text"]


def _hear(blob, lang, tail_s, wait, call, engine="", start_s=0.0):
    global _used
    if lang not in LANGS:
        raise HearError(f"unknown language {lang}")
    if not _lock.acquire(blocking=wait):
        raise Busy("Whisper is busy")
    try:
        pcm = decode(blob)
        total_s = round(len(pcm) / 4 / 16000, 2)
        if start_s:
            pcm = pcm[int(start_s * 16000) * 4:]
        elif tail_s:
            pcm = pcm[-int(tail_s * 16000) * 4:]       # float32 = 4 bytes per sample
        path = f"{tempfile.gettempdir()}/tpad-hear-{os.getpid()}-{threading.get_ident()}.f32"   # one file per caller
        Path(path).write_bytes(pcm)
        if lang == "vi" and (PHO / "config.json").is_file():
            try:
                turns = _pho_hear(path, len(pcm) / 4 / 16000)
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return {"text": " ".join(t["text"] for t in turns), "turns": turns, "total_s": total_s}
        if lang == "hy" and (ARM / "model.bin").is_file():
            try:
                turns = _arm_hear(path, len(pcm) / 4 / 16000)
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return {"text": " ".join(t["text"] for t in turns), "turns": turns, "total_s": total_s}
        if lang == "ru" and engine == "giga":
            try:
                turns = _giga_hear(path, len(pcm) / 4 / 16000)
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return {"text": " ".join(t["text"] for t in turns), "turns": turns, "total_s": total_s}
        if parakeet_hears(lang, engine):
            try:
                turns = _parakeet_hear(path, len(pcm) / 4 / 16000)
            finally:
                _used = time.time()
                Path(path).unlink(missing_ok=True)
            return {"text": " ".join(t["text"] for t in turns), "turns": turns, "total_s": total_s}
        p = _start()
        p.stdin.write(json.dumps({"path": path, "lang": lang, "call": call}) + "\n")
        p.stdin.flush()
        seconds = len(pcm) / 4 / 16000
        try:
            line = p.lines.get(timeout=90 + 2 * seconds)
        except queue.Empty:
            p.kill()
            line = ""
        _used = time.time()
        Path(path).unlink(missing_ok=True)
    finally:
        _lock.release()
    if not line:
        raise HearError("Whisper stopped or took too long. Your take is kept: press Retry.")
    out = json.loads(line)
    if "error" in out:
        raise HearError(out["error"])
    out["total_s"] = total_s
    return out


def unload():
    """Stop all idle STT workers right now, freeing their RAM."""
    global _proc
    if _lock.acquire(blocking=False):
        try:
            if _proc and _proc.poll() is None:
                _proc.terminate()
            _proc = None
        finally:
            _lock.release()
    _arm_stop()
    _pho_stop()
    _giga_stop()
    _parakeet_stop()


def reap_idle():
    """Call periodically: stop the worker after HEAR_IDLE_S unused, giving the RAM back."""
    global _proc
    with _lock:
        if _proc and _proc.poll() is None and time.time() - _used > HEAR_IDLE_S:
            _proc.terminate()
            _proc = None
    if time.time() - _used > HEAR_IDLE_S:
        _arm_stop()
        _pho_stop()
        _giga_stop()
        _parakeet_stop()


MIN_TURN_WORDS = 4
FEMALE_HZ = 165.0   # median voice pitch above this: a woman's (or child's) voice, below: a man's


def pitch_hz(audio, rate=16000):
    """Median pitch (Hz) of the voiced 40 ms frames, by autocorrelation (70-400 Hz). 0 if nothing voiced."""
    import numpy as np
    frame, hop = int(0.04 * rate), int(0.02 * rate)
    lo, hi = int(rate / 400), int(rate / 70)
    found = []
    for s in range(0, max(0, audio.size - frame), hop):
        x = audio[s:s + frame].astype(np.float64)
        x -= x.mean()
        energy = float((x * x).sum())
        if energy < 1e-4 * frame:
            continue
        ac = np.correlate(x, x, "full")[frame - 1:]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.5:
            found.append(rate / lag)
    return float(np.median(found)) if found else 0.0


def _lpc(x, order):
    """LPC coefficients by Levinson-Durbin."""
    import numpy as np
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    a, e = np.zeros(order + 1), r[0]
    a[0] = 1.0
    for i in range(1, order + 1):
        k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / e
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a[i] = k
        e *= 1 - k * k
        if e <= 0:
            break
    return a


def formants(audio, rate=16000):
    """Median F1-F3 (Hz) over voiced 25 ms frames, by LPC roots. None if too little voice."""
    import numpy as np
    fr, hop = 400, 640
    pre = np.append(audio[:1], audio[1:] - 0.97 * audio[:-1]).astype(np.float64)
    out = []
    for s in range(0, len(pre) - fr, hop):
        x = pre[s:s + fr] * np.hamming(fr)
        if (x * x).mean() < 1e-5:
            continue
        roots = [z for z in np.roots(_lpc(x, 12)) if np.imag(z) > 0]
        fs = sorted(f for f in (np.angle(z) * rate / (2 * np.pi) for z in roots) if 200 < f < 4000)
        if len(fs) >= 3:
            out.append(fs[:3])
    return np.median(np.array(out), axis=0) if len(out) >= 10 else None


def gender_score(audio):
    """> 0: a woman's voice, < 0: a man's. Pitch alone failed (a man at 190 Hz vs a woman at 205 Hz);
    formants (vocal tract length) separate them clearly: woman F1 ~830/F3 ~3280, man ~565/~2950 (takes 2026-11-28)."""
    hz = pitch_hz(audio)
    fm = formants(audio)
    score = (hz - 165) / 40 if hz else 0.0
    if fm is not None:
        score += (fm[0] - 700) / 100 + (fm[2] - 3120) / 150
    return float(score)


def voice_genders(hz):
    """{speaker: median Hz} -> {speaker: "f"/"m"}. First by FEMALE_HZ; then, if every speaker landed on the
    same side but two clearly differ (> 25 %), the higher ones become "f" and the lower "m" (real take 19:24:
    the man spoke at 182 Hz, the woman at 255 Hz)."""
    if len(hz) < 2:
        return {}          # one voice: keep the voice the user chose (a high man's voice once got a female voice)
    out = {n: ("f" if v > FEMALE_HZ else "m") for n, v in hz.items()}
    if len(hz) > 1 and len(set(out.values())) == 1 and max(hz.values()) > 1.25 * min(hz.values()):
        mid = (max(hz.values()) * min(hz.values())) ** 0.5          # geometric middle of the two extremes
        out = {n: ("f" if v > mid else "m") for n, v in hz.items()}
    return out


def _turn_spans(turns, words):
    """(start, end) seconds of each turn, by walking the word list in order (turn text is built from it)."""
    spans, k = [], 0
    for t in turns:
        n = len(t["text"].split())
        ws = words[k:k + n]
        spans.append((ws[0][0], ws[-1][1]) if ws else (0.0, 0.0))
        k += n
    return spans


def _turns(labelled):
    """'Speaker 2: ...' lines -> [{"speaker": 2, "text": ...}], merging back-to-back lines of one speaker."""
    import re
    out = []
    for line in labelled.splitlines():
        m = re.match(r"\s*Speaker (\d+):\s*(.*)", line)
        if not m or not m.group(2).strip():
            continue
        n, t = int(m.group(1)), m.group(2).strip()
        if out and out[-1]["speaker"] == n:
            out[-1]["text"] += " " + t
        else:
            out.append({"speaker": n, "text": t})
    # A turn under MIN_TURN_WORDS is almost always a split mistake (real take 18:51: a lone "Я"):
    # the first joins the next turn, the others join the one before.
    i = 0
    while len(out) > 1 and i < len(out):
        if len(out[i]["text"].split()) >= MIN_TURN_WORDS:
            i += 1
            continue
        if i == 0:
            out[1]["text"] = out[0]["text"] + " " + out[1]["text"]
            out.pop(0)
        else:
            out[i - 1]["text"] += " " + out[i]["text"]
            out.pop(i)
            i -= 1
        # neighbours may now be the same speaker: join them
        j = 1
        while j < len(out):
            if out[j]["speaker"] == out[j - 1]["speaker"]:
                out[j - 1]["text"] += " " + out.pop(j)["text"]
            else:
                j += 1
    return out


def _giga():
    """Russian hearing. Loaded on the first Russian take."""
    if getattr(_giga, "model", None) is None:
        from transformers import AutoModel
        _giga.model = AutoModel.from_pretrained(str(GIGA), trust_remote_code=True).eval()
    return _giga.model


def _pho():
    """Vietnamese hearing. Loaded on the first Vietnamese take, not for English."""
    if getattr(_pho, "pipe", None) is None:
        from transformers import pipeline
        _pho.pipe = pipeline("automatic-speech-recognition", model=str(PHO))
    return _pho.pipe


def _worker():
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # our copy of diarize.py
    import numpy as np
    import openvino_genai as og
    pipe = og.WhisperPipeline(str(WHISPER), DEVICE, word_timestamps=True, CACHE_DIR=CACHE)
    print(json.dumps({"ready": True}), flush=True)
    calls = {}
    for line in sys.stdin:
        try:
            job = json.loads(line)
            audio = np.fromfile(job["path"], dtype=np.float32)
            cfg = pipe.get_generation_config()
            cfg.language = f"<|{job['lang']}|>"
            cfg.task = "transcribe"
            # 15 s pieces: Russian needs far more tokens per second than English, and a 30 s piece
            # overflowed the NPU decoder's fixed length ("roi_end <= max_dim", 2026-11-28).
            parts, step = [], 16000 * 15
            diar = bool(job.get("call"))
            cfg.return_timestamps = diar
            cfg.word_timestamps = diar
            sents, words = [], []

            vi = job.get("lang") == "vi" and (PHO / "config.json").is_file()
            ru = job.get("lang") == "ru" and (GIGA / "config.json").is_file()

            def run(piece, depth=0, off=0.0):
                nonlocal ru
                if piece.size < 1600 or float(abs(piece).max()) < 0.005:
                    return
                if vi:
                    heard = (_pho()({"array": piece, "sampling_rate": 16000}) or {}).get("text", "")
                    heard = pho_trim_loop(str(heard).strip())
                    if heard and not pho_is_loop(heard):
                        parts.append(heard)
                    return
                if ru:
                    import wave
                    path = f"{tempfile.gettempdir()}/tpad-giga-{os.getpid()}.wav"
                    try:
                        with wave.open(path, "w") as w:
                            w.setnchannels(1)
                            w.setsampwidth(2)
                            w.setframerate(16000)
                            w.writeframes((np.clip(piece, -1, 1) * 32767).astype(np.int16).tobytes())
                        tr = _giga().transcribe(path)
                        heard = getattr(tr.get("e2e"), "text", "") if isinstance(tr, dict) else ""
                        if str(heard).strip():
                            parts.append(str(heard).strip())
                        return
                    except Exception as e:
                        print(f"gigaam failed, using whisper: {e}", file=sys.stderr, flush=True)
                        ru = False
                    finally:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                try:
                    r = pipe.generate(piece, cfg)
                except Exception as e:
                    if "max_dim" in str(e) and depth < 3:     # still too many words: halve and retry
                        half = piece.size // 2
                        run(piece[:half], depth + 1, off)
                        run(piece[half:], depth + 1, off + half / 16000)
                        return
                    raise
                if r.texts and str(r.texts[0]).strip():
                    heard = pho_trim_loop(str(r.texts[0]).strip())
                    if heard and not pho_is_loop(heard):
                        parts.append(heard)
                if diar:
                    for ch in list(getattr(r, "chunks", []) or []):
                        if str(ch.text).strip():
                            sents.append([off + float(ch.start_ts), off + float(ch.end_ts), str(ch.text).strip()])
                    for w in list(getattr(r, "words", []) or []):
                        if str(w.word).strip():
                            words.append([off + float(w.start_ts), off + float(w.end_ts), str(w.word).strip()])

            def label(ss, ws, plain):
                turns = [{"speaker": 1, "text": plain}] if plain else []
                if not (diar and ss):
                    return turns
                try:
                    import diarize
                    voices = calls.setdefault(job["call"], diarize.CallVoices())
                    labelled = diarize.label_take(audio, ss, voices, True, ws)
                    turns = _turns(labelled) or turns
                    # high or low voice per speaker (call-wide median), so each gets a matching voice
                    pitches = calls.setdefault(job["call"] + ":pitch", {})
                    scores = calls.setdefault(job["call"] + ":gender", {})
                    for t, (a, b) in zip(turns, _turn_spans(turns, ws)):
                        seg = audio[int(a * 16000):int(b * 16000)] if b > a else audio[:0]
                        if seg.size > 16000 * 1.5:           # 1.5 s of a turn is enough to judge a voice
                            hz = pitch_hz(seg)
                            if hz:
                                pitches.setdefault(t["speaker"], []).append(hz)
                            scores.setdefault(t["speaker"], []).append(gender_score(seg))
                    for t in turns:
                        got, sc = pitches.get(t["speaker"]), scores.get(t["speaker"])
                        t["pitch"] = round(float(np.median(got)), 1) if got else 0.0
                        t["gender"] = ("f" if float(np.median(sc)) > 0 else "m") if sc else ""
                except Exception as e:     # labels are a bonus: plain text stays
                    print(f"diarize failed: {e}", file=sys.stderr, flush=True)
                return turns

            stream = bool(job.get("stream"))
            done_s = done_w = done_p = 0
            all_turns = []
            for s in range(0, max(audio.size, 1), step):
                run(audio[s:s + step], 0, s / 16000)
                if stream:    # this piece's turns go out now, so translation starts while Whisper hears on
                    raw_piece = label(sents[done_s:], words[done_w:], " ".join(parts[done_p:]))
                    done_s, done_w, done_p = len(sents), len(words), len(parts)
                    piece = []
                    for t in raw_piece:
                        kept = without_bumper(t.get("text", ""))
                        if kept:
                            t = dict(t)
                            t["text"] = kept
                            piece.append(t)
                    if piece:
                        all_turns += piece
                        print(json.dumps({"partial": piece}), flush=True)
            text = " ".join(kept for p in parts if (kept := without_bumper(p)))
            if stream:
                turns = all_turns
            else:
                turns = []
                for t in label(sents, words, text):
                    kept = without_bumper(t.get("text", ""))
                    if kept:
                        t = dict(t)
                        t["text"] = kept
                        turns.append(t)
            print(json.dumps({"text": text, "turns": turns}), flush=True)
        except Exception as e:  # keep the worker alive for the next clip
            print(json.dumps({"error": str(e)[:240]}), flush=True)


def giga_needs_longform(seconds):
    """GigaAM's short hear raises once the clip is longer than 30 seconds."""
    return seconds > 25


def giga_longform_segments(result):
    """Long-form returns a dict of heads. The caption we want is the e2e head."""
    if isinstance(result, dict):
        result = result.get("e2e") or next(iter(result.values()))
    return list(result)


def pho_trim_loop(text):
    """Cut a phrase that is said back to back. Keep one copy.

    PhoWhisper locks onto a few words and repeats them to the end of a piece.
    """
    words = str(text or "").split()
    for n in range(3, 9):
        i = 0
        while i + 2 * n <= len(words):
            gram = [w.lower() for w in words[i:i + n]]
            j = i + n
            copies = 1
            while j + n <= len(words) and [w.lower() for w in words[j:j + n]] == gram:
                copies += 1
                j += n
            if copies >= 2:
                return " ".join(words[:i + n])
            i += 1
    return " ".join(words)


def pho_is_loop(text):
    """True when a piece is the same short phrase over and over.

    PhoWhisper does this on a bed of music or noise. A real sentence does not.
    """
    words = pho_trim_loop(text).lower().split()
    if len(words) < 16:
        return False
    return len(set(words)) / len(words) < 0.35


def pho_piece_bounds(n_samples, rate=16000, seconds=15):
    """Start and end of each piece. PhoWhisper stops on one clip longer than 30 seconds."""
    step = rate * seconds
    if n_samples <= 0 or step <= 0:
        return []
    return [(s, min(n_samples, s + step)) for s in range(0, n_samples, step)]


def _pho_main():
    import numpy as np
    from transformers import pipeline
    pipe = pipeline("automatic-speech-recognition", model=str(PHO))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            audio = np.fromfile(job["path"], dtype=np.float32)
            parts = []
            for a, b in pho_piece_bounds(audio.size):
                piece = audio[a:b]
                if piece.size < 1600 or float(abs(piece).max()) < 0.005:
                    continue
                heard = (pipe({"array": piece, "sampling_rate": 16000}) or {}).get("text", "")
                heard = pho_trim_loop(str(heard).strip())
                if heard and not pho_is_loop(heard):
                    parts.append(heard)
                    print(json.dumps({"partial": parts[-1]}), flush=True)
            print(json.dumps({"text": " ".join(parts)}), flush=True)
        except Exception as e:
            print(json.dumps({"error": str(e)[:240]}), flush=True)


def _giga_main():
    import numpy as np
    import torch
    import torchaudio.transforms as T
    import wave
    _init = T.MelSpectrogram.__init__

    def init(self, *a, **k):
        with torch.device("cpu"):
            return _init(self, *a, **k)
    T.MelSpectrogram.__init__ = init
    import torch.nn as nn
    nn.Module.all_tied_weights_keys = {}
    from transformers import AutoModel
    model = AutoModel.from_pretrained(str(GIGA), trust_remote_code=True, low_cpu_mem_usage=False).eval()
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        wav = ""
        try:
            job = json.loads(line)
            audio = np.fromfile(job["path"], dtype=np.float32)
            wav = f"{tempfile.gettempdir()}/tpad-giga-{os.getpid()}.wav"
            with wave.open(wav, "w") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            seconds = audio.size / 16000
            if giga_needs_longform(seconds):
                result = model.transcribe_longform(wav)
                parts = []
                for seg in giga_longform_segments(result):
                    heard = str(getattr(seg, "text", "") or "").strip()
                    if heard:
                        parts.append(heard)
                        print(json.dumps({"partial": heard}), flush=True)
                print(json.dumps({"text": " ".join(parts)}), flush=True)
            else:
                heard = str(model.transcribe(wav)["e2e"].text or "").strip()
                if heard:
                    print(json.dumps({"partial": heard}), flush=True)
                print(json.dumps({"text": heard}), flush=True)
        except Exception as e:
            print(json.dumps({"error": str(e)[:240]}), flush=True)
        finally:
            if wav:
                try:
                    os.remove(wav)
                except OSError:
                    pass


if __name__ == "__main__" and "--giga" in sys.argv:
    try:
        _giga_main()
    except BrokenPipeError:
        sys.exit(0)

if __name__ == "__main__" and "--pho" in sys.argv:
    try:
        _pho_main()
    except BrokenPipeError:
        sys.exit(0)

if __name__ == "__main__" and "--worker" in sys.argv:
    try:
        _worker()
    except BrokenPipeError:  # server went away (restart): exit quietly, the NPU memory goes with us
        sys.exit(0)
