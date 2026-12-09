"""Voice seam: speak(text, voice) -> WAV bytes.
English: Kokoro voices (natural, the speech pad's engine) in a child process; Russian/Vietnamese: Piper."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
PIPER = HERE / "models" / "piper"
OV_PYTHON = Path(os.environ.get("TPAD_OV_PYTHON") or sys.executable)
SILERO_RU = HERE / "models" / "silero" / "v4_ru.pt"
SILERO = ["xenia", "baya", "kseniya", "aidar", "eugene"]   # natural Russian, fast on CPU (non-commercial licence)
KOKORO = ["af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "bf_emma", "bm_george"]
# Same Kokoro model, other languages. Files are already next to the English voices. No Russian, no Catalan.
KOKORO_OTHER = {"ef_dora": "es", "em_alex": "es", "em_santa": "es", "ff_siwis": "fr",
                "if_sara": "it", "im_nicola": "it"}

# Speed levels for the CPU voices (P-cores 0-11, E-cores 12-19, low-power 20-21 on the 155H).
# The 95 C pause stays on at every level (XTTS on all cores once hit the 100 C limit).
PERF = {"efficient": {"cpus": "12-19", "threads": 4},
        # medium = "out of the mud fast, then work ahead cool": the first line after a pause runs on the
        # P-cores (quick start), the next lines are made ahead on the E-cores while it plays.
        "medium": {"cpus": "12-21", "threads": 6, "first_cpus": "0-11", "first_threads": 10},
        # fast: two XTTS workers side by side (one on the P-cores, one on the E-cores): one process with 16 threads
        # left most cores idle; two lines at once use them (each worker ~2.5 GB RAM).
        "fast": {"cpus": "0-21", "threads": 16, "xtts_slots": [("0-11", 8), ("12-21", 8)]}}
IDLE_S = 3.0          # no voice work for this long = the next line is a "first" line
VOICE_IDLE_S = 300.0  # unload voice workers and cached models after 5 min unused
_last_done = 0.0
_perf = "efficient"


def perf():
    return _perf


def _plan():
    """(cpus, threads) for the next line, by the Speed setting and whether the voice was idle."""
    import time
    p = PERF[_perf]
    if "first_cpus" in p and time.time() - _last_done > IDLE_S:
        return p["first_cpus"], p["first_threads"]
    return p["cpus"], p["threads"]


# The core numbers in PERF belong to the 22-thread chip it was built on. Elsewhere the system picks.
TASKSET = shutil.which("taskset") if (os.cpu_count() or 0) >= 22 else None


def _on_cores(cpus):
    return [TASKSET, "-c", cpus] if TASKSET else []


def _pin(proc, cpus):
    if TASKSET and proc is not None and proc.poll() is None:
        subprocess.run(["taskset", "-a", "-p", "-c", cpus, str(proc.pid)], capture_output=True)


def _done():
    global _last_done
    import time
    _last_done = time.time()


def set_perf(level):
    """Switch speed without restarting: re-pins the running XTTS/Kokoro workers, sets torch threads."""
    global _perf, _kproc
    if level not in PERF:
        raise ValueError(f"speed must be one of {list(PERF)}")
    _perf = level
    cpus = PERF[level]["cpus"]
    with _xcond:
        slots = _xslots()
        for i, w in enumerate(_xpool):
            if i >= len(slots) and w["proc"] is not None and w["proc"].poll() is None and not w["busy"]:
                w["proc"].terminate(); w["proc"] = None                    # not needed at this speed: free its RAM
            elif i < len(slots):
                _pin(w["proc"], slots[i][0])
    if _kproc is not None and _kproc.poll() is None:      # Kokoro's thread count is fixed at load: restart it (~2 s)
        _kproc.terminate()
        _kproc = None
    try:
        import torch
        torch.set_num_threads(PERF[level]["threads"])      # Silero runs in this process
    except Exception:
        pass


# short name -> (language, engine, model path)
VOICES = {p.name.split("-")[1]: (p.name[:2], "piper", p) for p in PIPER.glob("*.onnx")}
VOICES.update({k: ("en", "kokoro", None) for k in KOKORO})
VOICES.update({k: (lang, "kokoro", None) for k, lang in KOKORO_OTHER.items()})
if SILERO_RU.is_file():
    VOICES.update({k: ("ru", "silero", SILERO_RU) for k in SILERO})
XTTS_PY = HERE / ".venv-xtts" / "bin" / "python"
XTTS = {"ana": "Ana Florence", "claribel": "Claribel Dervla", "daisy": "Daisy Studious", "sofia": "Sofia Hellen",
        "damien": "Damien Black", "andrew": "Andrew Chipper", "viktor": "Viktor Menelaos", "craig": "Craig Gutsy"}
# XTTS v2 speaks these. Catalan has no XTTS code: the voice id is *-ca, the worker is told "es".
# German and Dutch are native XTTS languages. Swedish, Danish, and Norwegian are not.
XTTS_LANGS = ("en", "ru", "it", "fr", "es", "ca", "de", "nl")
XTTS_SPEAK = {"ca": "es"}
if XTTS_PY.is_file():
    for short in XTTS:
        for lang in XTTS_LANGS:
            VOICES[f"{short}-{lang}"] = (lang, "xtts", None)
# One model, five speakers (4 women, 1 man). The file name would also register "csa5"; that is not a voice.
VI_SPEAKERS = {"ngoclan": 0, "minhanh": 1, "quanghuy": 2, "thuha": 3, "yennhi": 4}
_CSA = PIPER / "vi_VN-csa5-medium.onnx"
if _CSA.is_file():
    VOICES.pop("csa5", None)
    for _name in VI_SPEAKERS:
        VOICES[_name] = ("vi", "piper", _CSA)
PREFERRED = (list(VI_SPEAKERS) + KOKORO + list(KOKORO_OTHER) + SILERO
             + ["lisa", "nst", "dansk", "norsk", "tetiana"]
             + [f"{s}-{l}" for s in XTTS for l in XTTS_LANGS])


def voices_for(lang):
    names = [n for n, (l, _, _) in VOICES.items() if l == lang]
    preferred = list(VIENEU) + PREFERRED
    return [k for k in preferred if k in names] + sorted(n for n in names if n not in preferred)


_vproc = None
_vlock = threading.RLock()
VIENEU = {}   # voice id -> True if the preset label says Nữ


def load_vieneu():
    """Start the VieNeu worker if needed. Called when the pad switches to Vietnamese."""
    global _vproc
    with _vlock:
        if _vproc is None or _vproc.poll() is not None or not VIENEU:
            _vproc = subprocess.Popen([sys.executable, "-u", str(HERE / "vieneu_worker.py")],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            ready = json.loads(_vproc.stdout.readline() or '{"error": "VieNeu worker died"}')
            if "error" in ready:
                raise RuntimeError(ready["error"])
            VIENEU.clear()
            for label, vid in ready["voices"]:
                VIENEU[vid] = "Nữ" in label
                VOICES[vid] = ("vi", "vieneu", None)
        _done()
        return [{"id": vid, "female": female} for vid, female in VIENEU.items()]


def _vieneu(text, voice):
    out = f"{tempfile.gettempdir()}/tpad-vie-{os.getpid()}-{threading.get_ident()}.wav"
    with _vlock:
        load_vieneu()
        _vproc.stdin.write(json.dumps({"text": text, "voice": voice, "out": out}, ensure_ascii=False) + "\n")
        _vproc.stdin.flush()
        reply = json.loads(_vproc.stdout.readline() or '{"error": "VieNeu worker died"}')
    if "error" in reply:
        raise RuntimeError(reply["error"])
    data = Path(out).read_bytes()
    Path(out).unlink(missing_ok=True)
    return data


@lru_cache(maxsize=None)
def _piper(voice):
    from piper import PiperVoice
    return PiperVoice.load(str(VOICES[voice][2]))


_kproc = None
_klock = threading.Lock()


def _kokoro(text, voice):
    global _kproc
    out = f"{tempfile.gettempdir()}/tpad-say-{os.getpid()}-{threading.get_ident()}.wav"
    with _klock:
        if _kproc is None or _kproc.poll() is not None:
            _kproc = subprocess.Popen([*_on_cores(PERF[_perf]["cpus"]), str(OV_PYTHON), "-u", str(HERE / "kokoro_worker.py"),
                                       str(PERF[_perf]["threads"] // 2)],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        _pin(_kproc, _plan()[0])
        _kproc.stdin.write(json.dumps({"text": text, "voice": voice, "out": out}) + "\n")
        _kproc.stdin.flush()
        reply = json.loads(_kproc.stdout.readline() or '{"error": "Kokoro worker died"}')
        _done()
    if "error" in reply:
        raise RuntimeError(reply["error"])
    data = Path(out).read_bytes()
    Path(out).unlink(missing_ok=True)
    return data


_slock = threading.Lock()


@lru_cache(maxsize=1)
def _silero_model():
    import torch
    torch.set_num_threads(PERF[_perf]["threads"])
    m = torch.package.PackageImporter(str(SILERO_RU)).load_pickle("tts_models", "model")
    m.to("cpu")
    return m


def _silero(text, voice):
    import numpy as np
    with _slock:
        m = _silero_model()
        parts = []
        for chunk in _sentences(text, 800):      # Silero's limit is ~1000 chars per call
            parts.append(m.apply_tts(text=chunk, speaker=voice, sample_rate=48000, put_accent=True, put_yo=True).numpy())
    audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def _sentences(text, limit):
    import re
    out, cur = [], ""
    for s in re.findall(r"[^.!?…]+[.!?…]*\s*", text) or [text]:
        if cur and len(cur) + len(s) > limit:
            out.append(cur.strip()); cur = ""
        cur += s
    if cur.strip():
        out.append(cur.strip())
    return out


# XTTS worker pool: one worker normally, two on Fast. Each entry: {"proc", "busy", "loading"}.
_xpool = []
_xcond = threading.Condition()


def _xslots():
    """[(cpus, threads)] for each XTTS worker at this speed."""
    p = PERF[_perf]
    return p.get("xtts_slots") or [(p["cpus"], p["threads"])]


def _xspawn(i):
    """Start worker i (~50 s load). Called without _xcond held; the entry is marked loading."""
    w = _xpool[i]
    cpus = _xslots()[i][0] if i < len(_xslots()) else PERF[_perf]["cpus"]
    proc = subprocess.Popen([*_on_cores(cpus), str(XTTS_PY), "-u", str(HERE / "xtts_worker.py")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "TTS_HOME": str(HERE / "models" / "xtts")})
    ok = '"ready"' in proc.stdout.readline()
    with _xcond:
        w["loading"] = False
        w["proc"] = proc if ok else None
        _xcond.notify_all()
    if not ok:
        proc.kill()
        raise RuntimeError("XTTS did not load")


def _xalive(w):
    return w["proc"] is not None and w["proc"].poll() is None


def _xget():
    """Wait for a free worker (starting one if needed); returns its index, marked busy."""
    with _xcond:
        while len(_xpool) < len(_xslots()):
            _xpool.append({"proc": None, "busy": False, "loading": False})
        while True:
            n = len(_xslots())
            for i in range(n):                       # a loaded, free worker
                w = _xpool[i]
                if _xalive(w) and not w["busy"]:
                    w["busy"] = True
                    return i
            for i in range(n):                       # none: start one that is down
                w = _xpool[i]
                if not _xalive(w) and not w["loading"]:
                    w["loading"] = w["busy"] = True
                    break
            else:
                _xcond.wait()
                continue
            break
    try:
        _xspawn(i)
    except Exception:
        _xrelease(i)
        raise
    return i


def _xrelease(i):
    with _xcond:
        _xpool[i]["busy"] = False
        _xcond.notify_all()


def keep_for(langs):
    """Stop voice engines the two selected languages do not use."""
    global _kproc, _vproc
    langs = set(langs or [])
    if not langs & {"en", "es", "fr", "it"} and _kproc is not None and _kproc.poll() is None:
        _kproc.terminate()
        _kproc = None
    if "vi" not in langs and _vproc is not None and _vproc.poll() is None:
        _vproc.terminate()
        _vproc = None
    if not langs & {"ru", "it", "fr", "es", "ca", "de", "nl"}:
        with _xcond:
            for w in _xpool:
                if w["proc"] is not None and w["proc"].poll() is None and not w["busy"]:
                    w["proc"].terminate()
                    w["proc"] = None


def preload_xtts():
    """Load every XTTS worker this speed uses (in parallel)."""
    with _xcond:
        while len(_xpool) < len(_xslots()):
            _xpool.append({"proc": None, "busy": False, "loading": False})
        todo = [i for i in range(len(_xslots())) if not _xalive(_xpool[i]) and not _xpool[i]["loading"]]
        for i in todo:
            _xpool[i]["loading"] = True
    threads = [threading.Thread(target=_xspawn, args=(i,)) for i in todo]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    _done()


def unload():
    """Stop all idle voice workers and clear cached TTS models, freeing RAM."""
    import gc
    global _kproc, _vproc
    if _klock.acquire(blocking=False):
        try:
            if _kproc is not None and _kproc.poll() is None:
                _kproc.terminate()
            _kproc = None
        finally:
            _klock.release()
    if _vlock.acquire(blocking=False):
        try:
            if _vproc is not None and _vproc.poll() is None:
                _vproc.terminate()
            _vproc = None
        finally:
            _vlock.release()
    with _xcond:
        for w in _xpool:
            if w["proc"] is not None and w["proc"].poll() is None and not w["busy"] and not w["loading"]:
                w["proc"].terminate()
                w["proc"] = None
    if _slock.acquire(blocking=False):
        try:
            _silero_model.cache_clear()
        finally:
            _slock.release()
    _piper.cache_clear()
    gc.collect()


def reap_idle(idle_s=VOICE_IDLE_S):
    """Stop idle voice workers after VOICE_IDLE_S unused, giving the RAM back."""
    import time
    if _last_done and time.time() - _last_done > idle_s:
        unload()


def xtts_status():
    with _xcond:
        ws = _xpool[:len(_xslots())]
        if any(w["loading"] for w in ws):
            return "loading"
        live = [w for w in ws if _xalive(w)]
        if not live:
            return "off"
        return "busy" if all(w["busy"] for w in live) else "ready"


def _xtts(text, voice):
    short, lang = voice.rsplit("-", 1)
    out = f"{tempfile.gettempdir()}/tpad-xtts-{os.getpid()}-{threading.get_ident()}.wav"
    i = _xget()
    try:
        w = _xpool[i]
        slots = _xslots()
        cpus, threads = (slots[i] if "xtts_slots" in PERF[_perf] else _plan())
        _pin(w["proc"], cpus)
        w["proc"].stdin.write(json.dumps({"text": text, "speaker": XTTS[short],
                                          "lang": XTTS_SPEAK.get(lang, lang), "out": out,
                                          "threads": threads}) + "\n")
        w["proc"].stdin.flush()
        reply = json.loads(w["proc"].stdout.readline() or '{"error": "XTTS worker died"}')
        _done()
    finally:
        _xrelease(i)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    data = Path(out).read_bytes()
    Path(out).unlink(missing_ok=True)
    return data


def speak(text, voice="irina"):
    engine = VOICES[voice][1]
    if engine == "xtts":
        return _xtts(text, voice)
    if engine == "kokoro":
        return _kokoro(text, voice)
    if engine == "silero":
        return _silero(text, voice)
    if engine == "vieneu":
        return _vieneu(text, voice)
    v = _piper(voice)
    buf = io.BytesIO()
    syn = None
    if voice in VI_SPEAKERS:
        from piper.config import SynthesisConfig
        syn = SynthesisConfig(speaker_id=VI_SPEAKERS[voice],
                              length_scale=1.2 if VI_SPEAKERS[voice] in (1, 2, 3) else 1.0)
    with wave.open(buf, "wb") as w:
        v.synthesize_wav(text, w, syn_config=syn)
    return buf.getvalue()
