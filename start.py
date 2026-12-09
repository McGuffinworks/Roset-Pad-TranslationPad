#!/usr/bin/env python3
"""Start Roset Pad on Windows, an Apple-chip Mac or Linux. Asks before it downloads anything.

    python start.py          (--yes answers yes to every question, --no-open leaves the browser closed)

Needs: Python 3.10+, ffmpeg, and llama-server (llama.cpp). Everything stays on this computer.
"""
import os, platform, shutil, signal, subprocess, sys, threading, time, urllib.request, venv, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = os.environ.get("TPAD_PORT", "8102")
LLAMA_PORT = os.environ.get("TPAD_LLAMA_PORT", "8181")
HYMT = HERE / "models/translate/Hy-MT3-1.8B-Q8_0.gguf"                       # Apache-2.0
OV = {"whisper-large-v3-turbo-int8-ov": "hearing", "Kokoro-82M-int8-ov": "voices for English, Spanish, French, Italian"}
# local name -> file in rhasspy/piper-voices (voice licences: CC0, CC BY, CC BY-SA; see each MODEL_CARD)
PIPER = {"ca_ES-upc_ona-medium": "ca/ca_ES/upc_ona/medium/ca_ES-upc_ona-medium",
         "de_DE-thorsten-medium": "de/de_DE/thorsten/medium/de_DE-thorsten-medium",
         "nl_NL-pim-medium": "nl/nl_NL/pim/medium/nl_NL-pim-medium",
         "da_DK-dansk-medium": "da/da_DK/talesyntese/medium/da_DK-talesyntese-medium",
         "no_NO-norsk-medium": "no/no_NO/talesyntese/medium/no_NO-talesyntese-medium",
         "sv_SE-nst-medium": "sv/sv_SE/nst/medium/sv_SE-nst-medium",
         "ru_RU-dmitri-medium": "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
         "uk_UA-ukrainian_tts-medium": "uk/uk_UA/ukrainian_tts/medium/uk_UA-ukrainian_tts-medium",
         "vi_VN-vais1000-medium": "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium"}
GET = ("import shutil, sys; from huggingface_hub import hf_hub_download as one, snapshot_download as all_;"
       "kind = sys.argv[1]\n"
       "if kind == 'repo': all_(sys.argv[2], local_dir=sys.argv[3])\n"
       "else:\n"
       "    import pathlib; to = pathlib.Path(sys.argv[4]); to.parent.mkdir(parents=True, exist_ok=True)\n"
       "    shutil.copyfile(one(sys.argv[2], sys.argv[3]), to)\n")


def yes(question):
    return "--yes" in sys.argv or input(question + " [y/N] ").strip().lower().startswith("y")


def python_with_packages():
    if os.environ.get("TPAD_PYTHON"):
        return os.environ["TPAD_PYTHON"]
    py = HERE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        if not yes("Install the packages into this folder (.venv)?"):
            sys.exit("Nothing installed.")
        venv.create(HERE / ".venv", with_pip=True)
        subprocess.run([str(py), "-m", "pip", "install", "-r", str(HERE / "requirements.txt")], check=True)
    return str(py)


def fetch_models(py):
    jobs = []
    for name in OV:
        if not (HERE / "openvino-models" / name).is_dir():
            jobs.append(["repo", "OpenVINO/" + name, str(HERE / "openvino-models" / name)])
    if not HYMT.exists():
        jobs.append(["file", "tencent/Hy-MT3-1.8B-GGUF", HYMT.name, str(HYMT)])
    for local, remote in PIPER.items():
        for end in (".onnx", ".onnx.json"):
            if not (HERE / "models/piper" / (local + end)).exists():
                jobs.append(["file", "rhasspy/piper-voices", remote + end, str(HERE / "models/piper" / (local + end))])
    if jobs:
        if not yes("Download the models from Hugging Face (about 3.5 GB the first time)?"):
            sys.exit("No models, so nothing to start.")
        for job in jobs:
            print("getting", job[2] if job[0] == "file" else job[1], flush=True)
            subprocess.run([py, "-c", GET, *job], check=True)


def wait_for(url, proc, seconds, what):
    for _ in range(seconds):
        try:
            urllib.request.urlopen(url, timeout=3).read()
            return
        except Exception:
            if proc.poll() is not None:
                sys.exit(f"{what} stopped while starting. See models/translate/server.log.")
            time.sleep(1)
    sys.exit(f"{what} did not start in time.")


def main():
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed.")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        sys.exit("On a Mac this needs an Apple chip (M1 or newer). Intel Macs are not supported.")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is missing. Mac: brew install ffmpeg   Windows: winget install ffmpeg   Then run this again.")
    llama = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if not llama:
        sys.exit("llama.cpp is missing. Mac: brew install llama.cpp   Windows: winget install llama.cpp   "
                 "Then open a new window and run this again.")
    py = python_with_packages()
    fetch_models(py)
    HYMT.parent.mkdir(parents=True, exist_ok=True)
    log = open(HYMT.parent / "server.log", "w", encoding="utf-8")
    model = subprocess.Popen([llama, "-m", str(HYMT), "--alias", "hy-mt3-1.8b-q8", "--host", "127.0.0.1",
                              "--port", LLAMA_PORT, "-c", "4096", "-ngl", "99"], stdout=log, stderr=subprocess.STDOUT)
    pad = None
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    try:
        wait_for(f"http://127.0.0.1:{LLAMA_PORT}/health", model, 180, "The translation server")
        env = dict(os.environ, PYTHONUTF8="1", TPAD_OV_PYTHON=py,
                   TPAD_TRANSLATE_URL=f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions")
        pad = subprocess.Popen([py, str(HERE / "server.py")], env=env)
        if "--no-open" not in sys.argv:
            threading.Thread(target=lambda: (time.sleep(3), webbrowser.open(f"http://127.0.0.1:{PORT}/")), daemon=True).start()
        pad.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in (pad, model):
            if p is not None and p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
