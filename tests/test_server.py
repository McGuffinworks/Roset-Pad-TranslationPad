import json, threading, urllib.request
import pytest
import server

@pytest.fixture(scope="module")
def url():
    server.LOG = __import__("pathlib").Path("/tmp/tpad-test-events.log")   # keep tests out of the live log
    httpd = server.make(port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()

def post(url, path, body):
    r = urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode(),
                               {"Content-Type": "application/json"}))
    return r.status, r.read()

def test_page_is_served(url):
    html = urllib.request.urlopen(url + "/").read().decode()
    assert "Translation pad" in html

def test_typed_line_is_translated(url):
    status, body = post(url, "/api/translate", {"text": "Good night.", "direction": "en-ru", "quality": "fast"})
    out = json.loads(body)
    assert status == 200 and any("а" <= c <= "я" for c in out["text"].lower())

def test_say_returns_wav(url):
    status, body = post(url, "/api/say", {"text": "Спокойной ночи", "voice": "irina"})
    assert status == 200 and body[:4] == b"RIFF"

def test_voices_listed_per_language(url):
    v = json.loads(urllib.request.urlopen(url + "/api/voices").read())
    assert "irina" in v["ru"] and v["vi"] and v["en"]

def test_say_can_return_mp3_for_saving(url):
    status, body = post(url, "/api/say?fmt=mp3", {"text": "Доброе утро", "voice": "irina"})
    assert status == 200 and (body[:3] == b"ID3" or body[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"))

def test_status_reports_whisper_state(url):
    w = json.loads(urllib.request.urlopen(url + "/api/status").read())["whisper"]
    assert w in {"off", "loading", "ready", "busy"}

def test_whole_take_is_one_audio_file_with_offsets(url):
    req = urllib.request.Request(url + "/api/say_take", json.dumps({"parts": [
        {"text": "Добрый день.", "voice": "xenia"}, {"text": "Hello there.", "voice": "amy"}]}).encode(),
        {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req)
    offsets = json.loads(r.headers["X-Offsets"])
    body = r.read()
    assert body[:4] == b"RIFF" and len(offsets) == 2 and offsets[0] == 0 and offsets[1] > 0.5

def test_speed_can_be_set(url):
    status, body = post(url, "/api/perf", {"level": "medium"})
    assert status == 200 and json.loads(body)["perf"] == "medium"
    post(url, "/api/perf", {"level": "efficient"})

def test_font_files_are_served(url):
    r = urllib.request.urlopen(url + "/fonts/nunito-sans-cyrillic.woff2")
    assert r.headers["Content-Type"] == "font/woff2" and r.read()[:4] == b"wOF2"

def test_no_path_tricks_outside_fonts(url):
    import urllib.error
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url + "/fonts/..%2Fserver.py")

def test_listen_takes_are_not_kept(url, tmp_path):
    import io, wave
    keep = server.HERE / "takes"
    before = set(keep.glob("*.webm")) if keep.is_dir() else set()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 16000)
    req = urllib.request.Request(url + "/api/hear?lang=ru&call=t&stream=1&nosave=1", buf.getvalue())
    urllib.request.urlopen(req).read()
    after = set(keep.glob("*.webm")) if keep.is_dir() else set()
    assert after == before

def test_load_reports_cpu_and_every_engine(url):
    v = json.loads(urllib.request.urlopen(url + "/api/load").read())
    assert 0 <= v["cpu"] <= 100 and v["temp_c"] > 0
    assert {"whisper", "gemma", "voices"} <= set(v["busy"])


def test_unload_offloads_models(url):
    status, body = post(url, "/api/unload", {})
    out = json.loads(body)
    assert status == 200 and out["unloaded"] is True
    assert out["whisper"] == "off" and out["xtts"] == "off"


def test_beacon_unload_schedules_and_status_cancels(url):
    status, body = post(url, "/api/unload?beacon=1", {})
    assert status == 200 and json.loads(body)["scheduled"] is True
    urllib.request.urlopen(url + "/api/status").read()
    assert server._unload_timer is None
