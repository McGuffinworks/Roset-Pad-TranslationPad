import io, wave
from voice import speak, VOICES

def test_russian_voices_are_available():
    assert {"irina", "denis", "dmitri", "ruslan"} <= set(VOICES)

def test_speak_returns_playable_wav_of_reasonable_length():
    wav = speak("Привет, как дела?", voice="irina")
    with wave.open(io.BytesIO(wav)) as w:
        seconds = w.getnframes() / w.getframerate()
    assert 0.5 < seconds < 5

def test_vietnamese_has_a_man_and_several_women():
    from voice import voices_for
    vi = voices_for("vi")
    assert vi[:5] == ["ngoclan", "minhanh", "quanghuy", "thuha", "yennhi"]
    assert "vais1000" in vi

def test_vietnamese_voice_speaks():
    from voice import voices_for
    v = voices_for("vi")[0]
    wav = speak("Xin chào, bạn khỏe không?", voice=v)
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnframes() / w.getframerate() > 0.5

def test_english_has_natural_kokoro_voices_first():
    from voice import voices_for
    en = voices_for("en")
    assert en[0] == "af_heart" and "am_michael" in en

def test_kokoro_voice_speaks_english():
    wav = speak("Hello, nice to meet you.", voice="af_heart")
    with wave.open(io.BytesIO(wav)) as w:
        assert 0.8 < w.getnframes() / w.getframerate() < 6

def test_russian_offers_silero_voices_first():
    from voice import voices_for
    ru = voices_for("ru")
    assert ru[0] == "xenia" and {"aidar", "eugene", "baya", "kseniya"} <= set(ru)

def test_silero_voice_speaks_russian():
    wav = speak("Добрый вечер, как ваши дела?", voice="xenia")
    with wave.open(io.BytesIO(wav)) as w:
        assert 1 < w.getnframes() / w.getframerate() < 6

def test_xtts_voices_listed_for_russian_and_english():
    from voice import voices_for
    assert {"ana-ru", "damien-ru"} <= set(voices_for("ru"))
    assert {"ana-en", "damien-en"} <= set(voices_for("en"))

def test_xtts_speaks_russian():
    wav = speak("Добрый вечер.", voice="ana-ru")
    with wave.open(io.BytesIO(wav)) as w:
        assert 0.5 < w.getnframes() / w.getframerate() < 6

def test_speed_levels():
    import pytest, voice
    assert voice.perf() == "efficient"
    voice.set_perf("fast")
    assert voice.perf() == "fast" and voice.PERF["fast"]["threads"] > voice.PERF["efficient"]["threads"]
    voice.set_perf("efficient")
    with pytest.raises(ValueError):
        voice.set_perf("ludicrous")

def test_medium_starts_on_fast_cores_then_works_ahead_on_efficient_ones():
    import voice
    voice.set_perf("medium")
    voice._last_done = 0.0                      # idle: the next line is a first line
    assert voice._plan()[0] == "0-11"
    voice._done()                               # a line was just made: the next ones work ahead, cool
    assert voice._plan()[0] == "12-21"
    voice.set_perf("efficient")

def test_fast_speed_uses_two_xtts_workers_others_one():
    import voice
    voice.set_perf("fast")
    assert len(voice._xslots()) == 2
    voice.set_perf("efficient")
    assert len(voice._xslots()) == 1
