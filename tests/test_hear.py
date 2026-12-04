import pytest
from voice import speak
from hear import hear

pytestmark = pytest.mark.npu  # loads Whisper on the NPU (~10 s first time)

def test_hears_russian_spoken_by_a_russian_voice():
    text = hear(speak("Привет, как дела?", voice="dmitri"), lang="ru").lower()
    assert "привет" in text

def test_hears_vietnamese():
    text = hear(speak("Xin chào", voice="vais1000"), lang="vi").lower()
    assert "chào" in text

def test_live_preview_never_waits_behind_a_busy_whisper():
    import threading, time, hear as h
    with h._lock:                      # someone else is hearing
        t = time.time()
        with pytest.raises(h.Busy):
            hear(speak("Привет", voice="dmitri"), lang="ru", wait=False)
        assert time.time() - t < 1

def test_live_preview_hears_only_the_tail():
    long = speak("Один. Два. Три. Четыре. Пять. Шесть. Семь. Восемь. Девять. Десять.", voice="dmitri")
    text = hear(long, lang="ru", tail_s=2.5).lower()
    assert "один" not in text

def test_preload_reports_ready_and_status_follows():
    import hear as h
    h.preload()
    assert h.status() == "ready"

def _two_voices():
    import io, wave
    import numpy as np
    def pcm(t, v):
        with wave.open(io.BytesIO(speak(t, voice=v))) as w:
            return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    r, a = pcm("Добрый день. Я хотел бы заказать столик на двоих сегодня вечером, примерно на восемь часов.", "aidar")
    _, b = pcm("Конечно, у нас есть свободный столик у окна. Как вас зовут, и какой номер телефона?", "xenia")
    gap = np.zeros(int(r * 0.6), np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(r); w.writeframes(np.concatenate([a, gap, b]).tobytes())
    return buf.getvalue()

def test_two_speakers_come_back_as_two_turns():
    import hear as h
    turns = h.hear_turns(_two_voices(), lang="ru", call="test-call")
    assert [t["speaker"] for t in turns] == [1, 2]
    assert "столик" in turns[0]["text"] and "окна" in turns[1]["text"]

def test_tiny_turns_join_their_neighbour():
    from hear import _turns
    got = _turns("Speaker 1: Я\nSpeaker 2: иногда езжу на автобусе, когда сильный снег.\nSpeaker 1: Да.\nSpeaker 1: Я тоже зимой оставляю машину дома.")
    assert [t["speaker"] for t in got] == [2, 1]
    assert got[0]["text"].startswith("Я иногда") and got[1]["text"].startswith("Да. Я тоже")

def test_each_turn_knows_if_the_voice_is_high_or_low():
    import hear as h
    turns = h.hear_turns(_two_voices(), lang="ru", call="test-gender")
    assert [t["gender"] for t in turns] == ["m", "f"]     # aidar is a man, xenia a woman
    assert turns[0]["pitch"] < turns[1]["pitch"]

def test_pitch_of_a_pure_tone():
    import numpy as np
    from hear import pitch_hz
    t = np.arange(16000) / 16000
    assert abs(pitch_hz(0.3 * np.sin(2 * np.pi * 200 * t).astype(np.float32)) - 200) < 10

def test_a_high_man_and_a_woman_still_get_different_voices():
    from hear import voice_genders
    assert voice_genders({1: 255.0, 2: 182.0}) == {1: "f", 2: "m"}
    assert voice_genders({1: 120.0, 2: 230.0}) == {1: "m", 2: "f"}
    assert voice_genders({1: 120.0, 2: 125.0}) == {1: "m", 2: "m"}

def test_streamed_turns_arrive_piece_by_piece_and_add_up():
    import hear as h
    parts = list(h.hear_turns_stream(_two_voices(), lang="ru", call="test-stream"))
    assert parts, "at least one piece of turns"
    flat = [t for p in parts for t in p]
    assert [t["speaker"] for t in flat] == [1, 2]

def test_a_single_speaker_keeps_the_chosen_voice():
    from hear import voice_genders
    assert voice_genders({1: 182.0}) == {}

def test_a_slice_of_a_take_can_be_heard_alone():
    import hear as h
    blob = _two_voices()                       # man first (~6 s), then a woman
    first = [t for p in h.hear_turns_stream(blob, lang="ru", call="test-slice", end_s=5.5) for t in p]
    assert first and "столик" in " ".join(t["text"] for t in first)
    assert "окна" not in " ".join(t["text"] for t in first)

def _fixture(name):
    import wave
    import numpy as np
    from pathlib import Path
    f = Path(__file__).parent / "fixtures" / name
    if not f.exists():
        import pytest
        pytest.skip("needs a private recording that is not published")
    with wave.open(str(f)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768

def test_voice_gender_from_real_voices_even_a_high_mans():
    from hear import gender_score
    assert gender_score(_fixture("woman-en.wav")) > 0          # a woman (TikTok clip)
    assert gender_score(_fixture("man-high-en.wav")) < 0       # a man speaking at ~190 Hz
    assert gender_score(_fixture("man2-en.wav")) < 0

def test_voice_gender_from_synthetic_russian_voices():
    import io, wave
    import numpy as np
    from hear import gender_score
    def pcm(t, v):
        with wave.open(io.BytesIO(speak(t, voice=v))) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            r = w.getframerate()
        return x[::r // 16000] if r % 16000 == 0 else np.interp(np.arange(0, len(x), r / 16000), np.arange(len(x)), x).astype(np.float32)
    text = "Добрый день. Я хотел бы заказать столик на двоих сегодня вечером, примерно на восемь часов."
    assert gender_score(pcm(text, "aidar")) < 0 and gender_score(pcm(text, "xenia")) > 0
