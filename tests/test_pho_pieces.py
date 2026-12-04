from hear import giga_longform_segments, giga_needs_longform, pho_is_loop, pho_piece_bounds, pho_trim_loop


def test_a_long_vietnamese_clip_is_cut_under_thirty_seconds():
    rate = 16000
    bounds = pho_piece_bounds(rate * 45, rate)
    assert bounds == [(0, rate * 15), (rate * 15, rate * 30), (rate * 30, rate * 45)]
    assert all(b - a <= rate * 30 for a, b in bounds)


def test_giga_longform_uses_the_e2e_head():
    class Seg:
        def __init__(self, text):
            self.text = text
    class Result:
        def __iter__(self):
            return iter([Seg("привет")])
    assert [s.text for s in giga_longform_segments({"e2e": Result(), "raw": Result()})] == ["привет"]


def test_giga_uses_longform_only_past_the_short_limit():
    assert giga_needs_longform(20) is False
    assert giga_needs_longform(25) is False
    assert giga_needs_longform(31) is True


def test_a_phrase_said_back_to_back_is_cut_after_one_copy():
    raw = "xin chào quốc gia tiếp tục hoàn tất quốc gia tiếp tục hoàn tất quốc gia tiếp tục"
    assert pho_trim_loop(raw) == "xin chào quốc gia tiếp tục hoàn tất"
    line = " ".join(["đây là con nghe thấy nhiều biết không"] * 3)
    assert pho_trim_loop(line) == "đây là con nghe thấy nhiều biết không"


def test_a_repeated_phrase_is_a_loop_and_a_sentence_is_not():
    loop = " ".join(["thời buổi thử thách"] * 8)
    sentence = "đối với phần định hướng ôn tập của phần sử dụng ngôn ngữ thì theo đại học quốc gia mình vẫn sẽ có ba phần"
    assert pho_trim_loop(loop) == "thời buổi thử thách"
    assert pho_is_loop(sentence) is False
    assert pho_is_loop("xin chào") is False


def test_a_short_clip_is_one_piece_and_silence_has_none():
    assert pho_piece_bounds(16000 * 8) == [(0, 16000 * 8)]
    assert pho_piece_bounds(0) == []
