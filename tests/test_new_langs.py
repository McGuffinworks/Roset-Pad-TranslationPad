"""German, Dutch, Swedish, Norwegian, Danish are on the pad. No model is loaded."""


def test_a_plain_line_is_not_told_to_add_insults():
    from translator import smart_brief
    prompt = smart_brief("this is a test", "de-en", "neutral", previous="Hello, this is a test for a live call")
    assert "insult" not in prompt
    assert "live call" not in prompt          # the previous line is never sent: Hy-MT translated it
    assert prompt.endswith("this is a test")

def test_translation_names_the_five_languages():
    from translator import LANG
    assert LANG["de"] == "German"
    assert LANG["nl"] == "Dutch"
    assert LANG["sv"] == "Swedish"
    assert LANG["no"] == "Norwegian"
    assert LANG["da"] == "Danish"


def test_whisper_hears_them_and_parakeet_does_not():
    from hear import LANGS, PARAKEET_LANGS
    assert {"de", "nl", "sv", "no", "da"} <= LANGS
    assert not ({"de", "nl", "sv", "no", "da"} & PARAKEET_LANGS)


def test_german_and_dutch_use_xtts_and_nordic_uses_piper():
    from voice import voices_for
    assert "ana-de" in voices_for("de") and "ana-nl" in voices_for("nl")
    assert voices_for("sv")[:2] == ["lisa", "nst"]
    assert voices_for("da")[0] == "dansk"
    assert voices_for("no")[0] == "norsk"
    assert not any(v.endswith("-sv") or v.endswith("-da") or v.endswith("-no") for v in voices_for("sv") + voices_for("da") + voices_for("no"))
