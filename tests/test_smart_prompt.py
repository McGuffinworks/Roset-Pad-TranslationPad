"""What Smart tells Gemma. No model: the prompt is the seam."""
from translator import smart_brief


def test_smart_brief_names_a_woman_and_gives_the_model_nothing_else_to_translate():
    brief = smart_brief(
        "I am tired", "en-ru", "casual", previous="We walked all day", speaker="f")
    assert "I am tired" in brief
    assert "We walked all day" not in brief
    assert "woman" in brief.lower()
    assert "устал" not in brief


def test_smart_brief_asks_for_the_meaning_not_a_word_by_word_line():
    brief = smart_brief("mày ăn rác", "vi-en", "casual")
    assert "word by word" in brief
    assert "slang" in brief
    assert "mày ăn rác" in brief


def test_smart_brief_names_a_man_and_skips_a_blank_previous_line():
    brief = smart_brief("I am tired", "en-ru", "neutral", speaker="m")
    assert "man" in brief.lower()
    assert "устал" not in brief
    assert "situation so far" not in brief


def test_frank_keeps_the_force_and_does_not_invent():
    brief = smart_brief("mày làm quá", "vi-en", "frank")
    assert "Do not soften" in brief
    assert "insult as an insult" in brief
    assert "hedge as a hedge" in brief


def test_vietnamese_slang_is_an_insult_not_a_story():
    brief = smart_brief("mẹ mày", "vi-en", "casual", previous="Chúng nó đang chơi")
    assert "insult" in brief
    assert "Do not invent facts" in brief
    assert "full meaning" in brief
    assert "top lane" in brief
    assert "Chúng nó đang chơi" in brief
