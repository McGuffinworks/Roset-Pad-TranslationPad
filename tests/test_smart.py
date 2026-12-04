import pytest
from translator import translate, gloss

pytestmark = pytest.mark.smart  # needs LM Studio with gemma-4-e4b-it

def test_smart_polite_uses_vy_and_casual_never_does():
    polite = translate("How are you?", "en-ru", quality="smart", tone="polite").text.lower()
    casual = translate("How are you?", "en-ru", quality="smart", tone="casual").text.lower()
    import re
    assert re.search(r"\bвы|\bвас|\bвам", polite)
    assert not re.search(r"\bвы\b|\bвас\b|\bвам\b", casual)

def test_smart_gloss_has_a_literal_and_transliteration_per_russian_word():
    g = gloss("Я люблю чай.", lang="ru", quality="smart")
    assert len(g) == 3
    for word, literal, translit in g:
        assert any("а" <= c.lower() <= "я" for c in word)
        assert literal and translit.isascii()

def test_smart_translation_alone_is_quick():
    import time
    t = time.time()
    out = translate("I love tea.", "en-ru", quality="smart")
    assert any("а" <= c <= "я" for c in out.text.lower()) and time.time() - t < 15
