from translator import gloss

def test_fast_gloss_has_every_word_with_exact_latin_spelling():
    rows = gloss("Я люблю чай.", lang="ru", quality="fast")
    assert [r[0] for r in rows] == ["Я", "люблю", "чай"]
    assert [r[2] for r in rows] == ["ya", "lyublyu", "chay"]
    assert "tea" in rows[2][1].lower()

def test_fast_gloss_is_quick_and_complete_on_long_text():
    import time
    text = "Женщины понятия не имеют, какой кошмар их ждет. Парни, ничего хорошего не будет для современных женщин."
    t = time.time()
    rows = gloss(text, lang="ru", quality="fast")
    assert len(rows) == len(text.replace(",", " ").replace(".", " ").split())
    assert all(r[1] and r[2].isascii() for r in rows)
    assert time.time() - t < 5

def test_vietnamese_gloss_has_every_word_and_how_to_say_it():
    rows = gloss("Cảm ơn bạn", lang="vi", quality="fast")
    assert [r[0] for r in rows] == ["Cảm", "ơn", "bạn"] and all(r[2] for r in rows)
