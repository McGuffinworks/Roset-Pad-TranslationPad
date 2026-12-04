from translator import translate

def test_fast_english_to_russian_gives_cyrillic():
    out = translate("Good morning, my friend.", direction="en-ru", quality="fast")
    assert any("а" <= c.lower() <= "я" for c in out.text)

def test_fast_russian_to_english():
    out = translate("Спасибо большое.", direction="ru-en", quality="fast")
    assert "thank" in out.text.lower()

def test_fast_english_to_vietnamese_has_vietnamese_diacritics():
    out = translate("Thank you very much.", direction="en-vi", quality="fast")
    assert any(c in "ăâđêôơưạảấầẩậắằẳặẹẻẽếềểệỉịọỏốồổộớờởợụủứừửựỳỵỷỹ" for c in out.text.lower())

def test_fast_vietnamese_to_english():
    out = translate("Cảm ơn bạn rất nhiều.", direction="vi-en", quality="fast")
    assert "thank" in out.text.lower()
