"""YouTube channel stings are not conversation."""
from hear import is_channel_bumper


def test_the_subscribe_bumper_and_its_mishearing_are_dropped():
    assert is_channel_bumper("Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn")
    assert is_channel_bumper("Hãy subscribe cho kênh Gatine.")


def test_a_normal_vietnamese_line_is_kept():
    assert not is_channel_bumper("Xin chào. Hôm nay chúng ta nói về món phở.")


def test_the_end_card_is_removed_and_the_sentence_after_it_stays():
    from hear import without_bumper
    kept = without_bumper("Cảm ơn các bạn đã theo dõi và hẹn gặp lại. Mình làm lâu một nước")
    assert "theo dõi" not in kept.lower()
    assert "Mình làm lâu" in kept
