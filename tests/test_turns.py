from turns import Turns

def test_across_table_left_shift_records_english_then_translates_on_release():
    t = Turns()
    assert t.key("ShiftLeft", down=True) == [("record", "en")]
    assert t.key("ShiftLeft", down=False) == [("translate", "en-ru")]

def test_across_table_right_shift_is_the_russian_speaker():
    t = Turns()
    assert t.key("ShiftRight", down=True) == [("record", "ru")]
    assert t.key("ShiftRight", down=False) == [("translate", "ru-en")]

def test_both_keys_held_is_a_conflict_and_cancels():
    t = Turns()
    t.key("ShiftLeft", down=True)
    assert t.key("ShiftRight", down=True) == [("cancel",)]
    assert t.key("ShiftLeft", down=False) == []
    assert t.key("ShiftRight", down=False) == []

def test_solo_mode_tab_flips_turn_and_right_shift_records_whose_turn_it_is():
    t = Turns()
    t.key("Ctrl+2", down=True)
    assert t.key("ShiftRight", down=True) == [("record", "en")]
    t.key("ShiftRight", down=False)
    assert t.key("Tab", down=True) == [("turn", "theirs")]
    assert t.key("ShiftRight", down=True) == [("record", "ru")]

def test_text_only_mode_never_speaks():
    t = Turns()
    t.key("Ctrl+4", down=True)
    assert t.speaks is False

def test_swapped_sides_swap_the_shift_keys_too():
    t = Turns(swap=True)
    assert t.key("ShiftLeft", down=True) == [("record", "ru")]
    t.key("ShiftLeft", down=False)
    assert t.key("ShiftRight", down=True) == [("record", "en")]

def test_listen_mode_never_speaks_and_ignores_talk_keys():
    t = Turns()
    t.key("Ctrl+5", down=True)
    assert t.mode == "listen" and t.speaks is False
    assert t.key("ShiftLeft", down=True) == []

def test_a_quick_tap_latches_recording_and_the_next_tap_stops_it():
    t = Turns(latch=True)
    assert t.key("ShiftLeft", down=True, at=0.0) == [("record", "en")]
    assert t.key("ShiftLeft", down=False, at=0.1) == []                  # tap: keeps recording hands-free
    assert t.key("ShiftLeft", down=True, at=30.0) == [("translate", "en-ru")]
    assert t.key("ShiftLeft", down=False, at=30.1) == []

def test_holding_still_works_with_latch_on():
    t = Turns(latch=True)
    t.key("ShiftLeft", down=True, at=0.0)
    assert t.key("ShiftLeft", down=False, at=5.0) == [("translate", "en-ru")]
