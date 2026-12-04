"""Turn seam: Turns().key(name, down) -> list of actions. Pure logic, no I/O."""

MODES = {"Ctrl+1": "table", "Ctrl+2": "solo", "Ctrl+3": "live", "Ctrl+4": "text", "Ctrl+5": "listen"}
DIR = {"en": "en-ru", "ru": "ru-en"}


class Turns:
    TAP_S = 0.35

    def __init__(self, swap=False, latch=False):
        self.latch = latch     # a quick tap keeps recording hands-free; the next tap stops it
        self.latched = False
        self.down_at = {}
        self.ignore_up = set()
        self.swap = swap   # across the table: who sits on which side (halves and Shift keys swap together)
        self.mode = "table"
        self.turn = "yours"
        self.held = set()
        self.recording = None  # language being recorded
        self.conflict = False

    @property
    def speaks(self):
        return self.mode not in ("text", "listen")   # listen: only shows what it hears

    def _lang_for(self, key):
        if self.mode == "table":
            sides = {"ShiftLeft": "ru", "ShiftRight": "en"} if self.swap else {"ShiftLeft": "en", "ShiftRight": "ru"}
            return sides.get(key)
        if self.mode in ("solo", "text") and key == "ShiftRight":
            return "en" if self.turn == "yours" else "ru"
        return None

    def key(self, name, down, at=0.0):
        if down and name in MODES:
            self.mode = MODES[name]
            return [("mode", self.mode)]
        if down and name == "Tab" and self.mode == "solo":
            self.turn = "theirs" if self.turn == "yours" else "yours"
            return [("turn", self.turn)]
        lang = self._lang_for(name)
        if lang is None:
            return []
        if down and self.latched and self.recording:
            self.latched = False
            self.ignore_up.add(name)
            lang, self.recording = self.recording, None
            return [("translate", DIR[lang])]
        if not down and name in self.ignore_up:
            self.ignore_up.discard(name)
            return []
        if down:
            self.down_at[name] = at
            self.held.add(name)
            if len(self.held) > 1:
                self.conflict, self.recording = True, None
                return [("cancel",)]
            self.recording = lang
            return [("record", lang)]
        self.held.discard(name)
        if self.latch and not self.conflict and at - self.down_at.get(name, at) < self.TAP_S:
            self.latched = True
            return []
        if self.conflict:
            if not self.held:
                self.conflict = False
            return []
        lang, self.recording = self.recording, None
        return [("translate", DIR[lang])] if lang else []
