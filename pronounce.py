"""How a foreign word sounds, spelled the way the reader's own language spells sounds (Cyrillic for Russian).
espeak (inside Piper) gives the sounds, a fixed table spells them. No model guesses.
espeak runs in a child process: its voice setting is global, and Piper voices use it in the server."""
import json
import subprocess
import sys
import unicodedata

ESPEAK = {"en": "en-us", "es": "es", "it": "it", "fr": "fr", "ca": "ca", "de": "de",
          "nl": "nl", "sv": "sv", "no": "nb", "da": "da", "ru": "ru", "vi": "vi", "hy": "hy", "uk": "uk"}
_CHILD = """
import json, sys
from piper.phonemize_espeak import EspeakPhonemizer
voice, items = json.load(sys.stdin)
e = EspeakPhonemizer()
print(json.dumps(["".join(sum(e.phonemize(voice, t), [])) for t in items]))
"""
# longest first; "ˈ" (main stress) is handled apart
_IPA = {
    "tʃ": "ч", "dʒ": "дж", "ts": "ц", "juː": "ю", "ju": "ю", "jʊ": "ю", "ja": "я", "jɛ": "е", "je": "е", "jɑ": "я", "jɔ": "ё", "jo": "ё",
    "eɪ": "эй", "aɪ": "ай", "aʊ": "ау", "ɔɪ": "ой", "oʊ": "оу", "ɚ": "эр", "ɜː": "эр", "ɝ": "эр", "ɜ": "а",
    "ɪ": "и", "i": "и", "ᵻ": "и", "ɛ": "э", "e": "э", "æ": "э", "ə": "э", "ɐ": "а", "a": "а", "ɑ": "а", "ʌ": "а", "ɒ": "о",
    "ɔ": "о", "o": "о", "ʊ": "у", "u": "у", "y": "ю", "ʏ": "ю", "ø": "ё", "œ": "ё", "ɥ": "ю", "j": "й", "w": "у",
    "b": "б", "β": "в", "v": "в", "ʋ": "в", "ɡ": "г", "g": "г", "ɣ": "г", "d": "д", "ð": "з", "z": "з", "ʒ": "ж", "k": "к", "l": "л",
    "ɫ": "л", "ʎ": "ль", "m": "м", "n": "н", "ɲ": "нь", "ŋ": "нг", "p": "п", "ɹ": "р", "r": "р", "ɾ": "р", "ʁ": "р", "ʀ": "р", "s": "с", "θ": "с",
    "ɓ": "б", "ɗ": "д", "ʈ": "т", "ɤ": "э", "ɯ": "ы", "t": "т", "f": "ф", "h": "х", "x": "х", "χ": "х", "\u00e7": "хь", "ʃ": "ш", "ɕ": "щ", "̃": "н", " ": " ",
}
_VOWELS = set("аэиоуюяёеыіїє")
# Ukrainian readers: same sounds, Ukrainian letters
_UK = {"ɪ": "и", "i": "і", "ᵻ": "и", "ɨ": "и", "ɛ": "е", "e": "е", "æ": "е", "ə": "е", "ɤ": "е", "eɪ": "ей", "ɚ": "ер", "ɜː": "ер", "ɝ": "ер",
       "je": "є", "jɛ": "є", "ji": "ї", "jo": "йо", "jɔ": "йо", "ø": "ьо", "œ": "ьо", "ɡ": "ґ", "g": "ґ", "h": "г", "ɣ": "г", "ɦ": "г"}


def cyrillic(ipa, lang="en", reader="ru"):
    table = {**_IPA, "ɨ": "ы", "ʂ": "ш", "ʐ": "ж", "ɭ": "л", "ɦ": "г", **(_UK if reader == "uk" else {})}
    ipa = unicodedata.normalize("NFD", ipa).replace("c\u0327", "\u00e7").replace("jˈ", "ˈj")
    ipa = ipa.replace("ŋɡ", "ŋ").replace("ŋk", "нk")
    if lang == "hy":
        ipa = ipa.replace("ʁ", "ɣ").replace("ʀ", "ɣ")          # ղ
    if lang == "hy":
        ipa = ipa.replace("ʀ", "ɣ")
    if lang == "ru":
        ipa = ipa.replace("y", "ɨ")          # espeak writes ы as y
    if lang == "en":
        ipa = ipa.replace("ɾ", "t")          # American "water": the t a learner looks for
    out, stress, i = "", False, 0
    while i < len(ipa):
        if ipa[i] == "ˈ":
            stress, i = True, i + 1
            continue
        for n in (3, 2, 1):
            if ipa[i:i + n] in table:
                t = table[ipa[i:i + n]]
                if t[0] in "юяёеє" and ipa[i] == "j" and out and out[-1] in "бвгджзклмнпрстфхцчш":
                    t = "ь" + t              # few = фью
                if stress and any(c in _VOWELS for c in t):
                    k = next(k for k, c in enumerate(t) if c in _VOWELS)
                    t, stress = t[:k + 1] + "́" + t[k + 1:], False
                out += t
                i += n
                break
        else:
            out += ipa[i] if ipa[i] == "н" else ""
            i += 1
    while "рр" in out:
        out = out.replace("рр", "р")
    for a, b in (("ьа", "я"), ("ьу", "ю"), ("ье", "є"), ("ьі", "і")) if reader == "uk" else (("ьа", "я"), ("ьо", "ё"), ("ьу", "ю"), ("ьэ", "е"), ("ьи", "и")):
        out = out.replace(a, b)
    out = " ".join(out.split())
    if sum(c in _VOWELS for c in out) == 1:
        out = out.replace("́", "")      # one vowel needs no stress mark
    return out


# Latin-alphabet readers: shared spellings, then what each language writes differently. CAPITALS = stressed vowel.
_LATIN = {
    "tʃ": "ch", "dʒ": "dj", "ts": "ts", "eɪ": "ei", "aɪ": "ai", "aʊ": "au", "ɔɪ": "oi", "oʊ": "ou", "ɚ": "er", "ɜː": "er", "ɝ": "er", "ɜ": "a",
    "ɪ": "i", "i": "i", "ᵻ": "i", "ɛ": "e", "e": "e", "æ": "a", "ə": "e", "ɐ": "a", "a": "a", "ɑ": "a", "ʌ": "a", "ɒ": "o", "ɔ": "o",
    "o": "o", "ʊ": "u", "u": "u", "y": "u", "ʏ": "u", "ɨ": "i", "ø": "e", "œ": "e", "ɥ": "u", "j": "i", "w": "u", "ɤ": "e", "ɯ": "u",
    "b": "b", "ɓ": "b", "β": "b", "v": "v", "ʋ": "v", "ɡ": "g", "g": "g", "ɣ": "g", "d": "d", "ɗ": "d", "ɖ": "d", "ð": "d", "z": "z", "ʐ": "j",
    "ʒ": "j", "k": "k", "l": "l", "ɭ": "l", "ɫ": "l", "ʎ": "li", "m": "m", "n": "n", "ɲ": "ni", "ŋ": "ng", "p": "p", "ɹ": "r", "r": "r",
    "ɾ": "r", "ʁ": "r", "ʀ": "r", "s": "s", "θ": "th", "t": "t", "ʈ": "t", "f": "f", "h": "h", "x": "h", "χ": "h", "\u00e7": "h", "ʃ": "sh", "ʂ": "sh",
    "ɕ": "sh", "\u0303": "n", " ": " ",
}
_READER = {
    "en": {"i": "ee", "u": "oo", "j": "y", "w": "w", "dʒ": "j", "ʒ": "zh", "ʐ": "zh", "x": "kh", "χ": "kh", "ɲ": "ny", "ʎ": "ly", "eɪ": "ay",
           "oʊ": "oh", "aʊ": "ow", "aɪ": "eye", "ɔɪ": "oy", "ə": "uh", "ʌ": "uh", "ɑ": "ah", "ð": "th", "y": "ew", "ø": "ur", "œ": "ur"},
    "es": {"ʃ": "sh", "x": "j", "χ": "j", "h": "j", "\u00e7": "j", "ɲ": "ñ", "ʎ": "ll", "θ": "z", "z": "s", "dʒ": "y", "ʒ": "y", "j": "i"},
    "ca": {"ʃ": "x", "tʃ": "tx", "dʒ": "tj", "ɲ": "ny", "ʎ": "ll", "x": "kh", "h": "h"},
    "it": {"tʃ": "ci", "dʒ": "gi", "ʃ": "sci", "ɲ": "gn", "ʎ": "gli"},
    "fr": {"ʃ": "ch", "tʃ": "tch", "u": "ou", "ʊ": "ou", "w": "ou", "ɲ": "gn", "ø": "eu", "œ": "eu", "ə": "e", "y": "u", "e": "é", "ɛ": "è", "θ": "s", "ð": "z"},
    "de": {"ʃ": "sch", "tʃ": "tsch", "dʒ": "dsch", "j": "j", "v": "w", "w": "u", "x": "ch", "χ": "ch", "\u00e7": "ch", "y": "ü", "ʏ": "ü",
           "ø": "ö", "œ": "ö", "æ": "ä", "ʒ": "sch", "z": "s", "θ": "s", "ð": "s", "ɲ": "nj", "ʎ": "lj", "eɪ": "ej"},
    "nl": {"ʃ": "sj", "tʃ": "tsj", "dʒ": "dzj", "u": "oe", "ʊ": "oe", "j": "j", "x": "ch", "χ": "ch", "ø": "eu", "œ": "u", "ɲ": "nj", "ʎ": "lj", "ʒ": "zj"},
    "sv": {"ʃ": "sj", "tʃ": "tj", "j": "j", "y": "y", "ø": "ö", "œ": "ö", "æ": "ä", "z": "s", "ɲ": "nj", "ʎ": "lj", "ʒ": "sj", "o": "å"},
    "no": {"ʃ": "sj", "tʃ": "tsj", "j": "j", "y": "y", "ø": "ø", "œ": "ø", "z": "s", "ɲ": "nj", "ʎ": "lj", "ʒ": "sj", "o": "å"},
    "da": {"ʃ": "sj", "tʃ": "tj", "j": "j", "y": "y", "ø": "ø", "œ": "ø", "z": "s", "ɲ": "nj", "ʎ": "lj", "ʒ": "sj", "o": "å"},
    "vi": {"ʃ": "s", "tʃ": "ch", "dʒ": "gi", "ɲ": "nh", "d": "đ", "ɗ": "đ", "f": "ph", "z": "d", "x": "kh", "ʒ": "gi"},
}


# Armenian readers: Armenian letters, with the Armenian stress mark.
_ARMENIAN = {
    "tʃ": "չ", "dʒ": "ջ", "ts": "ց", "dz": "ձ", "eɪ": "էյ", "aɪ": "այ", "aʊ": "աու", "ɔɪ": "օյ", "oʊ": "օու", "ɚ": "ըր", "ɜː": "ըր",
    "ɝ": "ըր", "ɜ": "ա", "ɪ": "ի", "i": "ի", "ᵻ": "ի", "ɨ": "ը", "ɛ": "է", "e": "է", "æ": "է", "ə": "ը", "ɐ": "ա", "a": "ա", "ɑ": "ա",
    "ʌ": "ա", "ɒ": "օ", "ɔ": "օ", "o": "օ", "ʊ": "ու", "u": "ու", "y": "յու", "ʏ": "յու", "ø": "յօ", "œ": "յօ", "ɥ": "յու", "ɤ": "ը",
    "ɯ": "ը", "j": "յ", "w": "ու", "b": "բ", "ɓ": "բ", "β": "վ", "v": "վ", "ʋ": "վ", "ɡ": "գ", "g": "գ", "ɣ": "ղ", "d": "դ", "ɗ": "դ",
    "ɖ": "դ", "ð": "զ", "z": "զ", "ʐ": "ժ", "ʒ": "ժ", "k": "կ", "l": "լ", "ɭ": "լ", "ɫ": "լ", "ʎ": "լյ", "m": "մ", "n": "ն", "ɲ": "նյ",
    "ŋ": "նգ", "p": "պ", "ɹ": "ր", "r": "ռ", "ɾ": "ր", "ʁ": "ղ", "s": "ս", "θ": "ս", "t": "տ", "ʈ": "տ", "f": "ֆ", "h": "հ", "x": "խ",
    "χ": "խ", "\u00e7": "խ", "ʃ": "շ", "ʂ": "շ", "ɕ": "շ", "\u0303": "ն", " ": " ",
}


def latin(ipa, reader="en", lang=""):
    ipa = unicodedata.normalize("NFD", ipa).replace("c\u0327", "\u00e7").replace("jˈ", "ˈj").replace("ŋɡ", "ŋ").replace("ŋk", "nk")
    if lang == "en":
        ipa = ipa.replace("ɾ", "t")
    if lang == "ru":
        ipa = ipa.replace("y", "ɨ")          # espeak writes ы as y
    table = _ARMENIAN if reader == "hy" else {**_LATIN, **_READER.get(reader, {})}
    if lang == "hy" and reader != "hy":
        table = {**table, "ɣ": "gh", "ʁ": "gh", "ʀ": "gh", "χ": "kh"}
    out, stress, i = "", False, 0
    while i < len(ipa):
        if ipa[i] == "ˈ":
            stress, i = True, i + 1
            continue
        for n in (2, 1):
            t = table.get(ipa[i:i + n])
            if t:
                if stress and ipa[i] in "ɪiᵻɛeæəɐaɑʌɒɔoʊuyʏɨøœɤɯɜɚɝ":
                    t, stress = (t + "՛" if reader == "hy" else t.upper()), False
                out += t
                i += n
                break
        else:
            i += 1                           # length and tone marks, soft signs
    out = " ".join(out.replace("rr", "r").split())
    for hard, e in (("gi", "ghi"), ("ge", "ghe")) if reader == "it" else ():
        if "ɡ" in ipa and "dʒ" not in ipa:
            out = out.replace(hard, e)
    for hard, e in (("gi", "gui"), ("ge", "gue"), ("gé", "gué"), ("gè", "guè")) if reader in ("es", "fr", "ca") else ():
        out = out.replace(hard, e)
    return out                               # capitals stay, also in one-syllable words: they mark the stress


def sounds(items, lang, reader="ru"):
    """How to say each word or phrase, spelled for this reader."""
    if not items or lang not in ESPEAK:
        return ["" for _ in items]
    r = subprocess.run([sys.executable, "-c", _CHILD], input=json.dumps([ESPEAK[lang], list(items)]),
                       capture_output=True, text=True, timeout=20)
    if r.returncode:
        return ["" for _ in items]
    ipas = json.loads(r.stdout.strip().splitlines()[-1])
    return [cyrillic(p, lang, reader) if reader in ("ru", "uk") else latin(p, reader, lang) for p in ipas]
