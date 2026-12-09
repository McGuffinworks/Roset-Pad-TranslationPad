"""Translation seam: translate(text, direction, quality, tone) -> Translation."""
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

MODELS = Path(__file__).parent / "models" / "ct2"
FAST = {d: f"opus-mt-{d}" for d in ("en-ru", "ru-en", "en-vi", "vi-en")}


@dataclass
class Translation:
    text: str
    gloss: list = field(default_factory=list)  # [(word, literal, translit)], empty for fast


def _has_fast(direction):
    """The small optional models. Without them everything goes to the translation server."""
    return direction in FAST and (MODELS / FAST[direction]).is_dir()


@lru_cache(maxsize=None)
def _fast(direction):
    import ctranslate2
    from transformers import AutoTokenizer
    name = FAST[direction]
    return (ctranslate2.Translator(str(MODELS / name), device="cpu", inter_threads=1, intra_threads=4),
            AutoTokenizer.from_pretrained(f"Helsinki-NLP/{name}"))


def unload():
    """Clear cached Opus-MT models from RAM."""
    import gc
    _fast.cache_clear()
    _nllb_model.cache_clear()
    gc.collect()


LMSTUDIO = os.environ.get("TPAD_TRANSLATE_URL", "http://127.0.0.1:1234/v1/chat/completions")
# Hy-MT3 1.8B Q8 in LM Studio. Q4 was hy-mt3-1.8b. Gemma was gemma-4-e4b-it.
SMART_MODEL = "hy-mt3-1.8b-q8"
TONES = {
    "polite": "polite and formal (use вы)",
    "casual": "casual and friendly (use ты)",
    "neutral": "neutral",
    "aggressive": "rude and aggressive (use ты)",
    "mischievous": "playful and mischievous",
    "flirty": "flirty and charming",
    "frank": "frank. Say what the speaker meant, with the same force. Do not soften, do not polish, and do not add a threat or a fact. Keep a hedge as a hedge and an insult as an insult.",
}
LANG = {"en": "English", "ru": "Russian", "vi": "Vietnamese",
        "it": "Italian", "fr": "French", "es": "Spanish", "ca": "Catalan",
        "de": "German", "nl": "Dutch", "sv": "Swedish", "no": "Norwegian", "da": "Danish", "hy": "Armenian", "uk": "Ukrainian"}


# Armenian goes through NLLB 1.3B (CPU, ~0.5 s a line). Hy-MT called Armenian "tear language" (2026-12-03).
NLLB = MODELS / "nllb-200-distilled-1.3B"
NLLB_CODE = {"en": "eng_Latn", "ru": "rus_Cyrl", "vi": "vie_Latn", "it": "ita_Latn", "fr": "fra_Latn", "es": "spa_Latn",
             "ca": "cat_Latn", "de": "deu_Latn", "nl": "nld_Latn", "sv": "swe_Latn", "no": "nob_Latn", "da": "dan_Latn",
             "hy": "hye_Armn", "uk": "ukr_Cyrl"}


@lru_cache(maxsize=1)
def _nllb_model():
    import ctranslate2
    return ctranslate2.Translator(str(NLLB), device="cpu", inter_threads=1, intra_threads=4)


@lru_cache(maxsize=None)
def _nllb_tok(lang):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang=NLLB_CODE[lang], local_files_only=True)


def nllb(texts, src, dst):
    tok = _nllb_tok(src)
    batch = [tok.convert_ids_to_tokens(tok.encode(t)) for t in texts]
    res = _nllb_model().translate_batch(batch, target_prefix=[[NLLB_CODE[dst]]] * len(batch), beam_size=4,
                                        repetition_penalty=1.1, max_decoding_length=256)
    out = [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True).strip() for r in res]
    if dst == "hy":                       # Armenian full stop, and one letter for "and"
        out = [(o[:-1] + "։" if o.endswith((":", ".")) else o).replace("եւ", "և") for o in out]
    return out


def _nllb_text(text, src, dst):
    """NLLB knows one sentence at a time."""
    import re
    text = text.strip().strip("«»\"“”").strip()      # Whisper sometimes quotes a whole line
    parts = [p.strip() for p in re.split(r"(?<=[.!?…։])\s+|(?<=[ա-և]:)\s+", text.strip()) if p.strip()]
    return " ".join(nllb(parts, src, dst)) if parts else ""


def _ask(prompt, max_tokens, reasoning="none"):
    import json
    import urllib.request
    payload = {
        "model": SMART_MODEL, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    # Hy-MT3 card: temperature 0.7, top_p 0.6, top_k 20, repetition penalty 1.05.
    # It is not a reasoning model, so reasoning_effort is Gemma-only.
    if SMART_MODEL.startswith("hy-mt"):
        payload.update(temperature=0.7, top_p=0.6, top_k=20, repeat_penalty=1.05)
    else:
        payload.update(temperature=0.2, reasoning_effort=reasoning)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(LMSTUDIO, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def smart_brief(text, direction, tone, previous="", speaker=""):
    """What Smart tells Gemma. previous is the line before this one (continuity only).
    speaker is "f" or "m" so Russian agreement follows the person, not the default man."""
    src, dst = (LANG[x] for x in direction.split("-"))
    if not direction.startswith("vi"):
        # Hy-MT3 1.8B translates long instructions instead of the line ("Она устала", 2026-12-03). Keep this to one
        # sentence: no example words, no previous line. Gender only when the speaker talks about themselves.
        import re
        me = re.search(r"\b(I|I'm|I’m|I've|I’ve|I'd|I’d|I'll|I’ll|me|my|myself)\b", text) or not direction.startswith("en")
        who = {"f": ", spoken by a woman,", "m": ", spoken by a man,"}.get(speaker or "", "") if me else ""
        how = {"neutral": "", "frank": " Keep the same force; do not soften it."}.get(tone, f" Tone: {TONES[tone]}.")
        return f"Translate the following segment{who} into {dst}, without additional explanation.{how}\n\n{text}"
    who = {"f": "The speaker is a woman.", "m": "The speaker is a man."}.get(speaker or "", "")
    prev = (
        "The previous line is context only. Do not translate it and do not add it to the answer:\n"
        f"{previous}\n" if previous else "")
    extra = f"{who}\n" if who else ""
    slang = ""
    if direction.startswith("vi"):
        slang = (
            " Vietnamese slang is rough talk, not a dictionary."
            " Mày and tao are you and I."
            " A curse such as mẹ mày or đụ má is an insult, not a fact about someone's mother."
            " Game words stay game words: farm, a kill, top lane."
            " Work through the slang and the situation, then give the full meaning in natural speech."
            " Do not stop at a short gloss. Do not invent facts that were not said.\n")
    force = ""
    if tone in ("frank", "aggressive"):
        force = " Keep an insult as an insult. Do not soften it and do not add one.\n"
    return (
        f"Translate this {src} line into natural {dst}. Tone: {TONES[tone]}."
        " Translate only the line. Do not add a fact, a joke, or a word that is not in it.\n"
        f"{force}{slang}{extra}{prev}"
        "Reply with the translation only, nothing else.\n"
        f"Line: {text}")


def _smart(text, direction, tone, previous="", speaker=""):
    # Vietnamese needs the longer pass. English and Russian stay on the fast setting.
    reasoning = "low" if direction.startswith("vi") else "none"
    out = _ask(smart_brief(text, direction, tone, previous, speaker), 900, reasoning)
    return Translation(out.strip().strip('"'))


# Russian -> Latin, fixed table (BGN/PCGN-like, simplified): exact and instant, never depends on a model.
_RU = dict(zip("абвгдезийклмнопрстуфхцчшщъыьэюяё",
               ["a", "b", "v", "g", "d", "e", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f",
                "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya", "yo"]))
_RU["ж"] = "zh"


def translit(word, lang="ru"):
    if lang != "ru":
        return word                       # Vietnamese is already written in Latin letters
    out = []
    for i, c in enumerate(word):
        low = c.lower()
        if low == "е" and (i == 0 or word[i - 1].lower() in "аеёиоуыэюяъь"):
            t = "ye"                      # е at the start or after a vowel sounds "ye"
        else:
            t = _RU.get(low, c)
        out.append(t.capitalize() if c.isupper() and t else t)
    return "".join(out).lower() if word.islower() or len(word) == 1 else "".join(out)


def _words(text):
    import re
    text = re.sub("[՛՜՞]", "", text)          # Armenian writes ? and ! inside the word
    return re.findall(r"[\w'’-]+", text)


def gloss(text, lang="ru", quality="fast", reader="en"):
    """Word-by-word view for someone who reads `reader`: [(word, meaning in their language, how to say it)].
    A Russian reader gets the sounds in Cyrillic; Russian words get Latin letters.
    fast: every word, instant: spelling from a fixed table, meaning from the small translation model per word.
    smart: asks Gemma (nicer meanings, but slow and can skip words on long text)."""
    if quality == "fast" and _has_fast(f"{lang}-{reader}") and reader != "vi":   # Opus en-vi babbles on single words
        ws = _words(text)
        if not ws:
            return []
        model, tok = _fast(f"{lang}-{reader}")
        batch = [tok.convert_ids_to_tokens(tok.encode(w.lower())) for w in ws]
        res = model.translate_batch(batch, beam_size=2, max_decoding_length=12)
        meanings = [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True).strip(" .!?") for r in res]
        if (lang, reader) == ("en", "ru"):
            meanings = [_EN_RU.get(w.lower(), m) for w, m in zip(ws, meanings)]
        lower = lambda m: m[:1].lower() + m[1:] if m[1:2].islower() or len(m) == 1 else m   # "Waits" -> "waits", keep "I"
        return [(w, lower(m) if m != "I" else m or "?", s) for w, m, s in zip(ws, meanings, _say_it(ws, lang, reader))]
    return _gloss_smart(text, lang, reader)


# The small model guesses badly at English helper words on their own ("to" came back as "as of").
_EN_RU = {"a": "(артикль)", "an": "(артикль)", "the": "(артикль)", "to": "к, чтобы", "be": "быть", "been": "был", "is": "есть",
          "are": "есть", "am": "есть", "was": "был", "were": "были", "do": "делать", "does": "делает", "did": "(прошлое время)",
          "have": "иметь", "has": "имеет", "had": "имел", "will": "(будущее время)", "would": "бы", "of": "из, о", "in": "в",
          "on": "на", "at": "в, у", "for": "для", "with": "с", "it": "это", "i": "я", "that": "что, тот", "and": "и", "hit": "ударить"}


def _say_it(words, lang, reader):
    if lang == "ru" and reader == "en":
        return [translit(w, lang) for w in words]
    from pronounce import sounds
    return sounds(words, lang, reader)


# helper words NLLB gets wrong when they stand alone
_HY_WORDS = {
    ("en", "hy"): {"i": "ես", "a": "(հոդ)", "an": "(հոդ)", "the": "(հոդ)", "to": "դեպի", "want": "ուզել", "is": "է", "are": "են", "am": "եմ"},
    ("hy", "en"): {"ես": "I, you are", "եմ": "am", "է": "is", "են": "are", "և": "and"},
    ("hy", "ru"): {"ես": "я, ты есть", "եմ": "(я) есть", "է": "есть", "են": "(они) есть", "և": "и", "ուզում": "хотеть"},
}


@lru_cache(maxsize=20000)
def _word_meaning(word, lang, reader):
    if "hy" in (lang, reader):
        fixed = _HY_WORDS.get((lang, reader), {}).get(word.lower())
        if fixed:
            return fixed
        return nllb([word], lang, reader)[0].strip(" .!?։:\"")
    # one word per call: given a list, Hy-MT joins it back into a sentence
    out = _ask(f"Translate the following {LANG[lang]} word into {LANG[reader]}, without additional explanation.\n\n{word}", 16)
    return out.splitlines()[0].strip(" .!?\"") if out else ""


def _gloss_smart(text, lang="ru", reader="en"):
    from concurrent.futures import ThreadPoolExecutor
    ws = _words(text)
    with ThreadPoolExecutor(2) as pool:      # LM Studio takes 4 at once; leave room for translations
        meanings = list(pool.map(lambda w: _word_meaning("I" if lang == "en" and w == "I" else w.lower(), lang, reader), ws))
    return list(zip(ws, meanings, _say_it(ws, lang, reader)))


def translate(text, direction="en-ru", quality="fast", tone="neutral", previous="", speaker=""):
    if "hy" in direction.split("-"):
        if not NLLB.is_dir():
            raise RuntimeError("Armenian is not set up in this copy (see SETUP-WITH-AI.md).")
        return Translation(_nllb_text(text, *direction.split("-")))
    # Opus exists only for en↔ru and en↔vi. Every other pair is Smart (Hy-MT3).
    if quality == "smart" or not _has_fast(direction):
        return _smart(text, direction, tone, previous, speaker)
    model, tok = _fast(direction)
    src = tok.convert_ids_to_tokens(tok.encode(text))
    out = model.translate_batch([src], beam_size=4)[0].hypotheses[0]
    return Translation(tok.decode(tok.convert_tokens_to_ids(out), skip_special_tokens=True))
