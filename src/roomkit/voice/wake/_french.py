"""How a French text sounds, by rule.

A port of the French rules of piper-plus-g2p 0.5.4, the library RoomKit's Rust
detector reads a phrase with, so that both languages take the same decisions.
Copyright (c) ayousanz, MIT License (https://github.com/ayutaz/piper-plus).
"""

from __future__ import annotations

import re
import unicodedata
from itertools import zip_longest

_VOWELS = "aeiouyàâæéèêëîïôùûüœ"
_FRONT = "eiyéèêëîï"
_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_PRONOUNCED = "bcfjklqrvw"  # at the end of a word, unlike the others
_LETTERS = "a-zàâæéèêëîïôùûüœçñ"
# The vowels of "vin", "vent", "bon", and "lune": one private character each.
_IN, _AN, _ON, _Y = "", "", "", ""

# Tried in order at each letter: the first that matches gives the sounds.
_RULES = tuple(
    (
        re.compile(
            pattern.replace("V", _VOWELS)
            .replace("F", _FRONT)
            .replace("C", _CONSONANTS)
            .replace("P", _PRONOUNCED)
        ),
        sounds,
    )
    for pattern, sounds in (
        ("eau", "o"),
        ("ouille(?![V])", "uj"),
        ("aille(?![V])", "aj"),
        ("euille$", "œj"),
        ("eil$", "ɛj"),
        ("eille(?![V])", "ɛj"),
        ("[ae]i[nm](?![V])", _IN),
        ("oin(?![V])", "w" + _IN),
        ("ien(?![V])", "j" + _IN),
        ("(?<=s)tion(?![V])", "tj" + _ON),
        ("tion(?![V])", "sj" + _ON),
        ("ille(?![V])", "ij"),
        ("gn", "ɲ"),
        ("ph", "f"),
        ("th", "t"),
        ("ch", "ʃ"),
        ("qu", "k"),
        ("gu(?=[F])", "ɡ"),
        # A vowel and n or m, unless a vowel or the same letter follows.
        (r"[ae]([nm])(?![V]|\1)", _AN),
        (r"[iuy]([nm])(?![V]|\1)", _IN),
        (r"o([nm])(?![V]|\1)", _ON),
        ("ou", "u"),
        ("au", "o"),
        ("oi", "wa"),
        ("[ae]i", "ɛ"),
        ("[eœ]u(?=[P])", "œ"),
        ("[eœ]u", "ø"),
        ("é", "e"),
        ("[èêë]", "ɛ"),
        ("[aàâ]", "a"),
        ("i(?=[V])(?!e$)", "j"),
        ("[iîï]", "i"),
        ("o(?=[C]*[P][C]*(?:es?)?$)", "ɔ"),
        ("[oô]", "o"),
        ("ui", "ɥi"),
        ("[uùûü]", _Y),
        ("y(?=[V])", "j"),
        ("y", "i"),
        ("œ", "œ"),
        ("æ", "e"),
        ("e$", ""),
        ("e(?=[C]{2}|[P]$)", "ɛ"),
        ("e", "ə"),
        ("c(?=[F])", "s"),
        ("c", "k"),
        ("ç", "s"),
        ("g(?=[F])", "ʒ"),
        ("g", "ɡ"),
        ("j", "ʒ"),
        ("rr?", "ʁ"),
        ("x(?=(?:es?)?$)", ""),
        ("(?<=e)x(?=[V])", "ɡz"),
        ("x", "ks"),
        ("h", ""),
        ("[dmnpstz](?=s?$)", ""),
        ("(?<=[V])s(?=[V])", "z"),
        *((f"{letter}{letter}?", letter) for letter in "bdfklmnpstvwz"),
        (".", ""),
    )
)

_ILLE_AS_IL = frozenset({"ville", "mille", "tranquille"})
_ER_AS_EHR = frozenset(
    [
        "hiver",
        "enfer",
        "amer",
        "cancer",
        "super",
        "laser",
        "hamster",
        "master",
        "poster",
        "cluster",
        "starter",
        "leader",
        "transfer",
        "fer",
    ]
)
_LIAISONS = {
    word: sound
    for sound, words in (
        (
            "z",
            "les des ces mes tes ses nos vos aux petits grands gros deux trois six dix nous "
            "vous ils elles dans sans chez très plus",
        ),
        ("n", "on en un mon ton son"),
        ("t", "tout quand est ont sont font vont"),
    )
    for word in words.split()
}
_ELISIONS = frozenset({"l", "d", "j", "n", "s", "c", "m", "t", "qu"})
_PUNCTUATION = ",.;:!?¡¿—–…«»"
_TOKENS = re.compile(f"[{_LETTERS}]+(?:'[{_LETTERS}]+)*|[{_PUNCTUATION}]")
_OPENS_ON_A_VOWEL = re.compile(f"h?[{_VOWELS}]")


def phonemize(text: str) -> str:
    """The sounds of *text*, one character each, with its punctuation."""
    words = _words(unicodedata.normalize("NFC", text).lower())
    spoken = ""
    for word, following in zip_longest(words, words[1:], fillvalue=""):
        spoken += word if word in _PUNCTUATION else _sounds(word)
        if _OPENS_ON_A_VOWEL.match(following):
            spoken += _LIAISONS.get(word, "")
    return spoken


def _words(text: str) -> list[str]:
    """The words and punctuation marks. An elided word joins the next one
    ("l'ami"), another apostrophe separates two ("aujourd'hui")."""
    words: list[str] = []
    for token in _TOKENS.findall(text.replace("’", "'").replace("‘", "'")):
        parts = token.split("'")
        first = next((i for i, part in enumerate(parts[:-1]) if part in _ELISIONS), len(parts))
        words += parts[:first]
        if first < len(parts):
            words.append("".join(parts[first:]))
    return words


def _sounds(word: str) -> str:
    # The infinitive's ending, unlike "fer" or "hiver".
    infinitive = (
        word.endswith("er")
        and word not in _ER_AS_EHR
        and sum(letter in _VOWELS for letter in word) >= 2
    )
    sounds, at = "", 0
    while at < len(word):
        if infinitive and at == len(word) - 2:
            return sounds + "e"
        for pattern, sound in _RULES:
            if found := pattern.match(word, at):
                sounds += "il" if found[0] == "ille" and word in _ILLE_AS_IL else sound
                at = found.end()
                break
    return sounds
