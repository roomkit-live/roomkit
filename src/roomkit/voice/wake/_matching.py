"""Compare a typed phrase with recognized text by how both sound in French."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from roomkit.voice.wake._french import phonemize

# Fewer sounds than this occur by chance in ordinary speech.
_MIN_SOUNDS = 5
# No wake phrase holds a silence this long, in seconds.
_PAUSE = 0.8
# How far back a phrase can begin, in seconds.
_WINDOW = 4.0
_MAX_WORDS = 6

# Cost of a sound too many, or of one missing.
_EXTRA = 0.7
_MISSING = 1.0

_VOWELS = "aɑeɛəiouyøœɔ"
_CLOSE_VOWELS = ("eɛ", "ɛə", "əø", "øœ", "œə", "oɔ", "aɑ", "eə", "iy", "uy", "ɛa")
_CLOSE_CONSONANTS = ("pb", "td", "kɡ", "fv", "sz", "ʃʒ", "mn", "ij", "uw", "ɥy", "vb")
_SEPARATORS = re.compile(r"[\s.,!?;:\"«»]+")
# Greetings the rules read letter by letter or mute, as typed and as Kroko writes them.
_GREETINGS = {
    **dict.fromkeys(("hey", "hé", "eh", "et", "est", "hei"), "é"),
    **dict.fromkeys(("ok", "okay", "oké", "okey"), "oké"),
}


@dataclass(frozen=True)
class Phrase:
    """A wake phrase as it was typed, and its sounds."""

    text: str
    sounds: str


@dataclass
class Word:
    """A recognized word, its leading space included, with its times in seconds."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Match:
    phrase: Phrase
    distance: float
    start: float


def parse_phrase(text: str) -> Phrase:
    """The phrase in *text*. Raises ``ValueError`` when it cannot be one."""
    text = " ".join(text.split())
    if not all(c.isalpha() or c in " '’-" for c in text):
        raise ValueError(f"write the wake phrase {text!r} in words only")
    sounds = phonemes(text)
    if len(sounds) < _MIN_SOUNDS:
        raise ValueError(f"the wake phrase {text!r} is too short")
    return Phrase(text, sounds)


def phonemes(text: str) -> str:
    words = (word for word in _SEPARATORS.split(text.lower()) if word)
    sounds = phonemize(" ".join(_GREETINGS.get(word, word) for word in words))
    return re.sub(r"[ˈˌː.,!?;:'’-]", "", sounds).replace("", "y")


def distance(phrase: str, heard: str) -> float:
    """Edit cost between the phrase and all of the words heard, per sound of the phrase."""
    row = [i * _EXTRA for i in range(len(heard) + 1)]
    for length, wanted in enumerate(phrase, 1):
        following = [length * _MISSING]
        for i, got in enumerate(heard):
            following.append(
                min(
                    row[i] + _substitution(wanted, got),
                    row[i + 1] + _MISSING,
                    following[i] + _EXTRA,
                )
            )
        row = following
    return row[-1] / max(1, len(phrase))


def _substitution(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        return 0.25 if _close(a, b, _CLOSE_VOWELS) else 0.6
    return 0.5 if _close(a, b, _CLOSE_CONSONANTS) else 1.0


def _close(a: str, b: str, pairs: Sequence[str]) -> bool:
    return any(a in pair and b in pair for pair in pairs)


def join_words(tokens: Sequence[str], times: Sequence[float], origin: float) -> list[Word]:
    """The recent words that the recognizer's pieces make."""
    words: list[Word] = []
    for token, time in zip(tokens, times, strict=False):
        text = token.replace("▁", " ")
        if words and not text.startswith(" "):
            words[-1].text += text
            words[-1].end = origin + time
        else:
            words.append(Word(text, origin + time, origin + time))
    oldest = origin + (times[-1] if times else 0.0) - _WINDOW
    return [word for word in words if word.start >= oldest]


def runs(words: Sequence[Word]) -> Iterator[str]:
    """Growing runs of words from the first one, up to a pause."""
    text = ""
    for i, word in enumerate(words[:_MAX_WORDS]):
        if i and word.start - words[i - 1].end > _PAUSE:
            return
        text += word.text
        yield text


def find(words: Sequence[Word], phrases: Sequence[Phrase], max_distance: float) -> Match | None:
    """The closest phrase in *words*, compared whole: "Alexandre" does not hold "Alexa"."""
    best: Match | None = None
    for first, word in enumerate(words):
        for heard in runs(words[first:]):
            sounds = phonemes(heard)
            for phrase in phrases:
                apart = distance(phrase.sounds, sounds)
                if apart <= max_distance and (best is None or apart < best.distance):
                    best = Match(phrase, apart, word.start)
    return best
