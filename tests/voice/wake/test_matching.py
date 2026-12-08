"""How a typed phrase is compared with what the recognizer wrote."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roomkit.voice.wake._french import phonemize
from roomkit.voice.wake._matching import distance, find, join_words, parse_phrase, phonemes, runs

SOUNDS = json.loads((Path(__file__).parent / "french_sounds.json").read_text(encoding="utf-8"))


def apart(phrase: str, heard: str) -> float:
    return distance(phonemes(phrase), phonemes(heard))


@pytest.mark.parametrize("text", SOUNDS["sounds"])
def test_a_text_sounds_as_the_rust_detector_reads_it(text):
    assert phonemize(text) == SOUNDS["sounds"][text]


@pytest.mark.parametrize(
    ("phrase", "heard"),
    [
        ("hey alexa", "Et Alexa,"),
        ("ok luge", "Okay, luge."),
        ("dis siri", "Dit Syrie"),
        ("salut marcel", "Salut Marcelle !"),
    ],
)
def test_the_spellings_of_one_pronunciation_match(phrase, heard):
    assert apart(phrase, heard) < 0.01


@pytest.mark.parametrize(
    ("phrase", "heard"),
    [
        ("salut marcel", "Salut Martial"),
        ("salut marcel", "Et Marcel"),
        ("salut marcel", "Marcel"),
        ("hey alexa", "Salut Alexa"),
        ("hey alexa", "Et Alexandre"),
        ("ok luge", "Ok, Lucie"),
    ],
)
def test_near_phrases_stay_apart(phrase, heard):
    assert apart(phrase, heard) > 0.125


def test_silence_is_as_far_as_the_whole_phrase():
    assert apart("salut marcel", "") == pytest.approx(1)


def heard(*pieces: tuple[str, float]):
    tokens, times = zip(*pieces, strict=True)
    words = join_words(tokens, times, 10.0)
    return [(text, words[0].start) for text in runs(words)]


def test_pieces_join_into_words_with_the_time_of_the_first_piece():
    assert heard(("▁Sal", 1.0), ("ut", 1.25), ("▁Mar", 1.5), ("cel", 1.75)) == [
        (" Salut", 11.0),
        (" Salut Marcel", 11.0),
    ]


def test_a_phrase_does_not_span_a_pause():
    assert heard((" Salut", 1.0), (" Marcel", 2.5)) == [(" Salut", 11.0)]


def test_words_older_than_the_window_are_forgotten():
    assert heard((" Salut", 1.0), (" Marcel", 5.5)) == [(" Marcel", 15.5)]


def test_the_phrase_is_found_where_it_begins():
    pieces = [" Bon", " salut", " Marcel", " quelle", " heure"]
    words = join_words(pieces, [0.0, 0.5, 0.8, 1.2, 1.5], 0.0)
    found = find(words, [parse_phrase("hey nova"), parse_phrase("salut marcel")], 0.125)
    assert found is not None
    assert (found.phrase.text, found.start, found.distance) == ("salut marcel", 0.5, 0.0)
    assert find(words, [parse_phrase("hey nova")], 0.125) is None
