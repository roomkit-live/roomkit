"""Independent responses and Unicode source preservation across a cut."""

from roomkit.voice import DuplexPlayback, DuplexTurn


def test_playback_retains_source_and_same_time_marks() -> None:
    playback = DuplexPlayback("À Montréal, ça va ?")
    assert playback.mark("À", 100)
    assert playback.mark("À Montréal", 100)
    assert not playback.mark("A Montreal", 120)
    assert playback.heard(100) == "À Montréal"
    assert playback.heard(99) == ""
    assert DuplexPlayback("À Montréal, ça va ?").heard(100) == ""


def test_no_confirmation_carries_between_utterances() -> None:
    first, second = DuplexTurn(), DuplexTurn()
    assert not first.observe("yield", "change", False)
    assert not second.observe("yield", "change", False)
    assert not first.observe("wait", "", True)
    assert not first.observe("stop", "", True)
    assert second.observe("yield", "change", False)
    assert not second.observe("stop", "", True)
