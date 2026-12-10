"""What a solicited ACP turn is asked to read: the prompt and its sections.

Three sections, in this order: what the host contributes, what the session
missed, the request itself.

The middle one is RFC §19.3.2. An unsolicited channel is skipped entirely —
not asked to answer, and not told the event happened. For a channel whose
context is rebuilt from the room's timeline every turn that costs nothing. An
ACP session holds its history inside the agent's own process, so what it was
not told is gone for good: the room looks like a shared conversation and is a
bundle of private threads.

The catch-up is read from the timeline at the moment the agent *is* solicited,
which is the only form that also works when the session was born after the
conversation — sessions open on the first prompt, so an agent addressed for the
first time in a busy room has an empty one.

The first section is the host's. Only the host holds member memories, a
document corpus, or an organisation's rules, and an ACP agent cannot go and
fetch them. It leads the prompt because what the agent missed of the
conversation belongs nearer the request than background does.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence

from roomkit._media import content_text
from roomkit._text import bounded_text, fence, quoted
from roomkit.channels._acp_marks import (
    INSTRUCTIONS_MARKER,
    ROOM_CONTEXT_CLOSING,
    ROOM_CONTEXT_END,
    ROOM_CONTEXT_OPENING,
)
from roomkit.channels._instruction import mark_report
from roomkit.channels._mark_copies import without_mark_copies
from roomkit.channels._runtime_record import written_by_runtime
from roomkit.channels._speaker import (
    SPEAKER_ATTRIBUTION_NOTE,
    TurnSpeaker,
    channel_label,
    labelled_lines,
    labels_of,
    people_taking_part,
    several_speakers,
    turn_labels,
    turn_speakers,
)
from roomkit.channels._turn_notes import without_header_copies
from roomkit.channels.base import Channel
from roomkit.core.visibility import visible_events
from roomkit.models.context import RoomContext
from roomkit.models.delivery import EventReport, event_report
from roomkit.models.enums import EventType
from roomkit.models.event import RoomEvent

logger = logging.getLogger("roomkit.channels.acp")

_SKIPPED_TYPES = frozenset({EventType.TOOL_CALL_START, EventType.TOOL_CALL_END})
"""Another agent's tool calls are its business, not room conversation."""

ENTRY_LIMIT = 4000
"""Characters of one message the room context quotes."""

ACPContextContributor = Callable[[RoomContext, RoomEvent], Awaitable[Sequence[str]]]
"""What a host adds to one turn's prompt: blocks, for this request, right now."""


def acp_event_text(event: RoomEvent) -> str:
    """The text an ACP agent reads for *event*: its prompt, and each line of
    the room context it is given (RFC §6.4, ACP agent channel, item 4).

    Rich content is offered as its plain-text rendering: the prompt is a
    string, and a session that received the markup would answer about it.
    That is where it differs from ``extract_event_text``, which reads a rich
    event's markup body. A copy of a runtime mark in it is replaced, so it
    cannot pass for the runtime's (RFC §6.4). An event the application
    reports reads marked as one, what it says in a block it cannot close
    (RFC §10.1.2 rule 2), as the AI channel reads it. A host building an ACP
    prompt of its own reads an event's text as the channel does through this;
    the channel also opens a request with its sender's label when several
    people speak, which such a host does itself.
    """
    report = event_report(event)
    if report is not None:
        return _marked_report(event, report)
    text = _plain_text(event)
    # The runtime's own record (a handoff's) keeps its marks (RFC §6.4).
    return text if written_by_runtime(event.metadata) else without_mark_copies(text)


def _marked_report(event: RoomEvent, report: EventReport, limit: int | None = None) -> str:
    """*event*, which reports *report*, as the agent reads it (RFC §10.1.2
    rule 2): marked, then what it says, cut at *limit* characters when given,
    its copies of the runtime's marks replaced first (RFC §6.4); empty when it
    says nothing, as the AI channel omits it."""
    text = without_mark_copies(_plain_text(event))
    if not text:
        return ""
    return mark_report(text if limit is None else bounded_text(text, limit), report)


def _plain_text(event: RoomEvent) -> str:
    """*event*'s content as a string: rich content by its plain text, a media
    as its label and a composite as its parts (RFC §6.6), as the live event
    the channel takes as text reads."""
    text = content_text(event.content)
    return text if text is not None else Channel.extract_text(event)


def room_context_block(
    context: RoomContext,
    channel_id: str,
    *,
    after_index: int,
    trigger: RoomEvent,
    limit: int,
    labels: dict[str, str | None] | None = None,
) -> str:
    """The room's conversation since *after_index*, as one prompt section,
    each turn named by *labels* when given (:func:`window_speakers`' labels,
    the request's ranking), else ranked over the turns shown.

    Returns ``""`` when there is nothing the agent missed — the common case
    once it is in a back-and-forth, and the reason an ordinary exchange pays
    nothing for this.

    What it deliberately leaves out:

    - **Anything visibility withheld, and anything the room refused.**
      ``visible_events`` answers both (RFC §7.5 rule 8): catching up is not a
      second door into the room, and the agent reads exactly what it would
      have been delivered had it been asked — a BLOCKED event was delivered to
      nobody.
    - **The triggering event.** It follows the block as the actual request.
    - **The agent's own past events.** Its session already holds what it said,
      and a block headed "messages you did not receive" is the wrong place to
      quote it back to itself. The exception is a reply from a standalone
      turn (RFC §10.1.1 step 7): another session produced it, so this one
      never held it, and it is shown as the agent's own words.

    ``limit`` bounds what is shown, and the header says so when it bites —
    §19.3.2 requires the reader be told its history is partial, because an
    agent that knows it was truncated can ask for the rest while one that
    believes it holds the whole room cannot. The count is taken over the tail
    the framework loaded (``recent_events``), which may stop short of the
    cursor: on a room with no hook the framework loads exactly the window the
    channels declare (RMK-103). The loader's ``history_start_index`` records
    that boundary before visibility filtering. Zero means complete, even
    when lifecycle or hidden events precede the first visible message.
    Older or hand-built contexts without it fall back to the oldest loaded
    index. A gap is an upper bound in room events, not a count of messages
    this agent would have been allowed to see.
    """
    if limit <= 0:
        return ""

    missed = [
        event
        for event in visible_events(context, channel_id)
        if event.index > after_index
        and event.id != trigger.id
        and (event.source.channel_id != channel_id or _from_standalone_turn(event))
        and event.type not in _SKIPPED_TYPES
        and acp_event_text(event).strip()
    ]
    oldest = context.history_start_index
    if oldest is None:
        oldest = min((event.index for event in context.recent_events), default=after_index + 1)
    unloaded = max(0, oldest - after_index - 1)
    if not missed:
        # Nothing loaded is new to the agent (its own turn's tool calls and
        # replies can fill the tail), yet the gap may reach past the tail:
        # that is still partial, and silence would say otherwise.
        if not unloaded:
            return ""
        return (
            f"{ROOM_CONTEXT_OPENING} — none of the loaded messages are new to you; "
            f"{_not_loaded(unloaded)}.{ROOM_CONTEXT_CLOSING}"
        )

    shown = missed[-limit:]
    if labels is None:
        labels = turn_labels(shown, context)
    lines = [
        _entry(position, event, labels, channel_id)
        for position, event in enumerate(shown, start=1)
    ]
    header = _header(len(shown), len(missed), unloaded)
    return "\n".join([header, *lines, ROOM_CONTEXT_END])


def _entry(position: int, event: RoomEvent, labels: dict[str, str | None], channel_id: str) -> str:
    """*event* as the room context shows it, at *position*: under its
    speaker's label, quoted on its line, which it can neither end the block
    from nor start a line of its own in (RFC §6.4); an event the application
    reports, which nobody in the conversation said, under no label, marked,
    what it says in its own block (RFC §10.1.2 rule 2)."""
    report = event_report(event)
    if report is not None:
        return f"[{position}] {_marked_report(event, report, ENTRY_LIMIT)}"
    label = _label(event, labels, channel_id)
    return f"[{position}] {label}: {quoted(acp_event_text(event), ENTRY_LIMIT)}"


def _from_standalone_turn(event: RoomEvent) -> bool:
    """Whether *event* is a reply the channel produced in a standalone turn's session."""
    acp_meta = event.metadata.get("acp")
    return isinstance(acp_meta, dict) and acp_meta.get("standalone") is True


def _label(event: RoomEvent, labels: dict[str, str | None], channel_id: str) -> str:
    """Who wrote *event*, as the agent reads it: itself in another session, or
    the label the conversation gives the turn (RFC §6.4)."""
    if event.source.channel_id == channel_id:
        return "you (in a separate session)"
    return labels.get(event.id) or channel_label(event.source.channel_id)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _not_loaded(unloaded: int) -> str:
    verb = "was" if unloaded == 1 else "were"
    return f"up to {_count(unloaded, 'earlier room event')} {verb} not loaded"


def _header(shown: int, total: int, unloaded: int) -> str:
    """Name the block and, when it is cut, say so and by how much.

    Two cuts can apply: ``room_history`` trims what the loaded tail holds
    (*total* counted), and the tail itself may not reach back to the cursor
    (*unloaded*, an upper bound in room events).
    """
    if unloaded:
        lead = (
            f"the {shown} most recent of {total} loaded messages"
            if shown < total
            else f"the {_count(shown, 'most recent message')}"
        )
        return (
            f"{ROOM_CONTEXT_OPENING} — {lead} you did not receive; "
            f"{_not_loaded(unloaded)}.{ROOM_CONTEXT_CLOSING}"
        )
    if shown < total:
        return (
            f"{ROOM_CONTEXT_OPENING} — the {shown} most recent of {total} messages you did not "
            f"receive; the earlier ones are not shown.{ROOM_CONTEXT_CLOSING}"
        )
    return (
        f"{ROOM_CONTEXT_OPENING} — {_count(shown, 'message')} you did not receive."
        f"{ROOM_CONTEXT_CLOSING}"
    )


async def contributed_blocks(
    contributor: ACPContextContributor | None,
    context: RoomContext,
    trigger: RoomEvent,
    *,
    channel_id: str,
) -> list[str]:
    """What the host adds to this turn — never at the cost of the turn.

    Fail-open: a contributor that fails is logged and the turn goes without
    its blocks, which is how the other host-supplied callbacks in this channel
    behave. Losing the answer because the background context could not be
    assembled would be the worse trade. Reading what came back is inside the
    same guard as the call: a contributor that returns ``None``, or something
    that is not a block, is as broken as one that raised and must cost no
    more. ``BaseException`` is deliberately not caught — a cancelled turn must
    stay cancelled.

    A lone ``str`` counts as one block. ``str`` satisfies ``Sequence[str]``,
    so a type checker passes it through, and iterating it would spell the
    prompt out one character per section.
    """
    if contributor is None:
        return []
    try:
        blocks = await contributor(context, trigger)
        if isinstance(blocks, str):
            blocks = [blocks]
        return [stripped for block in blocks if (stripped := block.strip())]
    except Exception:
        logger.exception("ACP context contributor failed (%s); prompting without it", channel_id)
        return []


def window_speakers(
    context: RoomContext, trigger: RoomEvent, channel_id: str
) -> dict[str, TurnSpeaker | None]:
    """Who said each turn the agent may read and *trigger*, ranked once, so
    the room context and the request name each source one way."""
    window = [
        event
        for event in visible_events(context, channel_id)
        if event.id != trigger.id
        and event.source.channel_id != channel_id
        and event.type not in _SKIPPED_TYPES
        and acp_event_text(event).strip()
    ]
    return turn_speakers([*window, trigger], context)


def labelled_request(
    speakers: dict[str, TurnSpeaker | None],
    trigger: RoomEvent,
    text: str,
    *,
    people: Sequence[str],
    session_labelled: bool,
) -> tuple[str, bool]:
    """The request an ACP turn sends for *trigger*, and whether it opens with
    its sender's label (RFC §6.4): it does when *speakers*
    (:func:`window_speakers`) are several, or several *people* take part
    (:func:`~roomkit.channels._speaker.people_taking_part`), or once the
    session was sent a labelled request (*session_labelled*), since the
    session keeps what it was sent; the first
    labelled request of a session carries the note that says how labels read.
    So an unnamed sender who writes ``Alice:`` does not read as Alice. A
    one-to-one room's request, and the application's instruction, are sent
    as they are."""
    if trigger.type == EventType.INSTRUCTION or not text.strip():
        return text, False
    speaker = speakers.get(trigger.id)
    if speaker is None or not (session_labelled or several_speakers(speakers.values(), people)):
        return text, False
    request = labelled_lines(text, speaker.label)
    return (request if session_labelled else f"{SPEAKER_ATTRIBUTION_NOTE}\n\n{request}"), True


def compose_prompt(
    blocks: Sequence[str], catch_up: str, request: str, notes: str | None = None
) -> str:
    """Join the turn's sections: host context, then catch-up, then request,
    then a discussion's notes (RFC §19.7.5).

    With neither blocks nor catch-up the request is the whole prompt, which is
    what an ordinary back-and-forth sends.
    """
    sections = [*blocks, catch_up, request, notes]
    return "\n\n".join(section for section in sections if section)


def instructions_block(instructions: str) -> str:
    """The channel's *instructions* as the agent reads them: the
    application's block, set apart from the conversation."""
    return f"{INSTRUCTIONS_MARKER}\n{fence('instructions', instructions)}"


def turn_prompt(
    context: RoomContext,
    trigger: RoomEvent,
    text: str,
    blocks: Sequence[str],
    *,
    channel_id: str,
    catch_up_after: int | None,
    history: int,
    session_labelled: bool,
    instructions: str | None,
    notes: str | None,
) -> tuple[str, bool]:
    """The prompt *channel_id* sends for *trigger*, and whether its request
    opens with its sender's label: the *instructions* the session is to read,
    the host's *blocks*, the room context the session missed past the index
    *catch_up_after*, at most *history* turns of it, the request (RFC §6.4,
    §19.3.2), one ranking naming each source one way in both, then a
    discussion's *notes*. A session that reads nothing of the room, a
    standalone turn's, has no *catch_up_after*. A copy of the notes' header
    anywhere but the notes is replaced, so no one passes their words off as
    the runtime's (RFC §6.4)."""
    speakers = window_speakers(context, trigger, channel_id)
    catch_up = (
        ""
        if catch_up_after is None
        else room_context_block(
            context,
            channel_id,
            after_index=catch_up_after,
            trigger=trigger,
            limit=history,
            labels=labels_of(speakers),
        )
    )
    request, labelled = labelled_request(
        speakers,
        trigger,
        text,
        people=people_taking_part(context, channel_id),
        session_labelled=session_labelled,
    )
    head = [instructions_block(instructions)] if instructions else []
    prompt = compose_prompt(
        [*head, *map(without_header_copies, blocks)],
        without_header_copies(catch_up),
        without_header_copies(request),
        notes,
    )
    return prompt, labelled
