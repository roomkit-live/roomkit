"""Channel-agnostic Tool Search core (scoring + result rendering).

Both the realtime channel (:class:`RealtimeVoiceChannel`) and the text /
HTTP agent loop (:class:`AIChannel`) expose a large tool catalogue behind
two discovery tools — ``find_tools`` and ``list_tools`` — instead of
sending every schema to the model. The *delivery* differs: realtime pushes
newly-matched tools via ``provider.reconfigure`` and keys exposure by live
session; the AIChannel re-sends its tool list every tool-loop round and
keys exposure by the per-turn loop context. But the *scoring*, the
*result payloads* and the *catalogue listing* are identical — they live
here so both paths share one implementation.

The scoring / rendering helpers operate on plain tool dicts (``{"name",
"description", ...}``) — the lingua franca both channels can produce. The
text-channel activation policy (:func:`should_activate_tool_search`) and the
discovery-tool definitions (:func:`search_tool_defs`) work with ``AITool``
objects, since that is what the AIChannel assembles per turn.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Iterable
from typing import Any, NamedTuple

from roomkit.channels._tool_search_constants import (
    DEFAULT_FIND_TOOLS_LIMIT,
    FIND_TOOLS_SCHEMA,
    LIST_TOOLS_SCHEMA,
)
from roomkit.memory.token_estimator import estimate_tool_tokens
from roomkit.providers.ai.base import AITool

_TOKEN_SPLIT = re.compile(r"[\W_]+")
# Split camelCase / PascalCase so a tool named "SpotifySearch" tokenizes to
# ["spotify", "search"] (it would otherwise be one opaque token "spotifysearch"
# that no query word matches). Edge / device tool names are commonly PascalCase;
# MCP tools are snake_case and tokenize fine on their own.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_ACRONYM_BOUNDARY = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")

# A name-token match counts this many times a description-token match.
_NAME_WEIGHT = 3
# A tag-token match, for a word the name does not carry. Below the name: a tag
# belongs to the source (a hub or a server puts the same words on every tool it
# serves), the name to the tool alone, so ``search`` in ``acme_search`` says
# more than the same word tagged on ``acme_send``. Well above the description:
# tags are curated English keywords — the deliberate cross-lingual bridge — so
# they must weigh enough to surface a tool whose name/description are written in
# another language.
_TAGS_WEIGHT = 2
# Keep only matches scoring within this fraction of the best match — an
# incidental hit is dropped when a genuinely relevant tool exists, but a
# uniformly-weak query still returns its best candidates rather than nothing.
_RELATIVE_SCORE_CUTOFF = 0.5
# Per-match description cap in a find_tools result: enough to identify the tool,
# small enough that a handful of verbose tools can't overflow the result. The
# model gets the full description + schema when the tool is revealed into its
# tool list.
_MATCH_DESC_LIMIT = 200
# list_tools is an *inventory* (potentially the whole catalogue), so its
# per-entry description is tiny — a one-line gist. Dumping full descriptions
# here would re-send the catalogue and defeat Tool Search; the model uses
# find_tools to get details and to act.
_LIST_DESC_LIMIT = 64


def tokenize(text: str) -> list[str]:
    text = _ACRONYM_BOUNDARY.sub(" ", _CAMEL_BOUNDARY.sub(" ", text or ""))
    return [t.lower() for t in _TOKEN_SPLIT.split(text) if t]


def fold(token: str) -> str:
    """Fold a token's number so a query and a tool meet whatever each spelled.

    Matching is by exact token, and neither side knows how the other wrote it:
    a tool named ``workflows`` never met the query "create workflow", while any
    tool carrying the bare singular in its name did — and the relative cutoff
    then dropped the real one from the results. Same for a French query, where
    ``rencontres`` and ``rencontre`` are the same ask.

    Deliberately blunt, and safe *because* it is applied to both sides: folding
    an odd word the same way on the query and in the catalogue still lets them
    meet. What matters is what it must NOT eat — ``sms`` and ``api`` are not
    plurals (guarded by length), and ``process`` / ``class`` end in a doubled s
    that carries no number.
    """
    if len(token) < 4 or token.endswith("ss"):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "zes", "ses")):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def _fold_all(tokens: Iterable[str]) -> set[str]:
    """The folded form of every token, for one side of a comparison."""
    return {fold(t) for t in tokens}


def normalize_max_results(raw: Any, threshold: int) -> int:
    """Clamp a model-supplied ``max_results`` to ``[1, threshold]``."""
    try:
        value = int(raw) if raw is not None else DEFAULT_FIND_TOOLS_LIMIT
    except (TypeError, ValueError):
        value = DEFAULT_FIND_TOOLS_LIMIT
    return max(1, min(value, threshold))


def search_catalogue(
    catalogue: list[dict[str, Any]],
    query: str,
    max_results: int,
    *,
    exclude_names: frozenset[str] | set[str],
) -> list[dict[str, Any]]:
    """Return the top-``max_results`` tools matching ``query`` by score.

    ``exclude_names`` skips tools that are always visible anyway (search
    infra + pinned) so a match never points the model back at a tool it
    can already see.

    A query that is a tool's name returns that tool first, whatever the scores
    of the others (:func:`_exact_name_match`). The rest are scored: each query
    word is weighted by how *rare* it is in this catalogue
    (:func:`_word_weights`), so a word in nearly every tool (``on``, ``the``,
    ``de``, ``la``) contributes little while a discriminating word (``spotify``)
    dominates — no stopword list, and it adapts to the catalogue and the query's
    language. A word counts once per tool, from the strongest field it appears
    in: the name (``_NAME_WEIGHT``×), else the tags (``_TAGS_WEIGHT``×), plus the
    description (:func:`_score_tool`). Only matches within
    ``_RELATIVE_SCORE_CUTOFF`` of the best are kept, which drops the
    common-word-only hits once a genuinely relevant tool exists.
    """
    query_tokens = _fold_all(tokenize(query))
    if not query_tokens:
        return []
    candidates = [
        _candidate(tool) for tool in catalogue if tool.get("name", "") not in exclude_names
    ]
    if not candidates:
        return []
    weights = _word_weights(candidates, query_tokens)
    scored = [(score, c.tool) for c in candidates if (score := _score_tool(c, weights)) > 0]
    if not scored:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    cutoff = scored[0][0] * _RELATIVE_SCORE_CUTOFF
    exact = _exact_name_match(candidates, query)
    kept = [tool for score, tool in scored if score >= cutoff and tool is not exact]
    first = [exact] if exact is not None else []
    return (first + kept)[:max_results]


class _Candidate(NamedTuple):
    """A catalogue tool, its name, and the folded words of each field it is searched on."""

    tool: dict[str, Any]
    name: str
    name_words: set[str]
    description_words: set[str]
    tag_words: set[str]


def _candidate(tool: dict[str, Any]) -> _Candidate:
    """A tool's name and searchable words, folded, one set per field."""
    name = str(tool.get("name") or "")
    return _Candidate(
        tool,
        name,
        _fold_all(tokenize(name)),
        _fold_all(tokenize(tool.get("description", ""))),
        _fold_all(tokenize(" ".join(str(t) for t in (tool.get("tags") or [])))),
    )


def _exact_name_match(candidates: list[_Candidate], query: str) -> dict[str, Any] | None:
    """The candidate tool whose name is the query, compared without case.

    A model that asks for a tool by its name has already met it (in a skill, a
    prompt, an earlier turn). Scored among the tools that share its words, the
    named tool can come after tools carrying more of them, which reads to the
    model as the tool not existing.
    """
    wanted = query.strip().casefold()
    return next((c.tool for c in candidates if c.name.casefold() == wanted), None)


def _word_weights(candidates: list[_Candidate], query_tokens: set[str]) -> dict[str, float]:
    """How rare each query word is among the catalogue's tools.

    Smoothed (``log((n+1)/(df+1)) + 1``) so it never collapses to zero on a
    tiny catalogue; a word no tool carries weighs nothing. In the words' sorted
    order: a tool at exactly half of the best is kept or cut on the last bit of
    a sum, and a set's order would change that from one process to the next.
    """
    n = len(candidates)
    df = {
        q: sum(
            q in c.name_words or q in c.description_words or q in c.tag_words for c in candidates
        )
        for q in query_tokens
    }
    return {q: math.log((n + 1) / (df[q] + 1)) + 1 if df[q] else 0.0 for q in sorted(query_tokens)}


def _score_tool(candidate: _Candidate, weights: dict[str, float]) -> float:
    """A tool's relevance: each query word once, from the strongest field it is in.

    A word in the name and in the tags counts as a name word. Counting it twice
    would put every tool tagged with its own name ahead of an untagged tool of
    the same name. The description adds on top, as the weakest evidence.
    """
    score = 0.0
    for word, weight in weights.items():
        if word in candidate.name_words:
            score += _NAME_WEIGHT * weight
        elif word in candidate.tag_words:
            score += _TAGS_WEIGHT * weight
        if word in candidate.description_words:
            score += weight
    return score


# Same-family siblings surfaced per find_tools result (names only). Small —
# the point is peripheral vision ("this source also does carts"), not a second
# catalogue dump.
_RELATED_MAX_NAMES = 10


def related_family_tools(
    catalogue: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    *,
    exclude_names: Collection[str] = frozenset(),
    limit: int = _RELATED_MAX_NAMES,
) -> list[str]:
    """Names of unmatched catalogue tools sharing a match's name-prefix family,
    bar *exclude_names*: what the search itself never returns (a tool declared
    already, an infrastructure tool) is never named either (RFC §21.1).

    Family = the segment before the first ``_`` (the MCP-gateway convention:
    ``square_get-menu`` → ``square``); a name without ``_`` has no family.
    Gives the model the matched source's wider action space — without it, a
    model that found ``get-menu`` has no idea the same source also does carts,
    and refuses the next in-domain ask instead of searching (observed with
    small models).
    """
    matched_names = {m.get("name") for m in matches}
    families = {
        name.split("_", 1)[0] for name in matched_names if isinstance(name, str) and "_" in name
    }
    if not families:
        return []
    related: list[str] = []
    for entry in catalogue:
        name = entry.get("name") or ""
        if name in matched_names or name in exclude_names or "_" not in name:
            continue
        if name.split("_", 1)[0] in families:
            related.append(name)
            if len(related) >= limit:
                break
    return related


def render_find_payload(
    matches: list[dict[str, Any]],
    *,
    miss_hint: str | None = None,
    related: list[str] | None = None,
    call_tool: bool = False,
) -> str:
    """JSON result for a ``find_tools`` call — compact: name + truncated
    description per match.

    Deliberately omits the parameter schema and truncates the description: a
    match's only job is to tell the model which tools it can now call. The full
    schema is delivered separately — the text loop re-sends it in the next
    round's tool list; realtime uses ``provider.reconfigure`` or a named
    ``list_tools`` lookup when declarations are fixed — so inlining it here
    would only risk blowing the tool-result size limit
    (verbose multi-action tools like ``outlook``/``gmail`` carry huge
    descriptions + schemas; a few of them would overflow the result and get
    evicted, defeating the whole point of the search).
    """
    payload: dict[str, Any] = {
        "matches": [
            {
                "name": tool.get("name"),
                "description": (tool.get("description") or "")[:_MATCH_DESC_LIMIT],
            }
            for tool in matches
        ],
        "_note": (
            "Read a match's complete schema with list_tools(name=<exact tool name>), "
            "then execute it with call_tool(name=..., arguments_json=...). "
            "The tool name and its action are different: actions belong in arguments_json."
            if call_tool
            else "These tools are now invocable — their full schemas are in your tool "
            "list. Call the right one directly. Do not call find_tools again "
            "unless none of these fit."
        ),
    }
    if matches and related:
        payload["related_tools_same_source"] = related
        payload["_note"] += (
            " related_tools_same_source lists other tool names from the same source; "
            "read the desired tool's schema with list_tools(name=...)."
            if call_tool
            else " related_tools_same_source lists MORE tools from the same source "
            "(NOT yet invocable) — run find_tools for one of those when the "
            "user's next ask falls in this domain, instead of assuming you "
            "cannot do it."
        )
    if not matches:
        note = (
            "No tools matched. Try a different query, or call list_tools "
            "to see all available tools."
        )
        if miss_hint:
            # Host-provided steering for the no-match case — e.g. pointing at a
            # pinned inventory tool that this search deliberately excludes
            # (pinned tools never appear in matches, so a query that ONLY they
            # would satisfy comes back empty without this).
            note = f"{note} {miss_hint}"
        payload["_note"] = note
    return json.dumps(payload)


def _spread(items: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    """Keep *limit* entries spread over the whole list, in order.

    Taking the first *limit* would be a cap on the caller's ordering rather than
    on size: catalogues are assembled by concatenation, so whatever family is
    appended last is the one that never appears, however many entries it holds.
    Sampling at a regular stride keeps every stretch of the list represented
    without the renderer having to know what the stretches mean.
    """
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def render_list_payload(
    catalogue: list[dict[str, Any]],
    category: str,
    *,
    exclude_names: frozenset[str] | set[str],
    limit: int = 60,
) -> str:
    """JSON inventory for a ``list_tools`` call (name + one-line gist).

    Deliberately tiny per entry (``_LIST_DESC_LIMIT``): this can be the whole
    catalogue, so full descriptions would re-send everything and defeat Tool
    Search. It's an orientation aid — the model uses find_tools for details and
    to act. Still capped at ``limit`` entries as a final backstop.
    """
    items: list[dict[str, str]] = []
    for tool in catalogue:
        name = tool.get("name", "")
        if name in exclude_names:
            continue
        if category and not name.startswith(category):
            continue
        items.append(
            {"name": name, "description": (tool.get("description") or "")[:_LIST_DESC_LIMIT]}
        )

    total = len(items)
    truncated = total > limit
    if truncated:
        items = _spread(items, limit)
    payload: dict[str, Any] = {"tools": items, "count": len(items)}
    if truncated:
        payload["truncated"] = True
        payload["total"] = total
        payload["_note"] = (
            f"Showing {limit} of {total} tools, sampled across the catalogue. "
            "Use category= to filter, or prefer find_tools(query=...) for action."
        )
    return json.dumps(payload)


# -- Text-channel integration (AITool-based) --------------------------------


def search_tool_defs() -> list[AITool]:
    """The two discovery tools (find_tools / list_tools) as AITool definitions."""
    return [
        AITool(
            name=schema["name"],
            description=schema["description"],
            parameters=schema["parameters"],
        )
        for schema in (FIND_TOOLS_SCHEMA, LIST_TOOLS_SCHEMA)
    ]


def checked_threshold_tokens(value: object) -> int | None:
    """*value* as a Tool Search token cap: a positive integer, or ``None`` for
    no cap. Raises ``ValueError`` otherwise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"tool_search_threshold_tokens must be a positive integer or None, got {value!r}"
        )
    return value


def should_activate_tool_search(
    *,
    mode: bool | None,
    catalogue: list[AITool],
    pinned: set[str],
    window: int | None,
    threshold_pct: float,
    threshold_count: int,
    threshold_tokens: int | None = None,
) -> bool:
    """Decide whether Tool Search hides the catalogue for a turn.

    ``mode`` ``True``/``False`` forces on/off. In ``auto`` mode (``None``) the
    decision self-tunes to the model: defer when the *deferrable* tools
    (everything except ``pinned``) would cost more than ``threshold_pct`` % of
    the model's context ``window``. When ``window`` is unknown (custom / local
    model absent from the provider catalog) it falls back to the
    ``threshold_count`` tool count — the floor that still protects small local
    models whose window cannot be read.

    ``threshold_tokens`` also switches it on for cost: past that many
    deferrable schema tokens it is on whatever the window, since a large
    catalogue re-sent at every round costs more than its discovery round.

    ``catalogue`` is the real tool list, BEFORE the search infra tools are
    injected, so it reflects the deferrable surface only.
    """
    if mode is not None:
        return mode
    tokens = sum(estimate_tool_tokens(t) for t in catalogue if t.name not in pinned)
    if threshold_tokens is not None and tokens > threshold_tokens:
        return True
    if window:
        return tokens > window * threshold_pct / 100
    return len(catalogue) > threshold_count


def past_max_tools(declared: int, max_tools: int | None) -> bool:
    """Whether *declared* tools pass a provider's *max_tools*, the most it
    accepts in one request (RFC §6.4): ``None`` states none, never passed.

    Past it Tool Search is on for the turn, whatever its mode and thresholds,
    and a request that would still declare more is never made.
    """
    return max_tools is not None and declared > max_tools


def max_tools_refusal(provider: str, max_tools: int, declared: int) -> str:
    """Why a request that would declare *declared* tools is not made on a
    *provider* that accepts at most *max_tools* (RFC §6.4)."""
    return (
        f"{provider} accepts at most {max_tools} tools in one request; "
        f"the request declares {declared}"
    )


def discovery_names_taken(provider: str, max_tools: int, declared: int, taken: list[str]) -> str:
    """Why a turn of *declared* tools past *provider*'s *max_tools* cannot run
    under Tool Search: its own tools hold the discovery tools' names *taken*,
    which only a channel whose ``tool_search`` is off admits (RFC §6.4)."""
    names = ", ".join(f"'{name}'" for name in taken)
    return (
        f"{provider} accepts at most {max_tools} tools in one request, and the turn's "
        f"{declared} need Tool Search, whose {names} a tool of the turn already names"
    )
