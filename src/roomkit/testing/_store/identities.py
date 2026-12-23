"""Identity and address ownership (RFC §5.6 and §17.2)."""

from __future__ import annotations

from roomkit.core.exceptions import AddressLinkedError, IdentityNotFoundError
from roomkit.models.identity import Identity
from roomkit.store.base import ConversationStore

from ._common import ROOM, Check, binding, participant, refuses, room, same

NUMBER = "+15550100"
SECOND = "+15550101"


def _person(name: str = "alice", org: str | None = "acme", *addresses: str) -> Identity:
    return Identity(
        id=name,
        display_name=name.title(),
        organization_id=org,
        channel_addresses={"sms": list(addresses)} if addresses else {},
    )


async def _round_trip(store: ConversationStore) -> None:
    person = _person()
    same(await store.create_identity(person), person, "created identity")
    same(await store.get_identity(person.id), person, "stored identity")


async def _scoped_lookup(store: ConversationStore) -> None:
    for name, org in [("alice", "acme"), ("bob", "bank")]:
        await store.create_identity(_person(name, org))
        await store.link_address(name, "sms", NUMBER, org)
    for name, org in [("alice", "acme"), ("bob", "bank")]:
        same(
            await store.resolve_identity("sms", NUMBER, org),
            _person(name, org, NUMBER),
            "scoped address",
        )


async def _no_tenant_fallback(store: ConversationStore) -> None:
    await store.create_identity(_person("alice", "acme", NUMBER))
    same(await store.resolve_identity("sms", NUMBER), None, "tenant address")


async def _unscoped(store: ConversationStore) -> None:
    person = await store.create_identity(_person("alice", None, NUMBER))
    same(await store.resolve_identity("sms", NUMBER), person, "unscoped address")


async def _different_channel(store: ConversationStore) -> None:
    await store.create_identity(_person("alice", "acme", NUMBER))
    same(await store.resolve_identity("email", NUMBER, "acme"), None, "other channel")


async def _occupied_address(store: ConversationStore) -> None:
    original = await store.create_identity(_person("alice", "acme", NUMBER))
    await refuses(AddressLinkedError, store.create_identity(_person("bob", "acme", NUMBER)))
    same(await store.get_identity("bob"), None, "refused identity")
    same(await store.resolve_identity("sms", NUMBER, "acme"), original, "original owner")


async def _occupied_id(store: ConversationStore) -> None:
    original = await store.create_identity(_person())
    await refuses(IdentityNotFoundError, store.create_identity(_person("alice", "bank")))
    same(await store.get_identity("alice"), original, "identity in another organization")


async def _replaced_address(store: ConversationStore) -> None:
    await store.create_identity(_person("alice", "acme", NUMBER))
    replacement = await store.create_identity(_person("alice", "acme", SECOND))
    same(await store.resolve_identity("sms", NUMBER, "acme"), None, "old address")
    same(await store.resolve_identity("sms", SECOND, "acme"), replacement, "replacement address")


async def _no_organization_is_distinct(store: ConversationStore) -> None:
    a = await store.create_identity(_person("alice", "acme", NUMBER))
    b = await store.create_identity(_person("bob", None, NUMBER))
    same(await store.resolve_identity("sms", NUMBER), b, "unscoped owner")
    same(await store.resolve_identity("sms", NUMBER, "acme"), a, "scoped owner")


async def _atomic_replacement(store: ConversationStore) -> None:
    original = await store.create_identity(_person("alice", "acme", NUMBER))
    owner = await store.create_identity(_person("bob", "acme", SECOND))
    await refuses(AddressLinkedError, store.create_identity(_person("alice", "acme", SECOND)))
    same(await store.get_identity("alice"), original, "failed replacement")
    same(await store.resolve_identity("sms", NUMBER, "acme"), original, "previous address")
    same(await store.resolve_identity("sms", SECOND, "acme"), owner, "occupied address")


async def _empty_scope(store: ConversationStore) -> None:
    for name, stored, given in [("alice", None, ""), ("bob", "", None)]:
        await store.create_identity(_person(name, stored))
        await store.link_address(name, "sms", NUMBER, given)
        same(
            await store.resolve_identity("sms", NUMBER, stored),
            await store.get_identity(name),
            "empty scope",
        )
        await store.unlink_address(name, "sms", NUMBER, given)
        same(await store.resolve_identity("sms", NUMBER, stored), None, "unlinked empty scope")


async def _replace(store: ConversationStore) -> None:
    first = await store.create_identity(_person())
    new = first.model_copy(update={"display_name": "New name"})
    await store.create_identity(new)
    same(await store.get_identity(first.id), new, "replacement")


async def _link(store: ConversationStore) -> None:
    await store.create_identity(_person())
    for _ in range(2):
        await store.link_address("alice", "sms", NUMBER, "acme")
    same(
        await store.resolve_identity("sms", NUMBER, "acme"),
        _person("alice", "acme", NUMBER),
        "idempotent link",
    )


async def _cross_tenant_link(store: ConversationStore) -> None:
    await store.create_identity(_person())
    await refuses(IdentityNotFoundError, store.link_address("alice", "sms", NUMBER, "bank"))
    same(await store.get_identity("alice"), _person(), "refused link")


async def _release(store: ConversationStore) -> None:
    await store.create_identity(_person("alice", "acme", NUMBER))
    await store.create_identity(_person("bob"))
    await store.unlink_address("alice", "sms", NUMBER, "acme")
    await store.link_address("bob", "sms", NUMBER, "acme")
    same(
        await store.resolve_identity("sms", NUMBER, "acme"),
        _person("bob", "acme", NUMBER),
        "new owner",
    )


async def _unlink(store: ConversationStore) -> None:
    await store.create_identity(_person("alice", "acme", NUMBER))
    await store.unlink_address("alice", "sms", NUMBER, "acme")
    same(await store.resolve_identity("sms", NUMBER, "acme"), None, "unlinked address")
    same(await store.get_identity("alice"), _person(), "empty address list removed")


async def _unrelated_unlink(store: ConversationStore) -> None:
    owner = await store.create_identity(_person("alice", "acme", NUMBER))
    await store.create_identity(_person("bob"))
    await store.unlink_address("bob", "sms", NUMBER, "acme")
    same(await store.resolve_identity("sms", NUMBER, "acme"), owner, "unrelated unlink")


async def _cross_tenant_unlink(store: ConversationStore) -> None:
    owner = await store.create_identity(_person("alice", "acme", NUMBER))
    await refuses(IdentityNotFoundError, store.unlink_address("alice", "sms", NUMBER, "bank"))
    same(await store.resolve_identity("sms", NUMBER, "acme"), owner, "cross-tenant unlink")


async def _unknown(store: ConversationStore) -> None:
    same(await store.get_identity("missing"), None, "unknown identity")


async def _two_addresses(store: ConversationStore) -> None:
    await store.create_identity(_person())
    for number in [NUMBER, SECOND]:
        await store.link_address("alice", "sms", number, "acme")
    for number in [NUMBER, SECOND]:
        same(
            await store.resolve_identity("sms", number, "acme"),
            _person("alice", "acme", NUMBER, SECOND),
            "two addresses",
        )


async def _unknown_link(store: ConversationStore) -> None:
    await refuses(IdentityNotFoundError, store.link_address("missing", "sms", NUMBER))
    same(await store.resolve_identity("sms", NUMBER), None, "missing owner")


async def _retained_conversations(store: ConversationStore) -> None:
    await room(store)
    await store.create_identity(_person("alice", None, NUMBER))
    member = participant().model_copy(update={"identity_id": "alice", "external_id": NUMBER})
    channel = binding().model_copy(update={"participant_id": NUMBER})
    await store.add_participant(member)
    await store.add_binding(channel)
    await store.unlink_address("alice", "sms", NUMBER)
    same(await store.get_participant(ROOM, member.id), member, "previous participant")
    same(await store.get_binding(ROOM, "sms"), channel, "previous binding")


async def _unknown_unlink(store: ConversationStore) -> None:
    await refuses(IdentityNotFoundError, store.unlink_address("missing", "sms", NUMBER))


async def _conflicting_link(store: ConversationStore) -> None:
    owner = await store.create_identity(_person("alice", "acme", NUMBER))
    await store.create_identity(_person("bob"))
    await refuses(AddressLinkedError, store.link_address("bob", "sms", NUMBER, "acme"))
    same(await store.resolve_identity("sms", NUMBER, "acme"), owner, "address owner")
    same(await store.get_identity("bob"), _person("bob"), "unchanged newcomer")


CHECKS: tuple[Check, ...] = (
    _round_trip,
    _scoped_lookup,
    _no_tenant_fallback,
    _unscoped,
    _different_channel,
    _occupied_address,
    _occupied_id,
    _replaced_address,
    _no_organization_is_distinct,
    _atomic_replacement,
    _empty_scope,
    _replace,
    _link,
    _cross_tenant_link,
    _release,
    _unlink,
    _unrelated_unlink,
    _cross_tenant_unlink,
    _unknown,
    _two_addresses,
    _unknown_link,
    _retained_conversations,
    _unknown_unlink,
    _conflicting_link,
)
