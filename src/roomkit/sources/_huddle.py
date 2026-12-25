"""Load the optional parser only when used by a Buzz voice application."""

from roomkit._provider_migration import require_voice_transport

with require_voice_transport("buzz"):
    from roomkit_providers.voice import KIND_HUDDLE_STARTED, huddle_announcement_parser

__all__ = ["KIND_HUDDLE_STARTED", "huddle_announcement_parser"]
