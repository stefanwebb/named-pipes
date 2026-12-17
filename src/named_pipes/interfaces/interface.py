"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from pydantic import BaseModel, Field


class ArgSpec(BaseModel):
    """A single command argument or event field."""

    name: str
    description: str
    type: str = "str"
    required: bool = True
    default: str | None = None


#: ``CommandSpec.reply`` for a command the server does not answer.
NO_REPLY = ""


class CommandSpec(BaseModel):
    """A command a server accepts."""

    name: str
    description: str
    args: list[ArgSpec] = Field(default_factory=list)
    #: The event that answers this command, sent to the caller alone. A
    #: client waiting for the answer can then tell it from the broadcasts
    #: (``state_changed``, transcripts, playback) that arrive in between.
    #: ``"state_changed"`` for a command answered only by a change of state,
    #: ``NO_REPLY`` for one that is not answered, ``None`` when not declared.
    #: A failed command is answered with ``error`` instead.
    reply: str | None = None
    #: The events that end the job this command starts; empty for a command
    #: that starts none. The ``reply`` then carries the job's ``job_id``, and
    #: the job's last event to the caller is one of these, with that
    #: ``job_id``. A client that wants the job's result waits for it.
    ends_with: list[str] = Field(default_factory=list)


class EventSpec(BaseModel):
    """An event a server emits."""

    name: str
    description: str
    fields: list[ArgSpec] = Field(default_factory=list)
    #: The event also carries fields that are not listed, which differ from
    #: one server to the next (``config``).
    extra_fields: bool = False


class Interface(BaseModel):
    """Describes a disjoint set of commands and events.

    A server typically implements multiple interfaces. For example, a chat
    server implements both BASE and CHAT.
    """

    name: str
    description: str
    commands: list[CommandSpec] = Field(default_factory=list)
    events: list[EventSpec] = Field(default_factory=list)
