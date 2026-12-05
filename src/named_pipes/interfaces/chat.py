"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

CHAT = Interface(
    name="chat",
    description="LLM chat — streaming and blocking inference over a named pipe.",
    commands=[
        CommandSpec(
            name="chat",
            reply="token",
            description="Stream an LLM response; emits token events, the last with done=true.",
            args=[
                ArgSpec(
                    name="messages",
                    description='List of {"role": ..., "content": ...} message dicts.',
                    type="list",
                    default='[{"role":"user", "content":"Hello!"}]',
                )
            ],
        ),
        CommandSpec(
            name="chat_blocking",
            reply="reply",
            description="Run inference synchronously and return a single reply event.",
            args=[
                ArgSpec(
                    name="messages",
                    description='List of {"role": ..., "content": ...} message dicts.',
                    type="list",
                    default='[{"role":"user", "content":"Hello!"}]',
                )
            ],
        ),
    ],
    events=[
        EventSpec(
            name="token",
            description="A streamed chunk of an in-progress chat response.",
            fields=[
                ArgSpec(
                    name="text", description="Chunk text; empty on the final event."
                ),
                ArgSpec(
                    name="done",
                    description="True on the final event of the stream.",
                    type="bool",
                ),
            ],
        ),
        EventSpec(
            name="reply",
            description="Complete reply returned by chat_blocking.",
            fields=[ArgSpec(name="text", description="Full reply text.")],
        ),
    ],
)
