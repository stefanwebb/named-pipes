"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

BASE = Interface(
    name="base",
    description=(
        "Built-in commands available on every ToolServer. Any command may carry "
        "a req_id, which the server echoes in the events that answer it."
    ),
    commands=[
        CommandSpec(
            name="get_config",
            reply="config",
            description="Request the server's current configuration.",
        ),
        CommandSpec(
            name="get_description",
            reply="description",
            description="Request the one-line description of the tool.",
        ),
        CommandSpec(
            name="get_help", reply="help", description="Request the full help text."
        ),
        CommandSpec(
            name="get_interface",
            reply="interface",
            description="Request the full Interface definition for a named interface the server implements.",
            args=[
                ArgSpec(
                    name="name",
                    description="Interface name to retrieve.",
                    required=False,
                    default="base",
                )
            ],
        ),
        CommandSpec(
            name="get_state",
            reply="state",
            description="Request the current server state.",
        ),
        CommandSpec(
            name="list_interfaces",
            reply="interfaces",
            description="Request the list of interfaces the server implements.",
        ),
        CommandSpec(
            name="ping",
            reply="pong",
            description="Health check — server responds with a pong event.",
        ),
        CommandSpec(
            name="stop",
            reply="state_changed",
            description="Shut the server down gracefully.",
        ),
    ],
    events=[
        EventSpec(
            name="config",
            description=(
                "Response to get_config. The configuration keys are the event's "
                "own fields, and differ from one server to the next."
            ),
            extra_fields=True,
        ),
        EventSpec(
            name="description",
            description="Response to get_description.",
            fields=[
                ArgSpec(name="description", description="One-line description string.")
            ],
        ),
        EventSpec(
            name="help",
            description="Response to get_help.",
            fields=[ArgSpec(name="help", description="Full help text.")],
        ),
        EventSpec(
            name="interface",
            description="Response to get_interface.",
            fields=[
                ArgSpec(
                    name="interface",
                    description="The Interface definition: name, description, commands and events.",
                    type="dict",
                )
            ],
        ),
        EventSpec(
            name="interfaces",
            description="Response to list_interfaces.",
            fields=[
                ArgSpec(
                    name="interfaces",
                    description="List of interface names the server implements.",
                    type="list",
                )
            ],
        ),
        EventSpec(
            name="error",
            description=(
                "A command failed: it is unknown, its arguments are wrong, or its "
                "handler raised. Sent to the caller alone."
            ),
            fields=[
                ArgSpec(name="message", description="What went wrong."),
                ArgSpec(
                    name="cmd",
                    required=False,
                    description="The command that failed, when its handler raised.",
                ),
            ],
        ),
        EventSpec(name="pong", description="Response to ping."),
        EventSpec(
            name="state",
            description="Response to get_state.",
            fields=[ArgSpec(name="state", description="Current state value.")],
        ),
        EventSpec(
            name="state_changed",
            description="Broadcast when the server state changes.",
            fields=[ArgSpec(name="state", description="New state value.")],
        ),
    ],
)
