"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The ``models`` interface: what a server may load, from the model registry.
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

MODELS = Interface(
    name="models",
    description=(
        "The model registry — the models and components this server may load, "
        "each with its pinned revision, licence and vetting status, and the "
        "ones it has loaded."
    ),
    commands=[
        CommandSpec(
            name="list_models",
            reply="models",
            description="List the server's entries of the model registry.",
        ),
    ],
    events=[
        EventSpec(
            name="models",
            description="Response to list_models.",
            fields=[
                ArgSpec(
                    name="models",
                    description=(
                        "The registry entries: slot, alias, model, source, "
                        "revision, license, status (builtin, vetted, "
                        "experimental or deprecated) and the entry's other "
                        "fields. A server may add fields of its own."
                    ),
                    type="list",
                ),
                ArgSpec(
                    name="current",
                    description=(
                        "The alias in use. A server that loads several "
                        "(the STT pipeline) sends a map of slot to alias. "
                        "null for an unlisted model loaded with allow_unvetted."
                    ),
                    type="any",
                    required=False,
                ),
            ],
        ),
    ],
)
