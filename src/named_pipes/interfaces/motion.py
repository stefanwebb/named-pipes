"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

_TENSOR = "tensor"  # {"b64": <base64 float32>, "shape": [...], "dtype": "float32"}

MOTION = Interface(
    name="motion",
    description=(
        "Motion synthesis, the same for every motion model: motion_info describes the "
        "skeleton and what the model accepts, and synthesize returns the next frames from "
        "optional context poses, an optional prompt and optional pose constraints. "
        "A pose is a root position [3] plus one unit XYZW quaternion per joint [J,4], in "
        "joint_names order; each quaternion is relative to the joint's parent, and the "
        "root's is its world rotation. The world is right-handed with +Y up, in metres, "
        "and frames are at fps. Tensor arguments and fields are objects of the form "
        '{"b64": <base64 of little-endian float32>, "shape": [...], "dtype": "float32"}.'
    ),
    commands=[
        CommandSpec(
            name="motion_info",
            reply="motion_info",
            description=(
                "Request the skeleton, the frame rate and what the model accepts: text, "
                "context poses, constraint kinds and the number of frames."
            ),
        ),
        CommandSpec(
            name="synthesize",
            reply="synthesized",
            description=(
                "Generate the next frames. Every argument is optional; a request the "
                "model cannot honour is answered with error and generates nothing."
            ),
            args=[
                ArgSpec(
                    name="prompt",
                    description="Text describing the motion; only when motion_info.text is true.",
                    type="str",
                    required=False,
                ),
                ArgSpec(
                    name="context_root_positions",
                    description="Root positions of the poses the motion continues from [C,3].",
                    type=_TENSOR,
                    required=False,
                ),
                ArgSpec(
                    name="context_rotations",
                    description="Joint rotations of the context poses [C,J,4].",
                    type=_TENSOR,
                    required=False,
                ),
                ArgSpec(
                    name="constraints",
                    description=(
                        'List of constraint objects. The pose kind has kind="pose", '
                        "root_positions [K,3], rotations [K,J,4] and an optional int "
                        "frame: pose k is placed at frame+k. Without frame the model "
                        "chooses when to reach the poses (only when free_timing is true)."
                    ),
                    type="list",
                    required=False,
                ),
                ArgSpec(
                    name="num_frames",
                    description="Frames to generate, min_frames..max_frames; model default when omitted.",
                    type="int",
                    required=False,
                ),
            ],
        ),
    ],
    events=[
        EventSpec(
            name="motion_info",
            description="Response to motion_info.",
            fields=[
                ArgSpec(
                    name="model_name", description="Loaded model name.", type="str"
                ),
                ArgSpec(name="skeleton", description="Skeleton name.", type="str"),
                ArgSpec(
                    name="fps", description="Frame rate of the motion.", type="float"
                ),
                ArgSpec(
                    name="joint_names",
                    description="Joint names, in the order of every rotations tensor.",
                    type="list",
                ),
                ArgSpec(
                    name="joint_parents",
                    description="Index of each joint's parent, -1 for the root.",
                    type="list",
                ),
                ArgSpec(
                    name="joint_offsets",
                    description="Each joint's offset from its parent in the rest pose, metres [J,3].",
                    type=_TENSOR,
                ),
                ArgSpec(
                    name="tpose_rotations",
                    description="Joint rotations of the T pose [J,4].",
                    type=_TENSOR,
                ),
                ArgSpec(
                    name="foot_contact_joints",
                    description="Names of the joints foot_contacts reports on.",
                    type="list",
                ),
                ArgSpec(
                    name="text",
                    description="Whether synthesize accepts a prompt.",
                    type="bool",
                ),
                ArgSpec(
                    name="min_context_poses",
                    description="Fewest context poses synthesize accepts.",
                    type="int",
                ),
                ArgSpec(
                    name="max_context_poses",
                    description="Most context poses synthesize accepts.",
                    type="int",
                ),
                ArgSpec(
                    name="constraint_kinds",
                    description='Constraint kinds synthesize accepts, e.g. ["pose"].',
                    type="list",
                ),
                ArgSpec(
                    name="free_timing",
                    description="Whether a pose constraint may leave out frame.",
                    type="bool",
                ),
                ArgSpec(
                    name="min_frames",
                    description="Smallest num_frames accepted.",
                    type="int",
                ),
                ArgSpec(
                    name="max_frames",
                    description="Largest num_frames accepted.",
                    type="int",
                ),
            ],
        ),
        EventSpec(
            name="synthesized",
            description="Response to synthesize.",
            fields=[
                ArgSpec(
                    name="num_frames", description="Frames generated (F).", type="int"
                ),
                ArgSpec(
                    name="root_positions",
                    description="Root position of each frame [F,3].",
                    type=_TENSOR,
                ),
                ArgSpec(
                    name="rotations",
                    description="Joint rotations of each frame [F,J,4].",
                    type=_TENSOR,
                ),
                ArgSpec(
                    name="foot_contacts",
                    description="Contact of each foot_contact_joints joint per frame, 0..1 [F,len(foot_contact_joints)].",
                    type=_TENSOR,
                ),
                ArgSpec(
                    name="elapsed_ms",
                    description="Time the model took, in milliseconds.",
                    type="float",
                ),
            ],
        ),
        EventSpec(
            name="error",
            description="A command failed or was refused; nothing was generated.",
            fields=[
                ArgSpec(
                    name="cmd",
                    description="Command that failed.",
                    type="str",
                    required=False,
                ),
                ArgSpec(
                    name="message",
                    description="Human-readable failure description.",
                    type="str",
                ),
            ],
        ),
    ],
)
