# Motion server (stub)

A server of the `motion` interface that loads no model, for tests and for
client authors. Every motion model served here answers the same two commands.

## Poses

A pose is a root position `[3]` plus one unit XYZW quaternion per joint
`[J,4]`, in `joint_names` order. Each quaternion is relative to the joint's
parent; the root's is its world rotation. The world is right-handed with +Y
up, in metres. Frames are at `fps`.

Tensors are `{"b64": ..., "shape": [...], "dtype": "float32"}`.

## Commands

| Command | Args | Reply event |
|---|---|---|
| `motion_info` | — | `motion_info` — skeleton, fps and what the model accepts |
| `synthesize` | optional `prompt`, `context_root_positions` `[C,3]`, `context_rotations` `[C,J,4]`, `constraints`, `num_frames` | `synthesized` — `num_frames`, `root_positions` `[F,3]`, `rotations` `[F,J,4]`, `foot_contacts` `[F,feet]`, `elapsed_ms` |

A `pose` constraint is `{"kind": "pose", "root_positions": [K,3],
"rotations": [K,J,4], "frame": f}`; pose k lands on frame `f + k`. Without
`frame` the model chooses when (only when `free_timing` is true; at most one
such constraint, and no `num_frames` with it).

Any command may carry a `req_id`, echoed on its reply and on `error`.

## Refusals

A request the model cannot honour is answered with `error` (`cmd`,
`message`) and generates nothing. Checked in this order, first one reported:
a prompt without text support; half a context; a misshapen context; too few
or too many context poses; `constraints` not a list of objects; an unaccepted
`kind`; a missing, misshapen or empty pose; a `frame` that is not an int
≥ 0; a missing `frame` without `free_timing`; more than one missing `frame`;
`num_frames` with an untimed constraint; `num_frames` out of range; a `frame`
outside `pose_frames`; two timed constraints covering a common frame.
A field sent as `null` counts as absent.

## The stub

7 joints (`pelvis`, `spine`, `head`, `left_hip`, `left_foot`, `right_hip`,
`right_foot`), 30 fps, 1 to 300 frames, 30 by default. It starts from the
last context pose (or the T pose at the origin), interpolates toward each
constrained pose and holds the last one. The prompt has no effect; both feet
are always in contact.

## Launch

```bash
python -m named_pipes.motion.launch
python -m named_pipes.motion.launch '{"text": false, "max_context_poses": 4, "pose_frames": [10, 20]}'
```

Config fields: `name` (default `motion`), `text` (`true`),
`min_context_poses` (`0`), `max_context_poses` (`16`), `constraint_kinds`
(`["pose"]`), `free_timing` (`true`), `pose_frames` (`null`: any frame).
