# named_pipes.motion

The `motion` interface (`named_pipes.interfaces.motion`): one way to drive
every motion model. `motion_info` describes the skeleton and what the model
accepts; `synthesize` returns the next frames from optional context poses, an
optional prompt and optional pose constraints.

Install the extra for numpy: `pip install -e ".[motion]"`.

## Modules

| Module | What it holds |
|---|---|
| `serving.py` | What every motion server shares: `MotionInfo`, `PoseConstraint`, `MotionRequest`, `Motion`, the `MotionBackend` protocol, `MotionRefusal`, `parse_synthesize` (every refusal, in a fixed order) and `add_motion_handlers(server, backend)` |
| `stub.py` | `MotionStubConfig`, `StubMotionBackend` (a 7-joint skeleton that interpolates between the poses it is given) and `MotionStubServer` |
| `launch.py` | `python -m named_pipes.motion.launch ['<config json>']` |
| `client.py` | `MotionClient` (blocking) and `MotionError` |
| `HELP.md` | Served by `get_help` |

The tensor codec is `named_pipes.tensors`, shared with `named_pipes.ardy`.

## Serving a model

```python
from named_pipes.motion import add_motion_handlers
from named_pipes.tools.server import ToolServer


class MyMotionServer(ToolServer):
    def __init__(self, backend):
        super().__init__("motion", description="My motion model")
        add_motion_handlers(self, backend)

    def _list_interfaces(self):
        return ["base", "motion"]  # the helper does not add it
```

The backend answers `motion_info()`, `load_error`, `pose_frames()` and
`synthesize(request)`. `parse_synthesize` has already refused anything the
backend's `motion_info()` rules out; the backend may still raise
`MotionRefusal`. The handlers run on the listener thread.

## Usage

```python
from named_pipes.motion import MotionClient

with MotionClient() as client:
    info = client.motion_info()
    motion = client.synthesize(num_frames=30)
    motion.root_positions  # [30, 3]
    motion.rotations       # [30, J, 4]
```

See `docs/servers/motion.mdx` for the pose convention and every refusal.
