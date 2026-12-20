# motion and ardy: motion models

Two servers generate character motion. Their requests and answers carry tensors as base64, so `cpipe` is useful only to inspect them. Real requests go through the Python clients.

Full references: `cpipe motion get_help`, `cpipe ardy get_help`.

## Start the servers

Neither is in `cpipe --serve`. Both take an optional config as JSON:

```bash
python -m named_pipes.motion.launch > /tmp/motion.log 2>&1 &        # a stub: loads no model
python -m named_pipes.ardy.launch '{"device": "mps"}' > /tmp/ardy.log 2>&1 &
```

- `motion` is the shared interface every motion model answers. The bundled server is a stub with a 7-joint skeleton, for tests and for writing clients. Needs `numpy`.
- `ardy` serves ARDY motion-diffusion forward passes and keeps no state between calls. It needs the `ardy` package, which is not on PyPI and must be installed separately. Config: `model` (one the model registry lists, see `cpipe --models ardy`; a local checkpoint folder needs `"allow_unvetted": true`) and `device`.

## What cpipe can do

```bash
cpipe motion ping
cpipe motion motion_info         # skeleton, fps and what the model accepts
cpipe ardy model_info            # dimensions a client needs
cpipe ardy get_state
cpipe motion stop
```

## Generating motion

Use the Python clients, which encode and decode the tensors:

- `from named_pipes.motion import MotionClient` for `synthesize` (prompt, context poses, pose constraints, `num_frames`).
- `from named_pipes.ardy import ArdyClient` for `tokenize`, `detokenize`, `requantize` and `denoise`.

A request the model cannot honour is answered with an `error` event and generates nothing; `get_help` lists the refusals.
