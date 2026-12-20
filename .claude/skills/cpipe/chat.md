# chat: the local LLM

The `chat` server runs a local language model.

Full reference: `cpipe chat get_help`.

## Start the server

```bash
cpipe --serve chat > /tmp/chat.log 2>&1 &
cpipe --serve chat --chat-json '{"model": "mlx-community/Qwen3.5-2B-OptiQ-4bit"}' > /tmp/chat.log 2>&1 &
cpipe chat get_state             # loading, then idle
cpipe chat get_config            # the loaded model and backend
```

- Packages: `pip install "named-pipes[llm]"`. The default backend is MLX-LM on macOS and vLLM on Linux.
- `--chat-json` takes any `ChatConfig` field: `model`, `backend` (`mlx_lm`, `vllm`, `transformers`), `backend_kwargs` (e.g. `{"max_tokens": 4096}`) and `template_kwargs`.
- A reasoning model streams its scratchpad unless told not to: `--chat-json '{"template_kwargs": {"enable_thinking": false}}'`.

## Ask

`messages` follows the OpenAI chat format: a list of `{"role": "system" | "user" | "assistant", "content": "..."}`.

```bash
cpipe chat chat -j '{"messages": [{"role": "user", "content": "Tell me a joke"}]}'
cpipe chat chat_blocking -t 120 -j '{"messages": [{"role": "user", "content": "Tell me a joke"}]}'
```

- `chat` streams: tokens print as they arrive, and the command ends after the last one. The `-t` timeout applies to the gap between tokens, so a long answer is fine.
- `chat_blocking` prints the whole reply at once. Nothing arrives until generation finishes, so raise `-t` well above the default 5 seconds.
- The server keeps no history. Send the whole conversation in `messages` each time.
- Build the JSON with a tool rather than by hand when the content has quotes or newlines, for example `-j "$(jq -n --arg c "$TEXT" '{messages: [{role: "user", content: $c}]}')"`.
