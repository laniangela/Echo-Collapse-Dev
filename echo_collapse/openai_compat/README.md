# Echo Collapse OpenAI-Compatible Gateway

This module exposes a minimal OpenAI-compatible surface for external callers such as Vapi.

Current routes:

- `GET /v1/models`
- `POST /v1/chat/completions`

Current capabilities:

- optional bearer auth via `EC_GATEWAY_TOKEN`
- non-streaming OpenAI-style JSON completions
- basic SSE streaming (`text/event-stream`) with `data: ...` chunks and `data: [DONE]`

Current limits:

- not full OpenAI parity
- no end-to-end tool-call execution yet
- streaming is chunked final-text SSE, not true token streaming

Deployment notes:

- expose the app behind a public host and point clients at `https://<host>/v1`
- current Cloudflare base URL: `https://ec.socratic-systems.com/v1`
- verify SSE through the real proxy/ingress path
- set `EC_HOST=0.0.0.0` when binding for public/container use

Smoke test:

```bash
python3 scripts/smoke_openai_gateway.py --base-url http://127.0.0.1:8000/v1
```
