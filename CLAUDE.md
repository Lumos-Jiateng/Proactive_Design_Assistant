# CLAUDE.md

Project context for Claude Code. Lives at the root of `Proactive_Design_Assistant`.
This is a **starter** file — run `/init` to let Claude Code scan the tree and
expand the sections marked _(to expand)_, then refine over time.

## Project overview

Research codebase for a **Proactive Design Assistant**. Current focus: baseline
agents that take a design brief and produce a target image / poster, plus the
data + taxonomy used to drive and evaluate them.

## Repository layout

```
Proactive_Design_Assistant/
├── Agent_Baseline/
│   └── Single_Round_Image_Gen/     # single-round (one user turn -> final poster) baseline
├── Data_Creation/
│   └── design_taxonomy.json        # design briefs / queries that drive the agents
└── ...                             # (to expand: other subprojects — let /init map these)
```

_(to expand: list and one-line each remaining top-level folder.)_

## Subproject: Agent_Baseline/Single_Round_Image_Gen

Single-round image-generation baseline. Pipeline: `query -> (text model expands
brief into a detailed poster prompt) -> image model renders -> save PNG + meta`.

Key files:
- `run.py` — CLI entrypoint
- `agent.py` — `SingleRoundImageAgent` (expand → render → save)
- `llm_client.py` — proxy client (`chat`, `generate_image`), endpoint failover, image-response parsing
- `taxonomy.py` — load `design_taxonomy.json`, extract a query by index
- `config.py` — endpoints, models, key (from env/.env)
- `mock_client.py` — offline stand-in for `--dry-run`

Run the baseline on the first taxonomy query:
```bash
cd Agent_Baseline/Single_Round_Image_Gen
pip install -r requirements.txt
python run.py --taxonomy ../../Data_Creation/design_taxonomy.json --index 0
```
Offline wiring check (no network): `python run.py --dry-run`
Outputs land in `Single_Round_Image_Gen/outputs/` (`poster_NNN.png` + `.meta.json`).

## LLM proxy (shared across agents)

OpenAI-compatible LiteLLM-style gateway. Image models are called via
`/v1/chat/completions` with `modalities: ["image","text"]`; the image returns as
a `data:image/...;base64,...` URL (in `message.images[]`, `message.image`, inline
in `message.content`, or via `/v1/images/generations` `b64_json`).

- Primary: `https://pluto-prod-hawang-llm-proxy-2026-0-0-4000.or2.colligo.dev/`
- Mirror:  `https://pluto-prod-hawang-llm-proxy-2026-2-0-4000.or2.colligo.dev/`

Models available on the proxy:

**Claude family:** `claude-haiku-4.5`, `claude-opus-4.5`, `claude-opus-4.6`, `claude-opus-4.7`,
`claude-opus-4.8`, `claude-sonnet-4.5`, `claude-sonnet-4.6`

**GPT family:** `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano`, `gpt-4o`, `gpt-4o-mini`,
`gpt-5`, `gpt-5-chat`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro`,
`gpt-5.1`, `gpt-5.2`, `gpt-5.2-chat`, `gpt-5.2-codex`,
`gpt-5.3-chat`, `gpt-5.3-codex`,
`gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.4-pro`, `gpt-5.5`

**GPT image:** `gpt-image-1`, `gpt-image-1-mini`, `gpt-image-1.5`, `gpt-image-2`

**Gemini family:** `gemini-2.5-flash`, `gemini-2.5-flash-image`, `gemini-2.5-flash-lite`,
`gemini-2.5-pro`, `gemini-3-pro-image-preview`, `gemini-3-pro-preview`,
`gemini-3.1-flash-image-preview`, `gemini-3.1-flash-lite-preview`,
`gemini-3.1-pro-preview`, `gemini-3.5-flash`

**Other:** `deepseek-r1`, `gemma-4-31B-it`, `gpt-oss-120b`, `gpt-oss-20b`,
`llama-3-1-8b`, `llama-3-2-90b-vision`, `llama-3-3-70b`, `o4-mini`,
`qwen-3.5-397b-a17b-FP8`,
`vertex_ai/veo-3.1-fast-generate-001`, `vertex_ai/veo-3.1-generate-001`

**Embeddings:** `text-embedding-3-large`, `text-embedding-3-small`

Image-capable (chat completions with `modalities: ["image","text"]`):
`gemini-2.5-flash-image` (≤2K), `gemini-3-pro-image-preview` (4K),
`gemini-3.1-flash-image-preview` (4K), `gpt-image-1`, `gpt-image-1.5`, `gpt-image-2`

Defaults: text = `gpt-5.4`, image = `gemini-3-pro-image-preview`.

## Secrets

**Never hard-code the proxy API key in tracked files or in this CLAUDE.md.**
It lives in `Agent_Baseline/Single_Round_Image_Gen/.env` (git-ignored). To add a
new agent, copy `.env.example`, fill in `LLM_PROXY_API_KEY`, and read it via
`config.py`. The key is budget-limited and expiring — rotate it if it leaks.

## Conventions _(to expand)_

- Python; keep new agents self-contained with their own `run.py` + `config.py`.
- Reuse `llm_client.ProxyClient` rather than re-implementing proxy calls.
- Write generated artifacts to a per-agent `outputs/` (git-ignored), with a
  sibling `*.meta.json` capturing query, expanded prompt, model, and timing.

## Notes for Claude Code

- After `/init`, expand the _(to expand)_ sections by exploring the tree.
- The proxy is reachable from this machine's network (unlike the web chat sandbox),
  so running `run.py` here generates real images.
- If a `taxonomy.py` run can't find a query, the schema field names differ —
  update `QUERY_FIELDS` / `LIST_KEYS` at the top of that file to match
  `design_taxonomy.json`.
