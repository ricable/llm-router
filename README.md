# llm-router

Intelligent hybrid router for orchestrating local open-weights models (Gemma 4) and frontier reasoning models (Qwen 3.6), with a four-phase escalation architecture that balances cost, latency, and output quality.

## Architecture overview

```
┌─────────────────────────────────────────────────────────────┐
│                        HTTP Gateway                         │
│               FastAPI  /v1/chat/completions                 │
└────────────────────────────┬────────────────────────────────┘
                             │
                    ┌────────▼────────┐
                    │  HybridRouter   │
                    └────────┬────────┘
                             │
              ┌──────────────▼──────────────┐
              │     Stage A: Pre-Router      │
              │  signals.py – extract:       │
              │  • task type  • modality     │
              │  • token cnt  • difficulty   │
              │  • risk score • realtime flag│
              └──────────────┬──────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │          Stage B: Policy Engine      │
          │                                      │
          │  Phase 1 ──► Rule-Based Router       │
          │  Phase 2 ──► Semantic Intent Router  │
          │  Phase 3 ──► Cascade + Validation    │
          │  Phase 4 ──► Learned Utility Router  │
          └──────────────────┬──────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │            Model Dispatch            │
          │                                      │
          │  gemma-local       (vLLM / Ollama)   │
          │  gemma-local-vision                  │
          │  qwen-frontier     (OpenRouter)      │
          │  claude-fallback   (Anthropic)       │
          └──────────────────┬──────────────────┘
                             │
              ┌──────────────▼──────────────┐
              │     Logging Pipeline         │
              │  SQLite → Phase 4 training   │
              └─────────────────────────────┘
```

## Routing phases

| Phase | Module | Strategy | Latency overhead |
|-------|--------|----------|-----------------|
| 1 – Rules | `policy.py` | Deterministic token/modality/keyword rules | ~0 ms |
| 2 – Semantic | `semantic.py` | Embedding cosine-similarity intent classification | 20–50 ms |
| 3 – Cascade | `cascade.py` | Sequential validation + self-healing escalation | per-model RTT |
| 4 – Learned | `learned.py` | ML utility-score optimiser (logistic regression) | ~1 ms |

### Phase 1 – Rule-Based Router

Decision priority (highest → lowest):

1. **Context overflow** (`> 64K tokens`) → Qwen 3.6 (1M-token window)
2. **Non-text modality** (image/audio/video) → Gemma 4 vision checkpoint
3. **Realtime latency budget** → Gemma 4 local (~300 ms TTFT)
4. **Coding / Planning tasks** → Qwen 3.6 (Thinker-Talker CoT)
5. **High-risk structured output** → Qwen 3.6
6. **Default** (chat, RAG, extraction) → Gemma 4

### Phase 2 – Semantic Intent Router

Classifies prompts into four intent clusters via cosine similarity:

| Cluster | Target model | Example utterances |
|---------|-------------|-------------------|
| `coding` | Qwen 3.6 | "write a function", "debug this code" |
| `reasoning` | Qwen 3.6 | "compare trade-offs", "design the architecture" |
| `extraction` | Gemma 4 | "parse into JSON", "extract entities" |
| `chat` | Gemma 4 | "what is", "explain briefly" |

Falls back to Phase 1 rules when cosine similarity < 0.35.

### Phase 3 – Cascading Validation

Runs task-specific validators on the model output and escalates on failure:

| Task | Validator | Escalation trigger |
|------|-----------|-------------------|
| Coding | Python AST syntax check | `SyntaxError` |
| Extraction | Pydantic JSON schema check | Schema violation |
| RAG QA | Citation grounding check | No source cited |
| Planning | Step-count + tool-call check | < 2 steps or unknown tool |

On escalation the system sends the **failed output + error message** as correction context to the next-tier model (self-healing).

### Phase 4 – Learned Router

Trains a logistic-regression success predictor per model tier from accumulated request logs.

**Utility function:**

```
U(t, q) = α · P(success | t, q)  −  λ · normalised_cost(t)
                                  −  β · normalised_latency(t)
```

Default weights: `α=0.6`, `λ=0.2`, `β=0.2` (configurable via environment variables).

## Model economics

| Deployment | Cost / 1M tokens | Avg TTFT | Quality (MT-Bench) |
|-----------|-----------------|----------|-------------------|
| Frontier only (Qwen 3.6) | $8–$15 | 800–1200 ms | 9.2–9.5 |
| Local only (Gemma 4 31B) | $0 (post-hardware) | 200–400 ms | 8.5–8.8 |
| **Hybrid Router** | **$1.50–$2.50** | **350–500 ms** | **9.0–9.3** |

## Project structure

```
llm-router/
├── config/
│   ├── litellm_config.yaml   # LiteLLM proxy model list & fallback chains
│   └── router_config.yaml    # Router thresholds, utility weights, clusters
├── src/
│   └── llm_router/
│       ├── models.py          # Shared Pydantic data models
│       ├── signals.py         # Stage A: signal extraction
│       ├── policy.py          # Phase 1: rule-based router
│       ├── semantic.py        # Phase 2: semantic intent router
│       ├── validators.py      # Phase 3 helpers: task validators
│       ├── cascade.py         # Phase 3: cascading validation router
│       ├── learned.py         # Phase 4: utility-score learned router
│       ├── logging_pipeline.py# SQLAlchemy request logging
│       ├── router.py          # HybridRouter orchestrator
│       ├── main.py            # FastAPI application
│       └── agents/
│           ├── supervisor.py  # Supervisor agent (Qwen 3.6)
│           └── worker.py      # Worker agents (Gemma 4)
└── tests/
    ├── test_signals.py
    ├── test_policy.py
    ├── test_cascade.py
    └── test_learned.py
```

## Quick start

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env – set VLLM_API_BASE, OPENROUTER_API_KEY, etc.
```

### 3. Start local models

**vLLM (Gemma 4):**
```bash
vllm serve google/gemma-4-31b-it --port 8000
```

**Or Ollama:**
```bash
ollama run gemma4:31b
```

### 4. Run the router

```bash
# Default phase: rules
llm-router

# Or with uvicorn directly
uvicorn llm_router.main:app --host 0.0.0.0 --port 8080
```

### 5. Send a request

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Write a Python function to reverse a linked list"}]
  }'
```

The response includes a `_router` metadata block:

```json
{
  "choices": [{"message": {"content": "..."}}],
  "_router": {
    "phase": "rules",
    "selected_model": "qwen-frontier",
    "routing_confidence": 0.88,
    "reasoning": "Coding task detected; routing to Qwen 3.6...",
    "cascaded": false,
    "latency_ms": 843.2
  }
}
```

## Configuration

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ROUTER_PHASE` | `rules` | Active phase: `rules` \| `semantic` \| `cascade` \| `learned` |
| `ROUTER_ENABLE_CASCADE` | `false` | Always apply cascade validation regardless of phase |
| `ROUTER_LOG_DB` | `sqlite:///./router_logs.db` | SQLAlchemy DB URL for request logging |
| `ROUTER_UTILITY_ALPHA` | `0.6` | Phase 4 accuracy weight |
| `ROUTER_UTILITY_LAMBDA` | `0.2` | Phase 4 cost weight |
| `ROUTER_UTILITY_BETA` | `0.2` | Phase 4 latency weight |
| `VLLM_API_BASE` | `http://localhost:8000` | Local vLLM endpoint |
| `OPENROUTER_API_KEY` | – | OpenRouter API key (Qwen 3.6) |
| `ANTHROPIC_API_KEY` | – | Anthropic API key (Claude fallback) |

### Switching phases at runtime

Set `ROUTER_PHASE=semantic` and restart, or override per-request:

```json
{
  "model": "auto",
  "messages": [{"role": "user", "content": "..."}],
  "router_phase": "cascade"
}
```

## Phase 4 training

After accumulating ≥ 50 logged requests with validator outcomes:

```bash
curl -X POST http://localhost:8080/v1/router/retrain \
  -H "Content-Type: application/json" \
  -d '{"n_samples": 5000}'
```

## Monitoring

```bash
# Per-model stats (success rate, avg latency, cascade rate)
curl http://localhost:8080/v1/router/stats
```

## Running tests

```bash
pytest tests/ -v
```

## Supervisor-Worker agents

For complex multi-step tasks, use the `SupervisorAgent` directly:

```python
from llm_router.agents import SupervisorAgent

agent = SupervisorAgent(
    supervisor_model="openrouter/qwen/qwen3.6-plus-preview",
    worker_model="vllm/google/gemma-4-31b-it",
)
result = agent.run("Build a REST API for a todo list with CRUD operations and tests")
print(result["final_answer"])
```

The supervisor (Qwen 3.6) decomposes the task, workers (Gemma 4) execute each sub-task, and the supervisor verifies the assembled output.

## Rollout plan

| Phase | Timeline | Objective |
|-------|----------|-----------|
| 1 – Rules | Weeks 1–3 | Gateway + deterministic routing, basic fallbacks |
| 2 – Semantic | Weeks 4–6 | Intent classification, context pruning, logging |
| 3 – Cascade | Weeks 7–9 | Validators, self-healing, structured output reliability |
| 4 – Learned | Month 3+ | ML utility optimiser, threshold recalibration |