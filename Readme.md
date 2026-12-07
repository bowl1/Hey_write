# ✨ HeyWrite - Automatic Template Selection from Your Own Library

HeyWrite finds the right template in your template library for whatever you need to write. Describe the task in plain words, for example "weekly report for the payments project", and HeyWrite picks the best-matching template and drafts on top of its structure. The template stays the source of truth: every revision is checked against it, and the changes are traced so you can see exactly what moved.

Template selection is handled as a retrieval and decision problem, not left to a prompt:

- **Hybrid retrieval**: semantic search (pgvector) and keyword search (BM25) rank candidate templates together, and the trace shows each candidate's scores and matched terms.
- **Confidence gate**: if the best match falls below a minimum score, HeyWrite says no template fits instead of forcing one.
- **Ask when it's close**: if several templates score almost the same, you choose which one to start from.
- **Template-faithful drafting**: a LangGraph agent drafts from the chosen template, and an evaluator checks the result against it before it is accepted.

---

## 🌐 Live Demo

- https://hey-write.vercel.app/

---

## 📸 Screenshots

### Web Demo

https://github.com/user-attachments/assets/bca2437f-75ee-4b74-9d54-91a74065c3bc

### Web UI

<img src="images/web0.png" alt="Web UI 0" width="1000">

#### 📄 User Case: Project Weekly Report
<div style="display: flex; gap: 10px; flex-wrap: wrap;">
 <img src="images/web0-1.png" alt="Web UI 0-1" width="1000">
  Template Library
  <img src="images/web1.png" alt="Web UI 1" width="1000">
  Template Library
  <img src="images/web3.png" alt="Web UI 3" width="1000">
  Agent trace & Evaluation
    <img src="images/web2.png" alt="Web UI 2" width="1000">
</div>

#### ⚠️ No Matched Template (using "Generate with templates" button)
<div style="display: flex; gap: 10px; flex-wrap: wrap;">
  <img src="images/web4.png" alt="Web UI 4" width="1000">
   Agent trace & Evaluation
  <img src="images/web5.png" alt="Web UI 4" width="1000">
</div>

#### langfuse trace
<img src="images/langfuse-tracing.png" alt="Web UI 4" width="1000">
---

## 🚀 Features

-  Choose and generate writing drafts base on the template you saved in the library
- Choose between two generation modes:
    - Generate with templates: AI automatically matches your input to a relevant predefined template using hybrid retrieval (semantic search + BM25)
    - Generate something wild: Freely generate content without relying on templates
- Your intent is automatically matched to the most relevant template using hybrid retrieval (semantic search + BM25).
- If no suitable template is found, the app suggests using wild mode for freeform generation.

- Use without signing in: generate and revise drafts using public templates. Guest conversations stay in the current page and are lost on refresh.
- Sign in to save and reopen conversations in your account.
- Maintains multi-turn conversation history
- Revisit previous results and modify based on that
- Summarize and highlight the changes made between the previous version and the newly generated content
- Control tone and style: Formal, Casual, Polite Push, Concise & Direct, Humorous, or Creative

---

## ⚙️ Tech Stack

| Category        | Technology                            |
|----------------|----------------------------------------|
| **Frontend**    | React + TypeScript (deployed via Vercel)|
| **Backend**     | FastAPI (deployed on Azure Container Apps) |
| **AI Model**    | DeepSeek Chat API                     |
| **Embedding**   | OpenAI Embeddings (`text-embedding-3-small`)  |
| **Template Store**| Postgres                             |
| **Vector Store**| pgvector                              |
| **Agent Framework**| LangGraph controlled agent loop + LangChain model adapters |
| **Observability** | Langfuse — agent traces, model calls, evaluation results, token usage, and latency |
| **Deployment**  | Azure Container Apps + Azure Container Registry + Docker + GitHub Actions |
---


## 📂 Architecture Overview

### System Architecture

The frontend runs on Vercel, which forwards `/api/*` requests to the FastAPI backend on Azure Container Apps. Supabase continues to provide authentication and PostgreSQL with pgvector.

The [GitHub Actions workflow](.github/workflows/deploy-backend.yml) runs regression tests and production database migrations before calling the [Azure deployment script](scripts/deploy-azure.sh). Docker builds the backend image on the GitHub runner, pushes it to Azure Container Registry, and deploys a new Container Apps revision. GitHub authenticates to Azure through OIDC. The script checks revision readiness and public endpoints, and attempts a rollback if deployment checks fail. Authenticated database access and model generation require separate verification.

The React client can generate and revise drafts without signing in. Guest runs use bundled public templates and client-supplied conversation context, without reading or writing account sessions or personal memory. Signing in enables saved conversations and private workspace features. The React client uses Supabase for sign-in and sends the access token to FastAPI. Private API requests resolve the workspace from the verified user; database transactions apply that identity through `app.tenant_id` and forced row-level security (RLS).

```mermaid
flowchart TB
    User["User"] --> UI["React + TypeScript UI<br/>Vercel"]
    UI <-->|"Sign-in and access token"| Auth["Supabase Auth"]
    UI <--> Local["Browser localStorage<br/>Current session ID"]

    subgraph Backend["FastAPI backend · Azure Container Apps"]
        API["Private API<br/>/agent/run · /agent/sessions<br/>/agent/session/:id · /templates · /workspace"]
        Tenant["Authentication and tenant context<br/>Verified user ID → workspace"]
        Public["GET /public/templates<br/>No authentication required"]
        Graph["LangGraph writing agent<br/>Rule-based planner, tools, evaluator"]
        Templates["Template service<br/>Hybrid retrieval and indexing"]
        Store["Session and run store<br/>Accepted-draft persistence"]
        DBAccess["Database access<br/>Runtime role checks + transaction tenant ID"]
        Files["Bundled public templates<br/>templates/*.json"]
        Callbacks["Optional Langfuse callbacks"]
    end

    UI <-->|"JSON + Bearer token"| API
    UI <-->|"Anonymous template browsing"| Public
    API --> Tenant
    Tenant -->|"Validate token via /auth/v1/user"| Auth
    Tenant --> Graph
    Tenant --> Templates
    Tenant --> Store
    Graph --> Templates
    Graph --> Store
    Public --> Files
    Templates --> Files
    Templates --> DBAccess
    Store --> DBAccess

    subgraph Database["PostgreSQL + pgvector · heywrite schema"]
        PrivateDB[("Tenant-scoped tables · forced RLS<br/>templates + embeddings<br/>agent_sessions · agent_runs · messages")]
        Cache[("Shared public embedding cache<br/>default_template_vectors")]
    end

    DBAccess <--> PrivateDB
    DBAccess <--> Cache
    Templates <-->|"Query and template embeddings"| OpenAI["OpenAI Embeddings<br/>text-embedding-3-small"]
    Graph <-->|"Drafting, revision, optional LLM judge<br/>LangChain adapters"| DeepSeek["DeepSeek Chat API"]
    Graph -.-> Callbacks
    Callbacks -.-> Langfuse["Langfuse<br/>Traces, evaluations, token usage, latency"]
```

Public template content comes from version-controlled JSON files, with embeddings cached in PostgreSQL. Private template vectors are searched with pgvector; public vector similarity and BM25 keyword scores are computed in the backend before merging and ranking candidates. The browser accesses application data through FastAPI.

### AI Workflow

`POST /agent/run` accepts three actions: `new_task` (Generate with Template), `continue_editing` (Continue Editing), and `wild` (Generate something wild). The planner is deterministic: it routes by action and current state, with a maximum of five tool steps per run.

```mermaid
flowchart TD
    Request["POST /agent/run<br/>Intent, action, style, language, session ID"]
    Request --> Load["load_session<br/>Restore draft, active template and stored history"]
    Load --> Planner{"planner<br/>Choose next tool from action and state"}

    Planner -->|"new_task: retrieve first"| Retrieve["retrieve_template<br/>Manual selection: check access and availability<br/>Automatic: semantic + BM25 retrieval and reranking"]
    Planner -->|"new_task: candidates available"| Generate["generate_draft<br/>Apply template gate, then generate with DeepSeek"]
    Planner -->|"continue_editing: load template if needed"| Active["load_active_template<br/>Load by ID without retrieval"]
    Planner -->|"continue_editing: revise"| Revise["revise_draft<br/>Current draft + active template if present"]
    Planner -->|"wild"| Wild["generate_wild<br/>No template retrieval"]

    Retrieve --> Observe["observe<br/>Record tool outcome and increment step count"]
    Generate --> Observe
    Active --> Observe
    Revise --> Observe
    Wild --> Observe
    Observe --> Planner

    Planner -->|"Reply ready, blocked, or step limit reached"| Finalize["finalize"]
    Finalize --> Eval["evaluator<br/>Deterministic checks + optional DeepSeek judge<br/>Blocked template requests receive a failed evaluation"]
    Eval --> Retry{"Failed, has a reply,<br/>and retry remains?"}
    Retry -->|"Yes · at most one retry"| Feedback["revise_with_feedback<br/>DeepSeek revises using evaluation feedback"]
    Feedback --> Eval
    Retry -->|"No"| Persist["persist_state<br/>Record run, evaluation, trace and user message"]
    Persist --> Accepted{"Nonempty, unblocked draft<br/>and evaluation passed?"}
    Accepted -->|"Yes"| Save["Update saved draft and active template<br/>Append accepted assistant message"]
    Accepted -->|"No"| Keep["Preserve previously accepted draft and settings<br/>Keep rejected candidate in run record"]
    Save --> Response["Return reply, template_meta,<br/>evaluation, state and trace to UI"]
    Keep --> Response
```

The final acceptance branch shows the decision inside `persist_state`, not additional LangGraph nodes. Generation, revision, and the LLM judge receive bounded conversation context; existing sessions use database history.

Automatic template selection requires a hybrid score of at least `TEMPLATE_MIN_MATCH_SCORE` (default `0.60`). Qualified private templates take priority; close matches within `0.05` in the preferred group ask the user to choose. Manual selection bypasses the score threshold but still checks access and availability. Blocked template requests return selection guidance without generating a draft; choosing a template starts another request.

Implementation: [graph routing](chatbox-backend/agent/graph.py), [agent nodes](chatbox-backend/agent/nodes.py), [template retrieval](chatbox-backend/template_store.py), [session persistence](chatbox-backend/agent/store.py), and [authentication / tenancy](chatbox-backend/tenancy.py).

## 🛡️ Eval & Guardrails

### Eval: assess each generated draft

Every generated or revised draft is evaluated before it becomes the saved result. The evaluator combines deterministic checks with an optional LLM judge, enabled by default through `AGENT_LLM_EVALUATOR_ENABLED=true`.

| Check | Deterministic guardrail | LLM judge |
| --- | --- | --- |
| Preserve revision structure | Compare detected headings, or use a line-count heuristic | Assess whether the revision stays on scope |
| Complete the request | Require a nonempty draft and extracted required terms | Assess semantic request fulfillment |
| Follow template behavior | Check selected-template metadata and action trace | Final decision uses the deterministic check |
| Include changes | Require a `Changes:` section | Final decision uses the deterministic check |
| Avoid unrelated fabrication | Reject known boilerplate markers and excessive revision growth | Assess unrelated invented details |

The LLM judge cannot override a failed deterministic check. If it is disabled or unavailable, evaluation falls back to deterministic checks and reports the source and any judge error. These checks are heuristics; they do not verify every factual claim or independently prove that retrieval selected the best template.

A failed draft receives **one feedback-driven revision** by default, followed by another evaluation. The response exposes `evaluation.passed`, individual `checks`, `issues`, and `reason`; the UI and Langfuse trace make the result inspectable.

### Guardrails: control generation and persistence

- **Template gate:** automatic matching requires a score of at least `0.60`. Qualified private templates take priority; candidates within `0.05` in the preferred group require user selection. No match or an unavailable selected template blocks generation.
- **Template consistency:** generation uses only the selected template. Continued editing retains the active template; wild mode skips retrieval. Explicit selection still requires access to that template.
- **Account isolation:** `/agent/run` accepts unauthenticated, non-persistent guest runs; private endpoints validate Supabase authentication and derive the workspace from the authenticated user. Client input cannot select another user's workspace.
- **Tenant RLS:** private data uses shared tables in the `heywrite` schema, with required `tenant_id` columns, composite keys, and forced RLS. The backend sets authenticated identity per transaction and rejects database roles that bypass RLS or own the tables. Administrative migrations are separate from runtime reads/writes. Apply the versioned [Supabase migrations](supabase/migrations) before deploying this version.
- **Bounded execution:** the graph enforces a step limit, bounded conversation context, and a retry limit.
- **Accepted-result gate:** only nonempty, unblocked drafts that pass evaluation replace the saved draft. Failed attempts remain available for inspection and do not enter accepted assistant memory.

Run database integration tests against a disposable PostgreSQL database with pgvector by setting `RLS_TEST_DATABASE_URL` and running `.venv/bin/python -m unittest discover -s tests` from `chatbox-backend`. The full regression gate below provisions its own disposable database and applies the migrations.

Generation, revisions, and the LLM evaluator receive bounded conversation context: up to 20 recent user/assistant messages, 4,000 characters per message, and 12,000 content characters total. Authenticated existing sessions load their history from the tenant's database instead of trusting the client copy. Guest runs receive their context from the current page. The latest request overrides conflicting older instructions.

Only nonempty drafts that pass evaluation and are not blocked update the saved draft and active template. Failed candidates remain in `agent_runs` for inspection, while the previous valid draft and its settings are preserved. Rejected candidates do not enter the assistant conversation memory. The API reports `state.draft_accepted` and `state.current_draft`; the UI retains the saved draft and explains a rejected attempt, including after reopening the session.

## Langfuse tracing

<img src="images/langfuse-tracing.png" alt="HeyWrite Langfuse tracing dashboard showing agent nodes, model calls, evaluation, and feedback-driven revision" width="1000">

*Agent execution in Langfuse: graph nodes, DeepSeek model calls, evaluation, and feedback-driven revision.*

The backend uses the [official LangChain/LangGraph callback integration](https://langfuse.com/integrations/frameworks/langchain) with Langfuse Python SDK v4. Each `/agent/run` produces a `heywrite-agent` trace containing graph nodes, nested model calls, evaluation output, and retries. Traces are grouped by the existing session ID and include the database `run_id` for correlation. LLM observations capture token usage and latency when reported by the model provider.


## 🧪 Testing

### Every-commit regression gate

Install the hook once per clone (dependencies must already be installed):

```bash
bash scripts/install-hooks.sh
```

Every normal `git commit` tests a temporary snapshot of the **staged files**: all backend tests, PostgreSQL/pgvector integration and RLS tests, all frontend tests, and a production frontend build. Failures, missing dependencies, or skipped backend tests block the commit. Unstaged edits are not included; the hook does not stash or modify your working files.

Start Docker before committing: the gate creates and removes a disposable `pgvector/pgvector:pg17` container automatically. Alternatively, explicitly set `RLS_TEST_DATABASE_URL` to a disposable test database with administrative privileges. Never point it at production. Install dependencies with `chatbox-backend/.venv/bin/pip install -r chatbox-backend/requirements.txt` and `npm ci --prefix chatbox-frontend` (create the Python virtual environment first if needed).

To run the same gate against the working tree:

```bash
bash scripts/check-all.sh
```

GitHub Actions runs the same gate on every branch push and pull request, plus a migration application check. Production migrations and deployment run only after successful checks on `master`. Configure branch protection to require the `test` check before merging: local hooks can be bypassed with `--no-verify` and are not automatically installed in a new clone. CI checks pushed commits, not unpushed local commits.

Live model/embedding benchmarks under `tests/evals` remain explicit opt-in checks because they need external credentials, incur API costs, and depend on model responses. The commit gate covers the automated regression suite, not these live benchmarks. Passing tests reduces regression risk only for the behavior they cover.

### Automated checks

Backend tests cover authentication, tenant isolation, conversation memory, template selection, evaluation and retries, and Langfuse integration. Frontend tests cover sign-in, template browsing and selection, highlighted templates, and draft interactions.

```bash
# Backend: offline regression tests
cd chatbox-backend
./.venv/bin/python -m unittest discover -s tests -p 'test_*.py'

# Full regression gate, including disposable PostgreSQL integration tests
# Requires Docker, or an explicit RLS_TEST_DATABASE_URL for a disposable DB
bash ../scripts/check-all.sh

# Frontend
cd ../chatbox-frontend
CI=true npm test -- --watchAll=false --runInBand
npm run build
```

### Template matching quality

The benchmark covers **34 labeled English/Chinese requests**: 30 public-template requests, private-template priority, ambiguous private matches, and two unrelated requests that should be rejected.

It uses real OpenAI embeddings and PostgreSQL retrieval, with draft generation mocked. It checks the selected template and whether the agent should generate, ask the user to choose, or reject the request. Finding the correct template in the top three alone does not count as a successful selection.

```bash
cd chatbox-backend
.venv/bin/python -m tests.evals.run_template_retrieval_eval --output /tmp/heywrite-template-quality.json
```

Fixtures run in an isolated workspace and are rolled back. Embedding calls incur API costs; failed quality cases produce a nonzero exit status. Add labeled cases in `chatbox-backend/tests/evals/template_retrieval_cases.jsonl` to expand coverage.

### Verified results

| Check | Passed / executed | Pass rate | Notes |
| --- | ---: | ---: | --- |
| Backend regression tests | 42 / 42 | 100% | Includes 8 database integration tests; no skips |
| Frontend tests | 20 / 20 | 100% | 3 suites passed |
| Frontend production build | 1 / 1 | 100% | Build succeeded |
| Template decisions, threshold 0.65 | 28 / 34 | 82.4% | Recorded retrieval baseline |
| Template decisions, threshold 0.60 | 33 / 34 | 97.1% | Recorded-score replay; current default |

The **0.65 baseline** uses real retrieval results; the **0.60 result** replays those recorded candidate scores through the selection gate. It is not a fresh embedding run. The remaining failure selects a meeting agenda for an English meeting-summary request.

| Retrieval metric | Correct / total | Rate |
| --- | ---: | ---: |
| Top-1 template accuracy | 31 / 32 | 96.9% |
| Recall@3 | 32 / 32 | 100% |
| Private priority and ambiguous-choice behavior | 2 / 2 | 100% |
| Unrelated-request rejection | 2 / 2 | 100% |

See the [baseline report](chatbox-backend/tests/evals/reports/template-retrieval-baseline.md) and [recorded results](chatbox-backend/tests/evals/reports/template-retrieval-baseline.json). These results measure template matching, not generated prose quality.


### How template match scores are calculated

The score combines semantic similarity with keyword relevance:

| Component | Calculation | Default weight |
| --- | --- | ---: |
| Semantic score `V` | `max(0, 1 − cosine_distance)` between query and template embeddings | 70% |
| Keyword score `K` | Template BM25 score divided by the highest BM25 score across accessible templates for this query | 30% |

```text
With keyword evidence: score = (0.7 × V + 0.3 × K) / (0.7 + 0.3)
Without keyword evidence in any accessible template: score = V
```

BM25 uses term frequency, inverse document frequency, and document-length normalization (`k1=1.5`, `b=0.75`). Its retrieval text includes title, category, description, tags, use cases, structure, and content; title and tags appear twice to increase their keyword influence. English uses lowercase alphanumeric tokens; Chinese uses adjacent two-character tokens.

For example, `V=0.80` and `K=0.50` produce `0.71`, displayed as **71%**. This is a retrieval relevance score, not a probability of correctness or a generated-content quality score. Keyword normalization is relative to the current template library, so library changes can affect scores.

Automatic selection requires `score ≥ 0.60`. Qualified private templates take priority over public defaults; within the preferred group, candidates no more than `0.05` below the leading score prompt the user to choose. Explicit manual selection bypasses the score threshold while preserving access checks and is not presented as a 100% match.

Weights can be configured with `TEMPLATE_VECTOR_WEIGHT` and `TEMPLATE_BM25_WEIGHT`; the implementation divides by their sum. If the sum is not positive, it uses the semantic score alone.

Agent state and observability are stored in Postgres:

```text
agent_sessions
agent_runs
messages
```

The frontend stores the current `session_id` in `localStorage` and restores it with:

```text
GET /agent/session/{session_id}
```

The right-side Conversation History is session-based and loads recent sessions with:

```text
GET /agent/sessions
```

Users can expand a session to inspect its messages, then open that session to recover the active draft, active template, message history, last trace, and last evaluator result as long as the same backend database is still available.
Evaluation and local test sessions using prefixes such as `eval-`, `test-`, and `smoke-` are filtered out of this session list.

Each response includes `reply`, `template_meta`, `evaluation`, `state`, and `trace` so the UI can show which template was used, why it was used, what the agent did, and whether the output passed evaluator checks.


## 🖥️ Local Run

Prerequisites:
- Python 3
- Node.js + npm
- Postgres with pgvector

Run frontend + backend with one command:

```bash
./run_local.sh
```

Script behavior:
- Auto-creates `chatbox-backend/.venv` if missing
- Starts backend at `http://127.0.0.1:8000`
- Starts frontend via CRA dev server

Stop:
- Close the frontend terminal session (the script then stops backend as well)