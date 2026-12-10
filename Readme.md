# ✨ HeyWrite - Automatic Template Selection from Your Own Library

HeyWrite finds the right template in your template library for whatever you need to write. Describe the task in plain words, for example "weekly report for the payments project", and HeyWrite picks the best-matching template and drafts on top of its structure. The template stays the source of truth: every revision is checked against it, and the changes are traced so you can see exactly what moved.

Template selection is handled as a retrieval and decision problem, not left to a prompt:

- **Hybrid retrieval**: semantic search (pgvector) and keyword search (BM25) rank candidate templates together, and the trace shows each candidate's scores and matched terms.
- **Confidence gate**: if the best match falls below a minimum score, HeyWrite says no template fits instead of forcing one.
- **Ask when it's close**: if several templates score almost the same, you choose which one to start from.
- **Template-faithful drafting**: a LangGraph agent drafts from the chosen template, and an evaluator checks the result against it before it is accepted.

---

## 🌐 Visit the  website:

- https://hey-write.vercel.app/

---

## 📸 Screenshots

### Web Demo

https://github.com/user-attachments/assets/bca2437f-75ee-4b74-9d54-91a74065c3bc


<div style="display: flex; gap: 10px; flex-wrap: wrap;">

  Template Library
  <img src="images/web1.png" alt="Web UI 1" width="600">

  Agent trace & Evaluation
    <img src="images/web2.png" alt="Web UI 2" width="600">
</div>



#### langfuse trace
<img src="images/langfuse-tracing.png" alt="Web UI 4" width="600">
---

## 🚀 Features

- **Template-first writing:** Turn a short request into a structured draft using public templates or templates saved in your library.
- **Hybrid template matching:** Combine semantic search and BM25 to find relevant templates, with a freeform “Wild Mode” when no suitable match exists.
- **Conversational editing:** Refine drafts across multiple turns, revisit earlier versions, and see summaries of what changed.
- **Tone control:** Choose from six styles, including formal, casual, concise and creative.
- **Guest or saved sessions:** Try public templates without signing in, or sign in to save and reopen conversations. Guest sessions reset on refresh.

---

## ⚙️ Tech Stack

| Category        | Technology                            |
|----------------|----------------------------------------|
| **Frontend**    | React + TypeScript |
| **Backend**     | FastAPI  |
| **AI Model**    | DeepSeek Chat API                     |
| **Embedding**   | OpenAI Embeddings (`text-embedding-3-small`)  |
| **Template Store**| Postgres                             |
| **Vector Store**| pgvector                              |
| **Agent Framework**| LangGraph controlled agent loop + LangChain model adapters |
| **Observability** | Langfuse — agent traces, model calls, evaluation results, token usage, and latency |
| **Deployment**  | Azure Container Apps + Azure Container Registry + Docker + GitHub Actions |
---

### AI Workflow

Three writing modes share a validation step. Failed drafts receive at most one revision; the previous accepted draft is preserved if validation still fails.

```mermaid
flowchart LR
    Input["Request + session"] --> Mode{"Mode"}
    Mode -->|"Template"| Template["Match & gate template"]
    Mode -->|"Edit"| Edit["Revise draft"]
    Mode -->|"Wild"| Wild["Freeform generation"]

    Template --> Generate["Generate draft"]
    Generate --> Check["Evaluate"]
    Edit --> Check
    Wild --> Check

    Check -->|"Pass"| Save["Accept & save"]
    Check -->|"Fail · once"| Retry["Revise with feedback"]
    Retry --> Check
    Check -->|"Still fails"| Keep["Keep previous draft"]
```

## 🧪 Testing & Results

Automated tests cover authentication, tenant isolation, conversation memory, template selection, evaluation, retries and UI interactions.

| Recorded check | Result |
| --- | --- |
| Backend tests | 42 passed, including 8 database integration tests |
| Frontend tests | 20 passed |
| Frontend production build | Passed |
| Top-1 template accuracy | 96.9% — 31/32 relevant requests |
| Recall@3 | 100% — 32/32 relevant requests |
| Template decision accuracy | 97.1% — 33/34 cases, using recorded-score replay |

The benchmark includes English and Chinese requests, private-template priority, ambiguous matches and unrelated requests. Calibrating the threshold from **0.65 to 0.60** improved decision accuracy from **82.4% to 97.1%**, without changing retrieval rankings.

### What evaluation helped uncover
At a selection threshold of 0.65, some relevant templates were retrieved correctly but rejected by the relevance gate. Lowering the threshold to 0.60 improved decision accuracy from 82.4% to 97.1% on recorded-score replay, without changing retrieval rankings.

This distinguished a selection-threshold problem from a retrieval problem.


See the  [recorded results](chatbox-backend/tests/evals/reports/template-retrieval-baseline.json).


## 📂 Architecture Overview

### System Architecture

A React frontend and FastAPI backend, with template-based generation, tenant-isolated storage and optional tracing.

```mermaid
flowchart TB
    UI["React + TypeScript<br/>Vercel"]
    Auth["Supabase Auth"]

    subgraph Backend["FastAPI · Azure Container Apps"]
        API["API & workspace access"]
        Agent["LangGraph writing workflow"]
        Retrieval["Template retrieval<br/>Semantic search + BM25"]
        Sessions["Conversations & accepted drafts"]

        API --> Agent
        Agent --> Retrieval
        Agent --> Sessions
    end

    DB[("PostgreSQL + pgvector<br/>Tenant isolation with RLS")]
    Templates["Public template library"]
    Embeddings["OpenAI Embeddings"]
    LLM["DeepSeek<br/>Generation & optional evaluation"]
    Tracing["Langfuse<br/>Optional tracing"]

    UI <-->|"Sign in"| Auth
    UI <-->|"Requests & drafts"| API
    API -->|"Verify identity"| Auth
    Retrieval --> Templates
    Retrieval <--> DB
    Retrieval --> Embeddings
    Sessions <--> DB
    Agent <--> LLM
    Agent -.-> Tracing
```



## ✅ Evaluation

Every generated or revised draft is evaluated before it becomes the saved result.

- **Rule-based checks:** Validate required content, revision structure, template usage and change summaries.
- **Optional LLM judge:** Assess request fulfilment and unrelated additions. It cannot override failed rule checks.
- **Feedback-driven revision:** Failed drafts receive at most one revision, followed by another evaluation.

If the LLM judge is unavailable, rule-based checks remain active. Evaluation reduces common failures but does not guarantee factual accuracy.

## 🛡️ Guardrails

- **Template relevance gate:** Automatic matching requires a hybrid score of **at least 0.60**. Otherwise, generation is blocked; users can select a template manually or switch to Wild Mode.
- **Ambiguity handling:** Qualified private templates take priority. Within the preferred group, candidates within **0.05** of the highest score prompt user selection.
- **Template consistency:** Generate from the selected template and retain it during editing. Manual selection bypasses the score threshold but still requires access checks.
- **Account isolation:** Protect private data through authentication, workspace-scoped queries and PostgreSQL row-level security.
- **Bounded execution:** Limit tool steps, conversation context and retries.
- **Safe saving:** Only drafts that pass evaluation replace the saved result; failed attempts preserve the previous accepted draft.

### Template matching score

The score combines semantic similarity with keyword relevance:

```text
Hybrid score = 0.70 × semantic score + 0.30 × keyword score
```

| Component | Calculation |
| --- | --- |
| Semantic score | `max(0, 1 − cosine distance)` between query and template embeddings |
| Keyword score | Template BM25 score divided by the highest BM25 score across accessible templates for that query |

The **0.60 threshold** was calibrated using the project's benchmark. It is a selection cutoff, not a probability of correctness.

## 🔍 Observability

Langfuse traces capture workflow steps, model calls, evaluations and retries, grouped by session and run. Token usage and latency are recorded when available.


