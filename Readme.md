# HeyWrite

Upload a Word or Excel form and the files that hold the answers. HeyWrite fills in the form, checks every answer, and shows the exact words each one came from.

**Try it:** https://hey-write.vercel.app (no account needed)

![A trip spending sheet, filled in from receipts, with the source of one amount marked on the photo](images/trip.png)

## What it does

- **Any form.** Word and Excel templates keep their formatting and formulas.
- **Everyday files.** Photos, screenshots, scans, PDF, Word, Excel, email and text.
- **Proof for every answer.** Each answer links to its quote. For photos, the line is outlined on the picture.
- **Honest gaps.** An answer without proof stays blank. If two files disagree, you choose, and the amounts that depend on it follow.
- **Law and exchange rates.** Danish and Swedish law and central bank rates come from official sources.
- **Optional account.** Sign in only if you want to save a form. Source files are never stored.

Two examples are built in: checking a Danish rental contract, and adding up what a trip cost.

## How it works

```mermaid
flowchart LR
    Files["Files"] --> Read["Read text<br/>and photos"]
    Form["Form"] --> Plan["Decide what proof<br/>each column needs"]
    Read --> Law["Decide which<br/>law applies"]
    Plan --> Law
    Law --> Agent["Agent fills<br/>each row"]
    Agent <--> Tools["Search files · official sources<br/>exchange rates · calculator"]
    Agent --> Check["Code checks quotes,<br/>figures and sums"]
    Check --> Judge["Second model call:<br/>does the quote support it?"]
    Judge --> Rival["Third model call: does<br/>another file disagree?"]
    Rival -->|"a check failed"| Agent
    Rival --> User["You review<br/>and download"]
```

The model proposes and code decides. A quote must exist in its source, every figure must be in the evidence, and every sum is calculated again. The agent does not always notice when two files disagree, so each amount and date is also compared with the other files. The law is chosen once, with proof that it covers the situation and the date. Rows cannot cite any other law.

## Results

Nine cases with hand-written labels, one run each, 26 December 2026. The held-out cases were not used to tune the prompts, but one of them, a Danish room, showed where the disagreement check needed a limit.

| Held-out cases | One prompt | Agent, unchecked | Full product |
| --- | --- | --- | --- |
| Correct values | 44/52 | 52/52 | 51/52 |
| Conflicts found | 1/1 | 1/1 | 1/1 |
| Left blank when there is no answer | 27/28 | 26/28 | 28/28 |
| Wrong among shown answers | 5/62 | 2/71 | 0/72 |

On the development cases the full product got 63 of 67 values right and left the other four blank. In 40 runs of the trip example it reported the disputed amount every time; in 11 of them only the third check had noticed it. All cases and misses are in the [full report](chatbox-backend/tests/evals/reports/docfill-latest.md).

## Limits

- It can still be wrong, above all about which section of a law fits a case. It is not legal advice.
- Law lookup works for Denmark and Sweden. Exchange rates convert to DKK or SEK.
- On the live site the trip example takes about 45 seconds and the rental example about 2 minutes.
- Text from your files is sent to DeepSeek and OpenAI.

## Built with

| Part | Technology |
| --- | --- |
| Frontend | React, TypeScript, Vercel |
| Backend | FastAPI, LangGraph, Azure Container Apps |
| Models | DeepSeek for the agent and judge, OpenAI embeddings for search |
| Search | Semantic search and BM25, in memory for each request |
| Photos | RapidOCR, on our own server |
| Tracing | Langfuse: steps, times and token counts, never text from your files |
| Accounts and saved forms | Supabase Auth, PostgreSQL with row-level security |

## Run it locally

Put `DEEPSEEK_API_KEY` and `OPENAI_API_KEY` in `.env`. To save forms, also set `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY`, and in `chatbox-frontend/.env` set `REACT_APP_SUPABASE_URL` and `REACT_APP_SUPABASE_PUBLISHABLE_KEY`. Tracing is optional and needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`.

```bash
bash run_local.sh                                              # http://localhost:3000
bash scripts/check-all.sh                                      # all tests; needs Docker
cd chatbox-backend && .venv/bin/python tests/evals/run_docfill_eval.py   # paid model calls
```
