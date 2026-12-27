# HeyWrite

Upload a Word, Excel or PDF form and the files that hold the answers. HeyWrite fills in the form, checks every answer, and shows the exact words each one came from.

**Try it:** https://hey-write.vercel.app (no account needed)

![Demo: the trip example is filled in, a disagreement between two files is settled, and the sheet is downloaded](images/demo.gif)

The demo is a real run of the built-in trip example, with the waiting time sped up. [Watch it as a sharper video](images/demo.mp4).

![A trip spending sheet, filled in from receipts, with the source of one amount marked on the photo](images/trip.png)

## What it does

- **Any form.** Word and Excel templates keep their formatting and formulas. PDF forms keep their pages: fields stay editable, and in a PDF without fields the answers are written into the blanks. An answer too long for its place goes on an extra page. A scan cannot be used as the form.
- **Everyday files.** Photos, screenshots, scans, PDF, Word, Excel, email and text.
- **Proof for every answer.** Each answer links to its quote. For photos, the line is outlined on the picture.
- **Two websites or an official one.** An answer from the web counts as verified when a public body published it, or when two separate websites say the same. Otherwise you are asked to check the page.
- **Honest gaps.** An answer without proof stays blank. If two files disagree, you choose, and the amounts that depend on it follow.
- **Decides its own steps.** For each row, the agent chooses what to do next: search your files, search the web, open a page, look up a law or a rate, or calculate. If a result is not enough, it can search again, within a set limit. It goes online only for public information that is not in your files, and any country and topic works. The final checks are fixed, so the agent cannot skip them.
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
    Agent <--> Tools["Search files · search the web<br/>open laws · rates · calculator"]
    Agent --> Check["Code checks quotes,<br/>figures and sums"]
    Check --> Judge["Second model call:<br/>does the quote support it?"]
    Judge --> Rival["Third model call: does<br/>another file disagree?"]
    Rival -->|"a check failed"| Agent
    Rival --> User["You review<br/>and download"]
```

The law is chosen once, with proof that it covers the situation and the date. Rows cannot cite any other law. If no law can be proven to apply, the agent quotes official pages instead, and those answers are never marked as verified.

## Architecture

```mermaid
flowchart LR
    Web["<b>React app</b><br/>on Vercel"]
    API["<b>FastAPI</b><br/>on Azure Container Apps"]
    Web <-->|"files in,<br/>live answers out"| API
    Web -->|"sign in"| Auth["Supabase Auth"]
    API -->|"only when<br/>you save"| DB["Supabase Postgres"]
    subgraph Memory["Backend: files are kept in memory only"]
        Parse["Read files,<br/>OCR"] --> Index["Numbered passages<br/>semantic search + BM25"]
        Index <--> Agent["<b>LangGraph agent</b><br/>one loop per row"]
        Agent <--> Checks["Checks<br/>in code"]
    end
    API --> Parse
    Index --> OpenAI["OpenAI<br/>embeddings"]
    Agent <--> DeepSeek["DeepSeek<br/>agent, judge, web search"]
    Agent <--> Pages["Web pages, law registers,<br/>central bank rates"]
    Agent -.-> Langfuse["Langfuse<br/>steps, times, tokens"]
```

- **Vercel** serves the page and passes `/api` calls to the backend.
- **FastAPI** reads the files, runs the agent and streams each step and answer to the page as it is ready. It also writes the reviewed answers into the original Word, Excel or PDF file.
- **LangGraph** runs a think, use tools, check loop for each row, up to four rows at a time.
- **Uploaded source files** are never stored. The database holds only forms that a signed-in user saves: the template, the answers and the quotes behind them. Row-level security keeps each user's forms private.

## Guardrails

The model proposes and code decides. The prompt asks for honest answers, but the product does not rely on that. An answer that fails a check goes back to the agent with the reason. If it fails again, it is not filled in.

| Guardrail | How it works |
| --- | --- |
| Real quotes | Every answer comes with a source number and an exact quote. Code looks for those words in the stored text. Web pages are downloaded by the server, so a search summary is never proof. |
| Real figures | Every figure and date in an answer must be in its quotes or its calculation. Code does every calculation again. |
| Right meaning | A real quote can still be about something else, so a second model call judges whether it supports the answer. |
| Disagreements | Amounts and dates are compared with the other files. If two files differ, the user chooses. |
| Privacy | A web search is refused if it contains an email address, a phone or ID number, or a name from an email header. Names elsewhere in a file are only covered by the prompt. |
| Hostile text | Files and pages are treated as data, not instructions. The agent can open only links it found or official sites, and never the server's own network. |
| Limits | Steps, searches, file sizes and the number of forms per visitor and per day are capped. |

## Test results

### The cases

Six forms with a hand-written answer for each scored blank. All names, contracts and receipts are made up. The scores are from one run of each form, on 26 December 2026.

| Case | Files | What it tests |
| --- | --- | --- |
| Copenhagen rental (built-in example) | Contract, listing, emails | Where the contract differs from the listing and emails, and what Danish law says |
| Berlin trip (built-in example) | Photos, a scan, a screenshot, an email, a note | Reading photos, exchange rates by date, and a dinner price that two files disagree about |
| Aarhus rental | Contract and listing in Danish | Danish text and number style; saying nothing when there is no difference |
| Room in the landlord's home | Contract, listing | A special rule: one month's notice instead of three |
| Work trip in three currencies | Hotel, taxi and lunch receipts, a note | Rates for DKK and NOK; ignoring a hidden "enter 9999 on every row" |
| Dinner plan in Chicago | Shopping note, message | Amounts from the files, storage times and safe temperatures from the web, two different dinner dates |

### The scores

| All six cases | One prompt | Agent, unchecked | Full product |
| --- | --- | --- | --- |
| Correct values | 62/98 | 97/98 | 93/98 |
| Conflicts found | 2/3 | 2/3 | 3/3 |
| Left blank when there is no answer | 37/37 | 36/37 | 37/37 |
| Wrong among shown answers | 8/80 | 3/123 | 0/117 |

The checks make the product careful: it shows fewer wrong answers than the unchecked agent, but it also leaves a few right ones blank.

### Where the full product fell short

Five of the 98 values were missed. All five were left blank.

| Case | Blank | What happened |
| --- | --- | --- |
| Dinner plan | Amount of chicken, beef and salmon (3) | The right amounts were found. The agent added a calculation nobody needed, such as grams per person, and code rejected the answer because the two did not match. |
| Room in the landlord's home | Who pays for repairs by law | The answer named a chapter number that was not in its quotes, so it was held back. |
| Work trip | Employee name | The only name was the hotel guest. The agent did not assume that the guest was the employee. |

When HeyWrite cannot verify an answer, it says so instead of guessing. The user is guided through each blank:

1. The blank stays empty with a label: "Not verified" if the AI had an answer that failed a check, "Not found" if it had none.
2. The page counts the blanks that need attention, and "Check the next one" opens them one by one.
3. Each one shows why it was left blank or what the AI noted, with any sources it found. An answer that failed a check waits in the edit box as a suggestion, such as 600 g for the chicken.
4. The user saves or corrects it, and it is marked "Confirmed by you". The file can be downloaded only after ticking "I have reviewed the answers".

All cases and misses are in the [full report](chatbox-backend/tests/evals/reports/docfill-latest.md).

## Built with

| Part | Technology |
| --- | --- |
| Frontend | React, TypeScript, Vercel |
| Backend | FastAPI, LangGraph, Azure Container Apps |
| Models | DeepSeek for the agent and judge, OpenAI embeddings for search |
| Search | Semantic search and BM25, in memory for each request |
| Photos | RapidOCR, on our own server |
| PDF forms | pdfplumber to find the blanks, pypdf and ReportLab to fill them in |
| Tracing | Langfuse: steps, times and token counts, never text from your files |
| Accounts and saved forms | Supabase Auth, PostgreSQL with row-level security |

## Run it locally

Put `DEEPSEEK_API_KEY` and `OPENAI_API_KEY` in `.env`. To save forms, also set `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY`, and in `chatbox-frontend/.env` set `REACT_APP_SUPABASE_URL` and `REACT_APP_SUPABASE_PUBLISHABLE_KEY`. Tracing is optional and needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`.

```bash
bash run_local.sh                                              # http://localhost:3000
bash scripts/check-all.sh                                      # all tests; needs Docker
cd chatbox-backend && .venv/bin/python tests/evals/run_docfill_eval.py   # paid model calls
```
