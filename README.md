# Customer Email Assistant

An automated customer support assistant for a fictional store ("BrightMart") that
watches a Gmail inbox, answers customer emails using a RAG pipeline + CrewAI
agents, falls back to a live web search when the knowledge base doesn't cover
the question, and escalates to a human when it still isn't confident. A
Streamlit dashboard gives a live view of what the assistant is doing.

## How it works

1. **Watch the inbox** ([backend/approach1_python_only.py](backend/approach1_python_only.py)) polls a
   Gmail inbox over IMAP every 20 seconds for unread mail, skipping automated /
   no-reply / bounce messages.
2. **Log the incoming email** to a Google Sheet (via a service account) and
   hand it off to the "brain".
3. **The brain** ([backend/email_brain.py](backend/email_brain.py)) runs a 3-agent CrewAI pipeline:
   - **RAG agent** drafts an answer strictly from a FAISS vector index built
     from a PDF knowledge base ([backend/data](backend/data)).
   - **Validation agent** scores the draft (0-100) against the retrieved
     context, so an answer only passes if it is actually grounded in the
     knowledge base.
   - If the score is below the confidence threshold, a **web research agent**
     searches the live web (via SerpAPI) as a fallback, up to a small retry
     limit chosen to respect a 1-minute response SLA.
   - A **response writer agent** turns the validated answer into a warm,
     personalized email reply. If nothing clears the confidence bar, the
     assistant sends a polite "a team member will follow up" message and
     flags the email for a human.
   - A small JSON file ([backend/memory_store.json](backend/memory_store.json), generated at runtime)
     keeps the last few exchanges per sender so replies can reference past
     conversations.
4. **Send + log**: the reply is sent back over SMTP, then logged both to the
   Google Sheet (full detail) and to a local `assistant_log.csv` at the
   project root (one row per email, used by the dashboard).
5. **Monitor** ([frontend/streamlit_dashboard.py](frontend/streamlit_dashboard.py)) reads
   `assistant_log.csv` and shows: emails processed, average response time,
   % within the 1-minute SLA, average confidence, how many needed a human,
   a chart of answer sources (knowledge base vs. web search vs. fallback),
   a chart of response times, and a table of recent emails (SLA breaches
   highlighted). It auto-refreshes every 15 seconds and links out to the
   underlying Google Sheet for full detail.

## Project structure

```
backend/
  approach1_python_only.py   entry point: IMAP inbox watcher + Sheets + SMTP
  email_brain.py              RAG + CrewAI agent pipeline (the "brain")
  data/                       PDF knowledge base used to build the vector index
  service_account.json        Google service account key (you provide this, gitignored)
  memory_store.json           per-sender conversation memory (generated at runtime)
frontend/
  streamlit_dashboard.py      monitoring dashboard
assistant_log.csv             one row per processed email (generated at runtime)
requirements.txt
.env.example                  template for the required environment variables
Buildathon2_CustomerEmailAssitant_CrewAI.mp4   demo video (tracked via Git LFS)
```

## Demo video

`Buildathon2_CustomerEmailAssitant_CrewAI.mp4` is a walkthrough of the
assistant in action. It's tracked with [Git LFS](https://git-lfs.com/)
because of its size, so install Git LFS (`git lfs install`) before cloning
to make sure the actual video downloads instead of a pointer file.

## Prerequisites

- Python 3.11+
- A Gmail account with [2-Step Verification](https://myaccount.google.com/security)
  enabled, so you can generate an **App Password** (used for IMAP/SMTP login,
  not your normal account password)
- An [OpenAI API key](https://platform.openai.com/api-keys) (used for the LLM
  and embeddings)
- A [SerpAPI key](https://serpapi.com/) (used for the web-search fallback)
- A Google Cloud **service account** with the Google Sheets API enabled, and a
  Google Sheet shared with that service account's email address (used to log
  every email/response)

## Setup

1. Clone the repo and create a virtual environment:

   ```bash
   git clone https://github.com/Radhar01/W3_W4_Buildathon_CustomerEmailAssitant_Python.git
   cd W3_W4_Buildathon_CustomerEmailAssitant_Python
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your own values:

   ```bash
   cp .env.example .env
   ```

   | Variable | Description |
   |---|---|
   | `OPENAI_API_KEY` | OpenAI API key |
   | `SERPAPI_API_KEY` | SerpAPI key for the web-search fallback |
   | `GMAIL_ADDRESS` | Gmail address the assistant monitors and replies from |
   | `GMAIL_APP_PASSWORD` | 16-character Gmail App Password |
   | `SHEET_ID` | The ID from your Google Sheet's URL (`.../d/<SHEET_ID>/edit`) |

3. Download your Google service account key as JSON and save it as
   `backend/service_account.json`. Share your Google Sheet with the service
   account's `client_email` (Editor access) so it can append rows.

4. Add your own PDF knowledge base file(s) to `backend/data/` (a sample,
   `brightmart_knowledge_base_full.pdf`, is included).

## Running

Start the backend assistant (watches the inbox and replies):

```bash
python backend/approach1_python_only.py
```

In a separate terminal, start the monitoring dashboard:

```bash
streamlit run frontend/streamlit_dashboard.py
```

Then open the URL Streamlit prints (defaults to `http://localhost:8501`).

## Notes

- `.env` and `backend/service_account.json` contain real secrets and are
  gitignored — never commit them. Use `.env.example` as the template for
  what others need to supply.
- `assistant_log.csv` and `backend/memory_store.json` are generated at
  runtime and are also gitignored.
- The console prints (`[APPROACH1] ...`, `[BRAIN] ...`) are intentionally
  verbose to make the flow easy to follow while learning the codebase.
