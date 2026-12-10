# Night Watch: real-time fraud rule engine

Byte City AI Hackathon, RUET CSE Fest 2K27, Mission 01 (online preliminary).

An HTTP service that receives a bank's events one by one, puts each night back in order, keeps every
balance right, turns the risk desk's spoken English rules into exact rules with an LLM, and returns one
decision per event.

## Endpoints

| Method | Path      | What it does |
|--------|-----------|--------------|
| GET    | `/health` | `{"status":"ok"}` |
| POST   | `/decide` | One event in, one decision out |

## How it works

- **Validation** (`app.py: validate`): 400 errors (`MALFORMED_JSON`, `MISSING_FIELD`, `INVALID_FIELD`,
  `UNKNOWN_TYPE`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`). Invalid events change no state.
- **Ordering** (`app.py: handle`): each session has a `next_seq`. An event that arrives early waits on an
  `asyncio.Condition`. If the missing seq does not arrive within `gap_timeout_ms`, it is given up and a
  late copy gets `409 STALE_SEQ`. Duplicates get the stored first answer; a different payload gets
  `409 PAYLOAD_MISMATCH`. Only one event per session is processed at a time, so rush-hour bursts
  never overspend a balance.
- **Ledger** (`app.py: process`): the decision pipeline of Problem Statement 10.2 (money in, frozen,
  funds, rules, hold capacity per Dhaka hour, freeze, apply), holds and analyst verdicts, internal transfers.
- **Features** (`features.py`): every built-in fact and feature of the keyword table, computed from the
  night's history (windows `[t-W, t]`, keys, filters, current-event inclusion).
- **Rule compiler** (`compiler.py`): each rule text is sent to an LLM with the full rule language and
  keyword table, and comes back as a compiled JSON rule (`when` / `then` / `stop`). Results are validated
  and cached by text. Disabled rules are not compiled. A failure gives `422 COMPILATION_FAILED`.
- **Rule evaluation**: rules run in (priority, id) order; strict JSON typing; missing facts make leaves
  false (except `is_missing`). Final decision is the most severe matched decision
  (DECLINE > HOLD > APPROVE); reason codes are the matched rules' reasons in evaluation order.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # main key
# optional:
#   GEMINI_API_KEYS=key2,key3        # more keys, used when one is rate-limited
#   GEMINI_MODELS=gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite
#   CEREBRAS_API_KEY / GROQ_API_KEY / OPENAI_API_KEY (+ OPENAI_BASE_URL, OPENAI_MODEL)
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

Keys are read from environment variables only; no key is stored in this repository.

### LLM reliability

- Every (key, model) pair is a candidate. On a retry the next candidate is used.
- 429 (quota) skips that pair for 15 minutes, 401/403/404 for 1 hour, 5xx for 1 minute.
- Each compile has a 7.2 s budget (the grader's limit is 8 s per request).
- A compiled rule is accepted only if every number said in the text appears in it, and every
  number in it was said in the text; otherwise it is compiled again.
- `GET /diag` and `GET /diag/all` show which keys and models work (never the keys themselves).

State is kept in memory, so run exactly **one** worker.

## Testing

```bash
python test_night0.py Night_Watch_Night_0.json --stub                 # engine only, official compiled rules
python test_night0.py Night_Watch_Night_0.json                        # with the LLM compiler
python test_night0.py Night_Watch_Night_0.json --url https://<app>    # against the deployed service
```

## Tech stack

Python 3, FastAPI, Uvicorn, httpx. Rule translation with Google Gemini (gemini-3.6-flash,
gemini-3.5-flash-lite, gemini-3.1-flash-lite), with optional Cerebras / Groq / OpenAI fallbacks.
Hosted on Railway, monitored with UptimeRobot.

## AI tools used

- Claude (Anthropic) as a coding assistant while building this service.
- An LLM API at runtime to translate rule texts into compiled rules.

## Credits

FastAPI, Uvicorn, httpx (open source). Problem, rule language and Night 0 data by Dept. of CSE, RUET.
