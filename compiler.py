"""Turns a rule's English text into a compiled rule, using an LLM.

Provider is chosen by environment variables:
  LLM_PROVIDER = anthropic | openai | gemini   (auto-detected from the key if unset)
  ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
  LLM_MODEL    = model name (optional)
"""
import asyncio
import hashlib
import json
import os
import re

import httpx

from features import ALL_KEYWORDS

HERE = os.path.dirname(os.path.abspath(__file__))
RULE_LANGUAGE = open(os.path.join(HERE, "rule_language.txt"), encoding="utf-8").read()

SYSTEM_PROMPT = """You are the rule compiler of Night Watch, a bank fraud rule engine.
You receive ONE rule text in English. Translate it into exactly one compiled rule, following the
specification below exactly. Use only keywords from the keyword table for facts.

Output rules:
- Output ONLY a JSON object, no prose, no markdown fences:
  {"when": <condition>, "then": {"decision": "APPROVE"|"HOLD"|"DECLINE", "reason": <REASON>, "freeze": true|false}, "stop": true|false}
- condition is {"fact": keyword, "op": operator, "value": value} or {"all": [...]} or {"any": [...]} or {"not": condition}.
- Operators: eq, neq, gt, gte, lt, lte, in, not_in, contains_any, is_missing.
- Boundaries: "X or more"/"at least X" = gte; "X or less"/"no more than X" = lte; "more than X" = gt; "less than X" = lt.
- "N minutes ago or less" about a past event = the f.mins_since_* feature lte N.
- Event fields use "event.<path>" (e.g. event.amount, event.rail, event.customer.segment, event.memo, event.type).
- Values keep exact JSON types: numbers as integers, booleans as true/false, strings exactly as quoted in the text
  (case, spacing and Bangla kept). If the text names a different type ("the number 1", "the string \\"7000\\""),
  use that type literally.
- Published enum values said in words map to the exact enum: "sent by RTGS" -> "RTGS", "elderly customers" ->
  "ELDERLY", "aged 60 or more" -> event.customer.age_band eq "60+", "online" -> "ONLINE", "at a point of sale" -> "POS".
- "is one of" = in, "is none of" = not_in (always arrays, all elements in order). "contains any of these, ignoring case" = contains_any.
- "it is not the case that ..." = not over the whole group. "is missing or null" = is_missing (value null).
- "is not equal to" / "is something other than" = neq.
- "it's a transfer" / "is a card payment" etc. means event.type eq "TRANSFER" / "CARD_TXN" ... UNLESS it is part of a
  phrase that exactly names a keyword (for example "a transfer to a payee they have never paid before" is
  counterparty.is_new eq true, with no separate event.type leaf). Do not add conditions that are not said.
- "freeze": true only if the text says to freeze the account; otherwise false.
- "stop": true if the text says "don't check any further rules", false if "keep checking the rest".
- Reasons: account takeover=ACCOUNT_TAKEOVER, mule activity=MULE_ACTIVITY, social engineering scam=SOCIAL_ENGINEERING_SCAM,
  card testing=CARD_TESTING, dormant reactivation=DORMANT_REACTIVATION, no fraud reason=NONE.
- Features exist only for the exact windows in the table. If the text mentions something the table does not define
  (a risk score, a window that does not exist, an unknown feature), still produce the leaf but use a fact name
  starting with "unknown." (for example "unknown.risk_score"); the engine treats it as missing.
- txn.amount_pct_of_monthly_avg is ONLY the amount as a percent of the customer's average monthly outgoing amount.
  A percent of anything else (balance, a limit, ...) is not defined: use an "unknown." fact.
- Match the counted event kinds, key (same account / customer / card / device / payee), filter, window and whether
  the current event counts, to pick exactly the one feature keyword that fits.

=== SPECIFICATION ===
""" + RULE_LANGUAGE


_cache = {}
_locks = {}


def _extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    s = text.find("{")
    e = text.rfind("}")
    return json.loads(text[s:e + 1])


VALID_OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
VALID_DEC = {"APPROVE", "HOLD", "DECLINE"}
VALID_REASON = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING",
                "DORMANT_REACTIVATION", "NONE"}


def _check_cond(c, depth=0):
    if depth > 12 or not isinstance(c, dict):
        raise ValueError("bad condition")
    if "all" in c:
        if not isinstance(c["all"], list):
            raise ValueError("all")
        for x in c["all"]:
            _check_cond(x, depth + 1)
    elif "any" in c:
        if not isinstance(c["any"], list):
            raise ValueError("any")
        for x in c["any"]:
            _check_cond(x, depth + 1)
    elif "not" in c:
        _check_cond(c["not"], depth + 1)
    else:
        if c.get("op") not in VALID_OPS or not isinstance(c.get("fact"), str):
            raise ValueError("leaf")
        if "value" not in c:
            c["value"] = None


def validate_compiled(r):
    _check_cond(r["when"])
    th = r["then"]
    if th.get("decision") not in VALID_DEC or th.get("reason") not in VALID_REASON:
        raise ValueError("then")
    th["freeze"] = bool(th.get("freeze", False)) and th["decision"] == "DECLINE"
    r["stop"] = bool(r.get("stop", False))
    return r


async def _call_llm(text, attempt=0):
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if not provider:
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        else:
            raise RuntimeError("no LLM key configured")
    user = "Rule text:\n" + text + "\n\nReturn only the JSON object."
    timeout = float(os.environ.get("LLM_TIMEOUT", "3.5"))
    async with httpx.AsyncClient(timeout=timeout) as client:
        if provider == "anthropic":
            model = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                         "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": model, "max_tokens": 1500, "temperature": 0,
                      "system": [{"type": "text", "text": SYSTEM_PROMPT,
                                  "cache_control": {"type": "ephemeral"}}],
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        if provider == "openai":
            model = os.environ.get("LLM_MODEL", "gpt-4.1")
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            r = await client.post(
                base + "/chat/completions",
                headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                json={"model": model, "temperature": 0,
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if provider == "gemini":
            models = [m.strip() for m in os.environ.get(
                "LLM_MODEL", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-flash-latest").split(",") if m.strip()]
            model = models[attempt % len(models)]  # on retry, switch model (helps with 429 limits)
            gen = {"temperature": 0, "responseMimeType": "application/json"}
            level = os.environ.get("GEMINI_THINKING", "low")
            if model.startswith("gemini-2.5"):
                gen["thinkingConfig"] = {"thinkingBudget": 0}
            elif level != "default":
                gen["thinkingConfig"] = {"thinkingLevel": level}
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                      "contents": [{"role": "user", "parts": [{"text": user}]}],
                      "generationConfig": gen})
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raise RuntimeError("unknown provider")


async def compile_text(text):
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if h in _cache:
        return _cache[h]
    lock = _locks.setdefault(h, asyncio.Lock())
    async with lock:
        if h in _cache:
            return _cache[h]
        last = None
        attempt = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(os.environ.get("COMPILE_BUDGET", "7.2"))
        while loop.time() < deadline - 0.3:
            try:
                raw = await asyncio.wait_for(_call_llm(text, attempt), timeout=deadline - loop.time())
                r = validate_compiled(_extract_json(raw))
                _cache[h] = r
                return r
            except Exception as ex:  # retry while there is time (429, bad JSON, ...)
                last = ex
                attempt += 1
                print("compile attempt failed:", repr(ex)[:300], flush=True)
                await asyncio.sleep(0.3)
        raise RuntimeError(f"compile failed: {last}")


def preload(text, compiled):
    """For tests: put a known compilation in the cache."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    _cache[h] = validate_compiled(json.loads(json.dumps(compiled)))


async def compile_ruleset(rs):
    rules = rs.get("rules") or []
    # disabled rules are skipped completely, so they are not compiled
    enabled = [r for r in rules if isinstance(r, dict) and r.get("enabled", True) is True]
    results = await asyncio.gather(*[compile_text(r.get("text", "")) for r in enabled])
    out = []
    for r, c in zip(enabled, results):
        out.append({"id": r["id"], "priority": r.get("priority", 0),
                    "enabled": bool(r.get("enabled", True)),
                    "when": c["when"], "then": c["then"], "stop": c["stop"]})
    out.sort(key=lambda x: (x["priority"], x["id"]))
    return {"default": rs.get("default") or {"decision": "APPROVE", "reason": "NONE"},
            "rules": out}


def facts_read(compiled_rs):
    """Keyword-table facts read by enabled rules (no event.* and no unknown names)."""
    names = []

    def walk(c):
        if "all" in c:
            for x in c["all"]:
                walk(x)
        elif "any" in c:
            for x in c["any"]:
                walk(x)
        elif "not" in c:
            walk(c["not"])
        else:
            f = c["fact"]
            if f in ALL_KEYWORDS and f not in names:
                names.append(f)
    for r in compiled_rs["rules"]:
        if r["enabled"]:
            walk(r["when"])
    return names
