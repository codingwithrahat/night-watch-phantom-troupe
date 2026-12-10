"""Night Watch: real-time rule engine for Byte City Bank (RUET CSE Fest 2K27, Mission 01)."""
import asyncio
import json
import re
import time
import unicodedata
from datetime import date, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from compiler import compile_ruleset, facts_read
from features import (BUILTINS, FEATURES, IN_TYPES, MISSING, MONEY_TYPES, OUT_TYPES, _get,
                      compute_feature)

app = FastAPI(title="Night Watch")

EVENT_TYPES = {"ANALYST_VERDICT", "BENEFICIARY_ADD", "BILL_PAY", "CARD_TXN", "DEVICE_CHANGE",
               "LOGIN", "MFS_CASHOUT", "PASSWORD_RESET", "REMITTANCE_IN", "RULES_UPDATE",
               "SALARY_CREDIT", "SESSION_END", "SESSION_START", "SIM_SWAP", "TRANSFER"}
SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY_MODES = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}
SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}
ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------- validation
class Invalid(Exception):
    def __init__(self, code, status=400):
        self.code, self.status = code, status


def parse_ts(s):
    m = TS_RE.match(s) if isinstance(s, str) else None
    if not m:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def req(obj, key):
    if key not in obj or obj[key] is None:
        raise Invalid("MISSING_FIELD")
    return obj[key]


def v_str(obj, key):
    if not isinstance(req(obj, key), str):
        raise Invalid("INVALID_FIELD")


def v_int(obj, key, minimum=None):
    v = req(obj, key)
    if not is_int(v) or (minimum is not None and v < minimum):
        raise Invalid("INVALID_FIELD")


def v_enum(obj, key, values):
    v = req(obj, key)
    if not isinstance(v, str) or v not in values:
        raise Invalid("INVALID_FIELD")


def v_bool(obj, key):
    if not isinstance(req(obj, key), bool):
        raise Invalid("INVALID_FIELD")


def v_ts(obj, key):
    if parse_ts(req(obj, key)) is None:
        raise Invalid("INVALID_FIELD")


def v_obj(obj, key):
    v = req(obj, key)
    if not isinstance(v, dict):
        raise Invalid("INVALID_FIELD")
    return v


def v_customer(ev):
    c = v_obj(ev, "customer")
    v_str(c, "id")
    v_enum(c, "segment", SEGMENTS)
    v_enum(c, "age_band", AGE_BANDS)
    v_int(c, "account_age_days", 0)
    v_int(c, "last_active_days", 0)
    v_int(c, "avg_monthly_out", 0)
    v_str(c, "home_geo")


def v_memo(ev):
    if "memo" in ev and ev["memo"] is not None and not isinstance(ev["memo"], str):
        raise Invalid("INVALID_FIELD")


def validate(ev):
    """Returns nothing; raises Invalid. Session-independent checks only."""
    for k in ("session_id", "seq", "type", "ts", "received_at"):
        req(ev, k)
    if not isinstance(ev["type"], str):
        raise Invalid("INVALID_FIELD")
    if ev["type"] not in EVENT_TYPES:
        raise Invalid("UNKNOWN_TYPE")
    v_str(ev, "session_id")
    v_int(ev, "seq", 1)
    v_ts(ev, "ts")
    v_ts(ev, "received_at")
    if parse_ts(ev["received_at"]) < parse_ts(ev["ts"]):
        raise Invalid("INVALID_FIELD")
    t = ev["type"]
    if t == "SESSION_START":
        cfg = v_obj(ev, "config")
        v_ts(cfg, "night_start")
        v_ts(cfg, "night_end")
        v_int(cfg, "hold_capacity_per_hour", 0)
        v_int(cfg, "gap_timeout_ms", 0)
        accs = req(cfg, "accounts")
        if not isinstance(accs, list):
            raise Invalid("INVALID_FIELD")
        for a in accs:
            if not isinstance(a, dict):
                raise Invalid("INVALID_FIELD")
            v_str(a, "account_id")
            v_str(a, "customer_id")
            v_int(a, "balance", 0)
        v_obj(cfg, "rules")
    elif t == "RULES_UPDATE":
        v_obj(ev, "rules")
    elif t == "SESSION_END":
        pass
    elif t == "ANALYST_VERDICT":
        v_int(ev, "ref_seq", 1)
        v_enum(ev, "verdict", VERDICTS)
    else:
        v_customer(ev)
        if t == "BENEFICIARY_ADD":
            b = v_obj(ev, "beneficiary")
            v_str(b, "account_id")
            v_str(b, "bank")
            v_str(b, "name")
        elif t == "DEVICE_CHANGE":
            v_str(ev, "old_device_id")
            v_str(ev, "new_device_id")
        elif t == "LOGIN":
            v_str(ev, "device_id")
            v_str(ev, "geo")
            v_bool(ev, "success")
        elif t == "PASSWORD_RESET":
            v_str(ev, "device_id")
            v_str(ev, "method")
        elif t == "SIM_SWAP":
            pass
        else:  # money events
            v_str(ev, "account_id")
            v_int(ev, "amount", 1)
            if t == "BILL_PAY":
                v_str(ev, "biller_category")
            elif t == "CARD_TXN":
                v_str(ev, "card_id")
                m = v_obj(ev, "merchant")
                v_str(m, "id")
                v_str(m, "category")
                v_str(m, "country")
                v_enum(ev, "entry_mode", ENTRY_MODES)
            elif t == "MFS_CASHOUT":
                v_str(ev, "agent_id")
                v_str(ev, "geo")
                v_memo(ev)
            elif t == "REMITTANCE_IN":
                v_str(ev, "source_country")
            elif t == "SALARY_CREDIT":
                v_str(ev, "source")
            elif t == "TRANSFER":
                v_enum(ev, "rail", RAILS)
                v_str(ev, "device_id")
                v_str(ev, "geo")
                cp = v_obj(ev, "counterparty")
                v_str(cp, "account_id")
                v_str(cp, "bank")
                v_str(cp, "name")
                if "first_seen" not in cp:
                    raise Invalid("MISSING_FIELD")
                fs = cp["first_seen"]
                if fs is not None:
                    if not isinstance(fs, str) or not DATE_RE.match(fs):
                        raise Invalid("INVALID_FIELD")
                    try:
                        date.fromisoformat(fs)
                    except ValueError:
                        raise Invalid("INVALID_FIELD")
                v_memo(ev)


def payload_key(ev):
    e = {k: v for k, v in ev.items() if k != "received_at"}
    return json.dumps(e, sort_keys=True, ensure_ascii=False)


# ---------------------------------------------------------------- session state
class Session:
    def __init__(self, sid):
        self.sid = sid
        self.cond = asyncio.Condition()
        self.next_seq = 1
        self.stored = {}            # seq -> (status, body, payload_key)
        self.events = {}            # seq -> event (processed, valid)
        self.history = []           # (seq, t, event) in seq order
        self.accounts = {}          # account_id -> available balance
        self.frozen = set()
        self.ruleset = None         # compiled
        self.default = {"decision": "APPROVE", "reason": "NONE"}
        self.gap_ms = 1500
        self.hold_cap = 0
        self.holds_used = {}        # hour key -> count
        self.open_holds = {}        # seq -> event
        self.fraud_payees = set()
        self.waiters = 0
        self.gap_anchor = time.monotonic()


SESSIONS = {}


# ---------------------------------------------------------------- rule evaluation
def _type_ok(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if is_num(a) or is_num(b):
        return is_num(a) and is_num(b)
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str)
    return False


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _norm(s):
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fact, op, value):
    if op == "is_missing":
        return fact is MISSING or fact is None
    if fact is MISSING or fact is None:
        return False
    if op in ("eq", "neq"):
        if not _type_ok(fact, value):
            return False
        return (fact == value) if op == "eq" else (fact != value)
    if op in ("gt", "gte", "lt", "lte"):
        if not is_num(fact) or not is_num(value):
            return False
        return {"gt": fact > value, "gte": fact >= value,
                "lt": fact < value, "lte": fact <= value}[op]
    if op in ("in", "not_in"):
        if not isinstance(value, list):
            return False
        hit = any(_type_ok(fact, x) and fact == x for x in value)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(fact, str) or not isinstance(value, list):
            return False
        f = _norm(fact)
        return any(isinstance(x, str) and _norm(x) in f for x in value)
    return False


def eval_cond(c, getf):
    if "all" in c:
        return all(eval_cond(x, getf) for x in c["all"])
    if "any" in c:
        return any(eval_cond(x, getf) for x in c["any"])
    if "not" in c:
        return not eval_cond(c["not"], getf)
    return eval_leaf(getf(c["fact"]), c["op"], c.get("value"))


def make_fact_getter(sess, ev, ev_t, dt):
    cache = {}
    t = ev["type"]

    def builtin(name):
        if name == "account.balance":
            return sess.accounts.get(ev["account_id"], MISSING) if t in OUT_TYPES else MISSING
        if name == "txn.hour":
            return dt.hour if t in OUT_TYPES else MISSING
        if name == "txn.geo_is_home":
            if t in OUT_TYPES and isinstance(ev.get("geo"), str):
                return ev["geo"] == _get(ev, "customer.home_geo")
            return MISSING
        if name == "txn.amount_pct_of_monthly_avg":
            if t not in OUT_TYPES:
                return MISSING
            avg = _get(ev, "customer.avg_monthly_out")
            avg = avg if is_num(avg) else 0
            return (ev["amount"] * 100) // max(1, avg)
        if t != "TRANSFER":
            return MISSING
        cp = ev["counterparty"]
        if name == "counterparty.is_new":
            return cp.get("first_seen") is None
        if name == "counterparty.first_seen_days":
            if cp.get("first_seen") is None:
                return MISSING
            return (dt.date() - date.fromisoformat(cp["first_seen"])).days
        if name == "counterparty.confirmed_fraud":
            return cp["account_id"] in sess.fraud_payees
        if name == "counterparty.mins_since_beneficiary_add":
            cid = _get(ev, "customer.id")
            last = None
            for (_s, tt, e) in sess.history:
                if (e["type"] == "BENEFICIARY_ADD" and _get(e, "customer.id") == cid
                        and _get(e, "beneficiary.account_id") == cp["account_id"]):
                    last = tt
            if last is None:
                return MISSING
            return int((ev_t - last) // 60)
        return MISSING

    def getf(name):
        if name in cache:
            return cache[name]
        if name.startswith("event."):
            v = _get(ev, name[6:])
        elif name in BUILTINS:
            v = builtin(name)
        elif name in FEATURES:
            v = compute_feature(name, ev, ev_t, sess.history)
        else:
            v = MISSING
        cache[name] = v
        return v
    return getf


def run_rules(sess, ev, ev_t, dt):
    rs = sess.ruleset
    getf = make_fact_getter(sess, ev, ev_t, dt)
    matched = []
    if rs is not None:
        for r in rs["rules"]:
            if not r["enabled"]:
                continue
            if eval_cond(r["when"], getf):
                matched.append(r)
                if r["stop"]:
                    break
    if matched:
        decision = max((r["then"]["decision"] for r in matched), key=lambda d: SEVERITY[d])
        reasons = []
        for r in matched:
            rc = r["then"]["reason"]
            if rc != "NONE" and rc not in reasons:
                reasons.append(rc)
        if not reasons:
            reasons = ["NONE"]
    else:
        decision = sess.default.get("decision", "APPROVE")
        reasons = [sess.default.get("reason", "NONE")]
    facts = {}
    if rs is not None:
        for name in facts_read(rs):
            v = getf(name)
            facts[name] = None if v is MISSING else v
    return decision, reasons, matched, facts


# ---------------------------------------------------------------- processing
def fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


async def process(sess, ev):
    """Process a valid, new, in-order event. Returns (status, body)."""
    t = ev["type"]
    dt = parse_ts(ev["ts"])
    ev_t = dt.timestamp()

    if t == "RULES_UPDATE":
        try:
            compiled = await compile_ruleset(ev["rules"])
        except Exception:
            return 422, {"error": "COMPILATION_FAILED"}
        sess.ruleset = compiled
        sess.default = compiled["default"]
        return 200, dict(ACK)

    if t == "ANALYST_VERDICT":
        ref = ev["ref_seq"]
        if ref in sess.open_holds:
            held = sess.open_holds.pop(ref)
            if ev["verdict"] == "FRAUD":
                sess.accounts[held["account_id"]] += held["amount"]
            else:
                if held["type"] == "TRANSFER" and held.get("rail") == "INTERNAL":
                    to = held["counterparty"]["account_id"]
                    if to in sess.accounts:
                        sess.accounts[to] += held["amount"]
        refev = sess.events.get(ref)
        if ev["verdict"] == "FRAUD" and refev is not None and refev["type"] == "TRANSFER":
            sess.fraud_payees.add(refev["counterparty"]["account_id"])
        return 200, dict(ACK)

    if t not in MONEY_TYPES:
        return 200, dict(ACK)

    acc = ev["account_id"]
    amt = ev["amount"]
    if t in IN_TYPES:
        sess.accounts[acc] += amt
        return 200, {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [],
                     "actions": [], "balance_after": sess.accounts[acc], "facts": {},
                     "explanation": f"Money coming in: credited {amt} Taka. No rules apply."}
    if acc in sess.frozen:
        return 200, {"decision": "DECLINE", "reason_codes": ["ACCOUNT_FROZEN"], "matched_rules": [],
                     "actions": [], "balance_after": sess.accounts[acc], "facts": {},
                     "explanation": "DECLINE: the source account is frozen."}
    if sess.accounts[acc] < amt:
        return 200, {"decision": "DECLINE", "reason_codes": ["INSUFFICIENT_FUNDS"],
                     "matched_rules": [], "actions": [], "balance_after": sess.accounts[acc],
                     "facts": {},
                     "explanation": f"DECLINE: available balance {sess.accounts[acc]} is lower than {amt}."}

    decision, reasons, matched, facts = run_rules(sess, ev, ev_t, dt)
    expl_rule = (f"{decision} by " + ", ".join(f"{r['id']} ({r['then']['reason']})" for r in matched)
                 if matched else f"{decision} by default ({reasons[0]})")

    hour_key = dt.strftime("%Y-%m-%dT%H")
    if decision == "HOLD":
        if sess.holds_used.get(hour_key, 0) >= sess.hold_cap:
            decision = "APPROVE"
            reasons = ["HOLD_CAPACITY_EXCEEDED"]
            expl_rule += "; analyst capacity for this hour used up, so approved"
        else:
            sess.holds_used[hour_key] = sess.holds_used.get(hour_key, 0) + 1

    actions = []
    if decision == "DECLINE" and any(r["then"]["decision"] == "DECLINE" and r["then"]["freeze"]
                                     for r in matched):
        actions = [{"type": "FREEZE", "account_id": acc}]
        sess.frozen.add(acc)

    if decision == "APPROVE":
        sess.accounts[acc] -= amt
        if t == "TRANSFER" and ev["rail"] == "INTERNAL":
            to = ev["counterparty"]["account_id"]
            if to in sess.accounts:
                sess.accounts[to] += amt
    elif decision == "HOLD":
        sess.accounts[acc] -= amt
        sess.open_holds[ev["seq"]] = ev

    fact_txt = ", ".join(f"{k}={fmt(v)}" for k, v in facts.items())
    return 200, {"decision": decision, "reason_codes": reasons,
                 "matched_rules": [r["id"] for r in matched], "actions": actions,
                 "balance_after": sess.accounts[acc], "facts": facts,
                 "explanation": expl_rule + (f"; facts: {fact_txt}." if fact_txt else ".")}


async def start_session(ev):
    cfg = ev["config"]
    sess = Session(ev["session_id"])
    for a in cfg["accounts"]:
        sess.accounts[a["account_id"]] = a["balance"]
    sess.gap_ms = cfg["gap_timeout_ms"]
    sess.hold_cap = cfg["hold_capacity_per_hour"]
    rs = cfg["rules"]
    sess.default = rs.get("default") or sess.default
    try:
        compiled = await compile_ruleset(rs)
        sess.ruleset = compiled
        sess.default = compiled["default"]
        res = (200, dict(ACK))
    except Exception:
        sess.ruleset = None
        res = (422, {"error": "COMPILATION_FAILED"})
    return sess, res


def finish(sess, ev, status, body):
    s = ev["seq"]
    sess.stored[s] = (status, body, payload_key(ev))
    sess.events[s] = ev
    sess.history.append((s, parse_ts(ev["ts"]).timestamp(), ev))
    sess.next_seq = s + 1
    sess.gap_anchor = time.monotonic()


_start_locks = {}


async def handle(ev):
    validate(ev)
    sid, s, t = ev["session_id"], ev["seq"], ev["type"]

    if t == "SESSION_START" and sid not in SESSIONS:
        lock = _start_locks.setdefault(sid, asyncio.Lock())
        async with lock:
            if sid not in SESSIONS:
                if s != 1:
                    raise Invalid("UNKNOWN_SESSION")
                sess, (status, body) = await start_session(ev)
                finish(sess, ev, status, body)
                SESSIONS[sid] = sess
                return status, body

    sess = SESSIONS.get(sid)
    if sess is None:
        raise Invalid("UNKNOWN_SESSION")
    if t in MONEY_TYPES:
        if ev["account_id"] not in sess.accounts:
            raise Invalid("UNKNOWN_ACCOUNT")
        if t == "TRANSFER" and ev["rail"] == "INTERNAL" \
                and ev["counterparty"]["account_id"] not in sess.accounts:
            raise Invalid("UNKNOWN_ACCOUNT")

    async with sess.cond:
        sess.waiters += 1
        if sess.waiters == 1 and s > sess.next_seq:
            sess.gap_anchor = time.monotonic()
        try:
            while True:
                if s in sess.stored:
                    status, body, pk = sess.stored[s]
                    if pk != payload_key(ev):
                        return 409, {"error": "PAYLOAD_MISMATCH"}
                    return status, body
                if s < sess.next_seq:
                    return 409, {"error": "STALE_SEQ"}
                if s == sess.next_seq:
                    if t == "SESSION_START":  # a second start with another seq: treat as stale
                        return 409, {"error": "STALE_SEQ"}
                    status, body = await process(sess, ev)
                    finish(sess, ev, status, body)
                    sess.cond.notify_all()
                    return status, body
                # s > next_seq: wait for the gap to fill, or give it up
                remaining = sess.gap_ms / 1000.0 - (time.monotonic() - sess.gap_anchor)
                if remaining <= 0:
                    sess.next_seq += 1          # give up the missing seq
                    sess.gap_anchor = time.monotonic()
                    sess.cond.notify_all()
                    continue
                try:
                    await asyncio.wait_for(sess.cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    pass
        finally:
            sess.waiters -= 1


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request):
    raw = await request.body()
    try:
        ev = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    if not isinstance(ev, dict):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    try:
        status, body = await handle(ev)
    except Invalid as e:
        return JSONResponse({"error": e.code}, status_code=e.status)
    return JSONResponse(body, status_code=status)


_diag_cache = {}


async def _cached(name, fn):
    """Diagnostics call the LLM, so repeat visits within 60 s get the saved result
    (keeps strangers from using up our API quota)."""
    hit = _diag_cache.get(name)
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    res = await fn()
    _diag_cache[name] = (time.monotonic(), res)
    return res


@app.get("/diag/all")
async def diag_all():
    """Tests every key + model once with a tiny call. Shows key1, key2, ... never the keys."""
    from compiler import ping_all
    return await _cached("all", ping_all)


@app.get("/diag")
async def diag():
    return await _cached("one", _diag)


async def _diag():
    """Checks the LLM setup without revealing the key."""
    import os
    from compiler import _call_llm, _candidates
    info = {k: bool(os.environ.get(k)) for k in
            ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GROQ_API_KEY", "CEREBRAS_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    try:
        info["try_order"] = [f"{p.split('//')[-1].split('/')[0]}:{m}" for p, _k, m in _candidates()]
    except Exception as e:
        info["try_order"] = str(e)
    t = time.monotonic()
    try:
        raw = await asyncio.wait_for(_call_llm("If the amount is 5 or more, approve it with no fraud reason "
                                               "and keep checking the rest."), timeout=15)
        info["llm"] = "ok"
        info["sample"] = raw[:200]
    except Exception as e:
        info["llm"] = "error"
        info["detail"] = repr(e)[:300].replace(os.environ.get("GEMINI_API_KEY") or "\0", "***")
    info["seconds"] = round(time.monotonic() - t, 2)
    info["cached_rules"] = len(__import__("compiler")._cache)
    return info
