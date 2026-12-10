"""Replays Night_Watch_Night_0.json against the app and compares every response.

Usage:
  python test_night0.py path/to/Night_Watch_Night_0.json          # uses the LLM compiler (needs a key)
  python test_night0.py path/to/Night_Watch_Night_0.json --stub   # uses the official compiled rules from Rule Language 1.7
  python test_night0.py night.json --url https://your-app.example  # test a deployed service
"""
import asyncio
import json
import sys

import httpx

ATO02 = {"when": {"all": [
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    {"fact": "counterparty.is_new", "op": "eq", "value": True},
    {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
             {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]},
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}, "stop": True}
ATO03 = {"when": {"all": [
    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]},
    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}, "stop": False}

GRADED = ["decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts", "error"]


async def main():
    path = sys.argv[1]
    stub = "--stub" in sys.argv
    url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else None
    night = json.load(open(path, encoding="utf-8"))
    if url:
        client = httpx.AsyncClient(base_url=url, timeout=30)
    else:
        from app import app
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=30)
    if stub and not url:
        import compiler
        for d in night["deliveries"]:
            ev = d["event"]
            rs = ev.get("rules") or (ev.get("config") or {}).get("rules")
            if rs:
                for r in rs["rules"]:
                    compiler.preload(r["text"], ATO02 if r["id"] == "R-ATO-02" else ATO03)

    # make every session id unique per run so a deployed server can be re-tested
    import uuid
    sid = "T-" + uuid.uuid4().hex[:8]

    async def send(d):
        ev = dict(d["event"])
        ev["session_id"] = sid
        r = await client.post("/decide", json=ev)
        return d, r.status_code, r.json()

    dels = night["deliveries"]
    results = []
    i = 0
    while i < len(dels):
        d = dels[i]
        if d["wave"] == "seq":
            results.append(await send(d))
            i += 1
        else:
            block = []
            while i < len(dels) and dels[i]["wave"] == d["wave"] and dels[i].get("block") == d.get("block"):
                block.append(dels[i])
                i += 1

            async def staggered(k, x):
                await asyncio.sleep(0.03 * k)
                return await send(x)
            results += await asyncio.gather(*[staggered(k, x) for k, x in enumerate(block)])

    ok = bad = 0
    for d, st, body in results:
        exp = d["body"]
        errs = []
        if st != d["status"]:
            errs.append(f"status {st} != {d['status']}")
        for f in GRADED:
            if f in exp and exp[f] != body.get(f):
                errs.append(f"{f}: got {body.get(f)!r} expected {exp[f]!r}")
        seq = d["event"].get("seq")
        if errs:
            bad += 1
            print(f"FAIL seq {seq} {d['event'].get('type')}: " + "; ".join(errs))
        else:
            ok += 1
            print(f"ok   seq {seq} {d['event'].get('type')}")
    print(f"\n{ok} ok, {bad} failed")


asyncio.run(main())
