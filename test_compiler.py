"""Checks the LLM compiler on tricky rule texts written in the desk's conventions."""
import asyncio, json, os, sys, time
import compiler

CASES = [
 ("If the payee has been confirmed as a fraudster by the bank's analysts, decline it as mule activity and freeze the account, and don't check any further rules.",
  {"when":{"fact":"counterparty.confirmed_fraud","op":"eq","value":True},"then":{"decision":"DECLINE","reason":"MULE_ACTIVITY","freeze":True},"stop":True}),
 ("Hold it for the analysts as card testing when the same card already made 3 or more card payments of 100 Taka or less in the 10 minutes before this one, and keep checking the rest.",
  {"when":{"fact":"f.small_card_10m","op":"gte","value":3},"then":{"decision":"HOLD","reason":"CARD_TESTING","freeze":False},"stop":False}),
 ("If it is not the case that both the merchant's country is \"BD\" and the card was used at a point of sale, and the amount is more than 20000 Taka, decline it as card testing and keep checking the rest.",
  {"when":{"all":[{"not":{"all":[{"fact":"event.merchant.country","op":"eq","value":"BD"},{"fact":"event.entry_mode","op":"eq","value":"POS"}]}},{"fact":"event.amount","op":"gt","value":20000}]},"then":{"decision":"DECLINE","reason":"CARD_TESTING","freeze":False},"stop":False}),
 ("When the memo contains any of these, ignoring case: \"invest\", \"lottery\", \"পুরস্কার\", and the customer is aged 60 or more, hold it as a social engineering scam and don't check any further rules.",
  {"when":{"all":[{"fact":"event.memo","op":"contains_any","value":["invest","lottery","পুরস্কার"]},{"fact":"event.customer.age_band","op":"eq","value":"60+"}]},"then":{"decision":"HOLD","reason":"SOCIAL_ENGINEERING_SCAM","freeze":False},"stop":True}),
 ("If the customer was last active 365 days ago or more and the amount is at least 90 percent of the account's balance, wait, decline it as a dormant reactivation and keep checking the rest.",
  None),
 ("Approve it with no fraud reason and don't check any further rules if the transfer is sent by RTGS and the payee's bank is one of these: \"Sonali Bank\", \"Janata Bank\".",
  {"when":{"all":[{"fact":"event.rail","op":"eq","value":"RTGS"},{"fact":"event.counterparty.bank","op":"in","value":["Sonali Bank","Janata Bank"]}]},"then":{"decision":"APPROVE","reason":"NONE","freeze":False},"stop":True}),
 ("If 3 or more different accounts have sent transfers to this same payee account in the 15 minutes before this one, this transfer included, hold it as mule activity and keep checking the rest.",
  {"when":{"fact":"f.senders_15m","op":"gte","value":3},"then":{"decision":"HOLD","reason":"MULE_ACTIVITY","freeze":False},"stop":False}),
 ("Decline it as an account takeover if the customer's risk score is more than 80, and keep checking the rest.",
  {"when":{"fact":"unknown","op":"gt","value":80},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":False},"stop":False}),
 ("If whether the payee is new equals the number 1, hold it as mule activity and keep checking the rest.",
  {"when":{"fact":"counterparty.is_new","op":"eq","value":1},"then":{"decision":"HOLD","reason":"MULE_ACTIVITY","freeze":False},"stop":False}),
 ("If the memo is missing or null and the customer's segment is none of these: \"STUDENT\", hold it as mule activity and keep checking the rest.",
  {"when":{"all":[{"fact":"event.memo","op":"is_missing","value":None},{"fact":"event.customer.segment","op":"not_in","value":["STUDENT"]}]},"then":{"decision":"HOLD","reason":"MULE_ACTIVITY","freeze":False},"stop":False}),
 ("Hold it as an account takeover and keep checking the rest when either the latest password reset of this customer was done by \"CALL_CENTER\" or the customer's password was reset 30 minutes ago or less.",
  {"when":{"any":[{"fact":"f.last_reset_method","op":"eq","value":"CALL_CENTER"},{"fact":"f.mins_since_reset","op":"lte","value":30}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":False},"stop":False}),
 ("If the account's outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 30 minutes before this one add up to 40000 Taka or more, counting this one too, decline it as mule activity and keep checking the rest.",
  {"when":{"fact":"f.out_sum_30m_inc","op":"gte","value":40000},"then":{"decision":"DECLINE","reason":"MULE_ACTIVITY","freeze":False},"stop":False}),
 ("If the amount equals the string \"7000\", decline it with no fraud reason and keep checking the rest.",
  {"when":{"fact":"event.amount","op":"eq","value":"7000"},"then":{"decision":"DECLINE","reason":"NONE","freeze":False},"stop":False}),
 ("If the event happened at an hour of 1 or more and the hour is 4 or less, and the place of the event is not the customer's home, hold it as an account takeover and keep checking the rest.",
  None),
]

def norm(c):
    if "all" in c: return {"all":[norm(x) for x in c["all"]]}
    if "any" in c: return {"any":[norm(x) for x in c["any"]]}
    if "not" in c: return {"not":norm(c["not"])}
    f=c["fact"]
    if f not in compiler.ALL_KEYWORDS and not f.startswith("event."): f="unknown"
    v=c.get("value")
    if c["op"]=="is_missing": v=None
    return {"fact":f,"op":c["op"],"value":v}

async def main():
    ok=0; tot=0
    async def one(text, exp):
        t=time.time()
        try: got=await compiler.compile_text(text)
        except Exception as e: return text, exp, None, str(e), time.time()-t
        return text, exp, got, None, time.time()-t
    res=await asyncio.gather(*[one(t,e) for t,e in CASES])
    for text, exp, got, err, dt in res:
        if err: print("ERR", round(dt,1), err[:100], "|", text[:60]); tot+=1; continue
        g={"when":norm(got["when"]),"then":got["then"],"stop":got["stop"]}
        if exp is None:
            print("INFO", round(dt,1), json.dumps(g, ensure_ascii=False)); continue
        tot+=1
        e={"when":norm(exp["when"]),"then":exp["then"],"stop":exp["stop"]}
        if g==e: ok+=1; print("ok  ", round(dt,1), text[:70])
        else: print("FAIL", round(dt,1), text[:70], "\n   got", json.dumps(g, ensure_ascii=False), "\n   exp", json.dumps(e, ensure_ascii=False))
    print(ok, "/", tot)
asyncio.run(main())
