"""Keyword table: built-in facts and features (Rule Language section 2)."""

MISSING = object()

OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
IN_TYPES = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_TYPES = OUT_TYPES | IN_TYPES


def _get(ev, path):
    cur = ev
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return MISSING
        cur = cur[p]
    if cur is None:
        return MISSING
    return cur


KEYS = {
    "account": lambda e: _get(e, "account_id"),
    "customer": lambda e: _get(e, "customer.id"),
    "card": lambda e: _get(e, "card_id"),
    "device": lambda e: _get(e, "device_id"),
    "payee": lambda e: _get(e, "counterparty.account_id"),
}


def f_fail(e):
    return _get(e, "success") is False


def f_ok(e):
    return _get(e, "success") is True


def f_big(e):
    a = _get(e, "amount")
    return isinstance(a, int) and not isinstance(a, bool) and a >= 10000


def f_small(e):
    a = _get(e, "amount")
    return isinstance(a, int) and not isinstance(a, bool) and a <= 100


def f_new_payee(e):
    return _get(e, "counterparty.first_seen") is MISSING


# name -> spec
# kind: count | distinct | sum | max | last | since
FEATURES = {}


def F(name, kind, types, key, window=None, inc=False, flt=None, field=None):
    FEATURES[name] = dict(kind=kind, types=set(types), key=key, window=window,
                          inc=inc, flt=flt, field=field)


OUT = list(OUT_TYPES)
F("f.agents_90m", "distinct", ["MFS_CASHOUT"], "account", 90, True, field="agent_id")
F("f.bills_20m", "count", ["BILL_PAY"], "account", 20)
F("f.card_30m", "count", ["CARD_TXN"], "card", 30)
F("f.card_cnt_5m", "count", ["CARD_TXN"], "card", 5)
F("f.card_count_10m", "count", ["CARD_TXN"], "card", 10)
F("f.card_max_120m", "max", ["CARD_TXN"], "card", 120, True, field="amount")
F("f.card_max_30m", "max", ["CARD_TXN"], "card", 30, field="amount")
F("f.card_txn_15m", "count", ["CARD_TXN"], "card", 15)
F("f.cash_count_60m", "count", ["MFS_CASHOUT"], "customer", 60)
F("f.cash_max_45m", "max", ["MFS_CASHOUT"], "account", 45, field="amount")
F("f.cashouts_10m", "count", ["MFS_CASHOUT"], "account", 10)
F("f.cp_senders_30m", "distinct", ["TRANSFER"], "payee", 30, True, field="account_id")
F("f.cust_amt_60m", "sum", ["TRANSFER", "LOGIN"], "customer", 60, field="amount")
F("f.dev_big_60m", "count", ["TRANSFER", "MFS_CASHOUT"], "device", 60, flt=f_big)
F("f.dev_fail_30m", "count", ["LOGIN"], "device", 30, flt=f_fail)
F("f.dev_people_60m", "distinct", ["LOGIN", "TRANSFER"], "device", 60, field="customer.id")
F("f.devices_60m", "distinct", ["LOGIN"], "customer", 60, field="device_id")
F("f.failed_25m", "count", ["LOGIN"], "customer", 25, flt=f_fail)
for n in (20, 30, 45, 60):
    F(f"f.failed_logins_{n}m", "count", ["LOGIN"], "customer", n, flt=f_fail)
F("f.last_memo", "last", ["TRANSFER"], "account", field="memo")
F("f.last_out_memo", "last", ["TRANSFER", "MFS_CASHOUT"], "account", field="memo")
F("f.last_reset_method", "last", ["PASSWORD_RESET"], "customer", field="method")
F("f.mins_since_device_change", "since", ["DEVICE_CHANGE"], "customer")
F("f.mins_since_fail", "since", ["LOGIN"], "customer", flt=f_fail)
F("f.mins_since_login", "since", ["LOGIN"], "customer", flt=f_ok)
F("f.mins_since_out", "since", OUT, "account")
F("f.mins_since_reset", "since", ["PASSWORD_RESET"], "customer")
F("f.mins_since_sim_swap", "since", ["SIM_SWAP"], "customer")
F("f.new_device", "last", ["DEVICE_CHANGE"], "customer", field="new_device_id")
F("f.out_cnt_60m", "count", OUT, "account", 60)
for n in (10, 15, 20, 25, 30):
    F(f"f.out_count_{n}m", "count", OUT, "account", n)
F("f.out_new_sum_90m", "sum", ["TRANSFER"], "account", 90, flt=f_new_payee, field="amount")
F("f.out_sum_30m_inc", "sum", OUT, "account", 30, True, field="amount")
for n in (15, 30, 60, 90):
    F(f"f.out_sum_{n}m", "sum", OUT, "account", n, field="amount")
F("f.payers_60m", "distinct", ["TRANSFER"], "payee", 60, field="account_id")
F("f.senders_15m", "distinct", ["TRANSFER"], "payee", 15, True, field="account_id")
F("f.senders_to_cp_60m", "distinct", ["TRANSFER"], "payee", 60, True, field="account_id")
F("f.small_card_10m", "count", ["CARD_TXN"], "card", 10, flt=f_small)
F("f.tr_max_60m", "max", ["TRANSFER"], "account", 60, field="amount")

BUILTINS = {
    "account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}


def _tag(v):
    # JSON type tag so values of different types differ
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, (int, float)):
        return ("n", v)
    if isinstance(v, str):
        return ("s", v)
    return ("o", repr(v))


def compute_feature(name, ev, ev_t, history):
    """history: list of (seq, t_epoch, event) already processed, seq order."""
    spec = FEATURES[name]
    keyf = KEYS[spec["key"]]
    k = keyf(ev)
    if k is MISSING:
        return MISSING
    W = spec["window"]
    kind = spec["kind"]

    def qualifies(e):
        if e["type"] not in spec["types"]:
            return False
        ke = keyf(e)
        if ke is MISSING or _tag(ke) != _tag(k):
            return False
        if spec["flt"] and not spec["flt"](e):
            return False
        return True

    items = []
    for (_s, t, e) in history:
        if W is not None and not (ev_t - W * 60 <= t <= ev_t):
            continue
        if qualifies(e):
            items.append((t, e))
    if spec["inc"] and qualifies(ev):
        items.append((ev_t, ev))

    if kind == "count":
        return len(items)
    if kind == "sum":
        s = 0
        for _t, e in items:
            a = _get(e, spec["field"])
            if isinstance(a, (int, float)) and not isinstance(a, bool):
                s += a
        return s
    if kind == "max":
        vals = [_get(e, spec["field"]) for _t, e in items]
        vals = [a for a in vals if isinstance(a, (int, float)) and not isinstance(a, bool)]
        return max(vals) if vals else MISSING
    if kind == "distinct":
        vals = set()
        for _t, e in items:
            v = _get(e, spec["field"])
            if v is not MISSING:
                vals.add(_tag(v))
        return len(vals)
    if kind == "last":
        if not items:
            return MISSING
        return _get(items[-1][1], spec["field"])
    if kind == "since":
        if not items:
            return MISSING
        return int((ev_t - items[-1][0]) // 60)
    return MISSING


ALL_KEYWORDS = set(FEATURES) | BUILTINS
