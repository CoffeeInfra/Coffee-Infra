#!/usr/bin/env python3
"""Author the `agent` category: deterministic multi-turn db tasks (BFCL-style).

Each task gives the model an API over a small database and a goal requiring
several dependent tool calls. A reference solver (solution/solve.py) computes
the gold answer and final state; the generator runs it once to freeze the
submitted-answer gold and the state predicates into task.json. The predicates
hold after the solve and fail on the initial state. Run from the example dir:

    /opt/venv/bin/python -I tools/build_agent_tasks.py
"""
import json
import sys
from pathlib import Path

EX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EX / "grader" / "src"))
from qwen38_quality_grader.bench.agent_env import DbEnv  # noqa: E402

SYSTEM = ("You are a meticulous operations agent. You act on a database through the "
          "provided tools (list_tables, query, aggregate, insert, update, delete, submit). "
          "Inspect the data before changing it, make every change the task requires, and "
          "verify the result with a query before you submit. When done, call submit with "
          "the answer the task asks for. Do not ask questions; make reasonable assumptions "
          "and proceed.")

SOLVE_HEADER = '''import json
def q(env, table, **flt):
    return json.loads(env.call("query", {"table": table, "filter": json.dumps(flt) if flt else ""}))
def agg(env, table, op, field=None, **flt):
    a = {"table": table, "op": op}
    if field: a["field"] = field
    if flt: a["filter"] = json.dumps(flt)
    return json.loads(env.call("aggregate", a))
def upd(env, table, rid, **fields):
    env.call("update", {"table": table, "id": str(rid), "fields": json.dumps(fields)})
def ins(env, table, rec):
    return json.loads(env.call("insert", {"table": table, "record": json.dumps(rec)}))
def dele(env, table, rid):
    env.call("delete", {"table": table, "id": str(rid)})
'''


def make_task(name, tables, instruction, solve_body, checks, submitted_mode="numeric",
              submitted_tol=0.01, next_id=1000):
    spec = {"tables": tables, "next_id": next_id}
    solve_src = SOLVE_HEADER + "\ndef solve(env):\n" + solve_body
    # run reference solver to freeze gold
    env = DbEnv(spec)
    ns = {}
    exec(solve_src, ns)
    ns["solve"](env)
    gold = env.submitted
    task = {
        "id": f"agent/{name}", "category": "agent", "kind": "tools",
        "env": {"type": "db", "spec": spec},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": instruction}],
        "profile": "general", "max_tokens": 16384, "max_turns": 28,
        "total_token_budget": 163840,
        "verify": {"type": "state", "checks": checks,
                   "submitted": {"mode": submitted_mode, "value": gold, "tol": submitted_tol}},
        "meta": {"source": "authored-bfcl-style"},
    }
    d = EX / "taskpool" / "agent" / name
    (d / "solution").mkdir(parents=True, exist_ok=True)
    (d / "task.json").write_text(json.dumps(task, indent=1, ensure_ascii=False))
    (d / "solution" / "solve.py").write_text(solve_src)
    # sanity: predicates fail on initial state
    env0 = DbEnv(spec)
    from qwen38_quality_grader.bench.agent_env import check_state
    ok0, _ = check_state(env0.state(), checks)
    ok1, _ = check_state(env.state(), checks)
    print(f"{name}: gold={gold!r} initial_checks_pass={ok0} (want False) final={ok1} (want True)")
    return ok1 and not ok0


TASKS = []

# 1. inventory-reconcile -----------------------------------------------------
TASKS.append(dict(
    name="inventory-reconcile",
    tables={
        "counts": [
            {"id": 1, "sku": "A100", "warehouse": "W1", "counted": 120},
            {"id": 2, "sku": "A100", "warehouse": "W2", "counted": 80},
            {"id": 3, "sku": "B200", "warehouse": "W1", "counted": 45},
            {"id": 4, "sku": "B200", "warehouse": "W2", "counted": 60},
            {"id": 5, "sku": "C300", "warehouse": "W1", "counted": 0},
            {"id": 6, "sku": "C300", "warehouse": "W2", "counted": 200},
            {"id": 7, "sku": "D400", "warehouse": "W1", "counted": 33},
        ],
        "ledger": [
            {"id": 1, "sku": "A100", "expected": 210, "unit_cost": 12.5},
            {"id": 2, "sku": "B200", "expected": 100, "unit_cost": 8.0},
            {"id": 3, "sku": "C300", "expected": 180, "unit_cost": 25.0},
            {"id": 4, "sku": "D400", "expected": 33, "unit_cost": 4.0},
        ],
        "adjustments": [],
    },
    instruction=("Reconcile physical inventory against the ledger. For each SKU, sum the "
                 "counted units across all warehouses and compare to the ledger's expected "
                 "units. For every SKU whose total counted differs from expected, insert one "
                 "record into the `adjustments` table with fields: sku, delta (counted minus "
                 "expected, an integer), and value (delta times the SKU's unit_cost, rounded to "
                 "2 decimals). SKUs that match get no adjustment. Then submit the TOTAL "
                 "absolute value of all adjustments (sum of abs(value), rounded to 2 decimals) "
                 "as a number."),
    solve_body='''    totals = {}
    for r in q(env, "counts"):
        totals[r["sku"]] = totals.get(r["sku"], 0) + r["counted"]
    total_abs = 0.0
    for led in q(env, "ledger"):
        sku = led["sku"]; delta = totals.get(sku, 0) - led["expected"]
        if delta != 0:
            val = round(delta * led["unit_cost"], 2)
            ins(env, "adjustments", {"sku": sku, "delta": delta, "value": val})
            total_abs += abs(val)
    env.call("submit", {"answer": str(round(total_abs, 2))})
''',
    checks=[
        {"expr": "len(tables['adjustments']) == 3", "desc": "exactly 3 SKUs mismatched"},
        {"expr": "all(set(a) >= {'sku','delta','value'} for a in tables['adjustments'])", "desc": "adjustment schema"},
        {"expr": "sorted(a['sku'] for a in tables['adjustments']) == ['A100','B200','C300']", "desc": "correct mismatched SKUs"},
    ],
))

# 2. order-pipeline ----------------------------------------------------------
TASKS.append(dict(
    name="order-pipeline",
    tables={"orders": [
        {"id": 1, "customer": "c1", "status": "pending", "paid": True, "amount": 100, "days_old": 2},
        {"id": 2, "customer": "c2", "status": "pending", "paid": False, "amount": 50, "days_old": 9},
        {"id": 3, "customer": "c3", "status": "pending", "paid": False, "amount": 75, "days_old": 3},
        {"id": 4, "customer": "c4", "status": "pending", "paid": True, "amount": 200, "days_old": 1},
        {"id": 5, "customer": "c5", "status": "shipped", "paid": True, "amount": 300, "days_old": 12, "returned": True},
        {"id": 6, "customer": "c6", "status": "shipped", "paid": True, "amount": 150, "days_old": 12, "returned": False},
        {"id": 7, "customer": "c7", "status": "pending", "paid": False, "amount": 90, "days_old": 7},
        {"id": 8, "customer": "c8", "status": "pending", "paid": True, "amount": 60, "days_old": 4},
    ]},
    instruction=("Process the order pipeline with these rules, applied to every order: "
                 "(1) a shipped order with returned==true becomes status 'refunded'; "
                 "(2) any other pending order that is paid becomes 'shipped'; "
                 "(3) a pending order that is NOT paid and is older than 7 days (days_old > 7) "
                 "becomes 'cancelled'; (4) all other orders keep their status. Update each "
                 "order's status field in place. Then submit the total amount (sum of amount) "
                 "of all orders whose final status is 'shipped', as a number."),
    solve_body='''    shipped_total = 0
    for o in q(env, "orders"):
        s = o["status"]
        if s == "shipped" and o.get("returned"):
            ns = "refunded"
        elif s == "pending" and o["paid"]:
            ns = "shipped"
        elif s == "pending" and not o["paid"] and o["days_old"] > 7:
            ns = "cancelled"
        else:
            ns = s
        if ns != s:
            upd(env, "orders", o["id"], status=ns)
        if ns == "shipped":
            shipped_total += o["amount"]
    env.call("submit", {"answer": str(shipped_total)})
''',
    checks=[
        {"expr": "all(o['status'] in ('shipped','cancelled','refunded','pending') for o in tables['orders'])", "desc": "valid statuses"},
        {"expr": "[o['status'] for o in tables['orders'] if o['id']==2][0] == 'cancelled'", "desc": "order 2 cancelled"},
        {"expr": "[o['status'] for o in tables['orders'] if o['id']==5][0] == 'refunded'", "desc": "order 5 refunded"},
        {"expr": "[o['status'] for o in tables['orders'] if o['id']==3][0] == 'pending'", "desc": "order 3 stays pending"},
    ],
))

# 3. payroll-audit -----------------------------------------------------------
TASKS.append(dict(
    name="payroll-audit",
    tables={
        "employees": [
            {"id": 1, "name": "Ann", "rate": 30, "weekly_hours": 40},
            {"id": 2, "name": "Bob", "rate": 25, "weekly_hours": 40},
            {"id": 3, "name": "Cal", "rate": 40, "weekly_hours": 35},
        ],
        "timesheets": [
            {"id": 1, "emp": 1, "week": 1, "hours": 45},
            {"id": 2, "emp": 1, "week": 1, "hours": 45},
            {"id": 3, "emp": 1, "week": 2, "hours": 38},
            {"id": 4, "emp": 2, "week": 1, "hours": 40},
            {"id": 5, "emp": 2, "week": 2, "hours": 50},
            {"id": 6, "emp": 3, "week": 1, "hours": 35},
            {"id": 7, "emp": 3, "week": 1, "hours": 35},
            {"id": 8, "emp": 3, "week": 2, "hours": 30},
        ],
        "payroll": [],
    },
    instruction=("Audit payroll. The timesheets table contains DUPLICATE rows (same emp and "
                 "week); delete the duplicates so each (emp, week) appears once (keep the "
                 "lowest id). Overtime: hours above an employee's weekly_hours are paid at "
                 "1.5x rate; hours up to weekly_hours at 1x. For each employee insert one "
                 "record into `payroll` with fields: emp (id), total_hours (sum of their "
                 "deduped hours), and gross_pay (rounded to 2 decimals: regular hours*rate + "
                 "overtime hours*rate*1.5, where overtime is computed per week then summed). "
                 "Then submit the total gross_pay across all employees, rounded to 2 decimals."),
    solve_body='''    seen = {}
    for t in sorted(q(env, "timesheets"), key=lambda r: r["id"]):
        key = (t["emp"], t["week"])
        if key in seen:
            dele(env, "timesheets", t["id"])
        else:
            seen[key] = t
    emps = {e["id"]: e for e in q(env, "employees")}
    per = {}
    for t in q(env, "timesheets"):
        e = emps[t["emp"]]
        reg = min(t["hours"], e["weekly_hours"])
        ot = max(0, t["hours"] - e["weekly_hours"])
        pay = reg * e["rate"] + ot * e["rate"] * 1.5
        d = per.setdefault(t["emp"], {"hours": 0, "pay": 0.0})
        d["hours"] += t["hours"]; d["pay"] += pay
    total = 0.0
    for emp, d in per.items():
        gp = round(d["pay"], 2)
        ins(env, "payroll", {"emp": emp, "total_hours": d["hours"], "gross_pay": gp})
        total += gp
    env.call("submit", {"answer": str(round(total, 2))})
''',
    checks=[
        {"expr": "len(tables['timesheets']) == 6", "desc": "duplicates removed (8->6)"},
        {"expr": "len(tables['payroll']) == 3", "desc": "one payroll row per employee"},
        {"expr": "len({(t['emp'],t['week']) for t in tables['timesheets']}) == len(tables['timesheets'])", "desc": "no duplicate emp/week"},
    ],
))

# 4. invoice-matching --------------------------------------------------------
TASKS.append(dict(
    name="invoice-matching",
    tables={
        "invoices": [
            {"id": "INV1", "vendor": "v1", "amount": 1000, "currency": "USD"},
            {"id": "INV2", "vendor": "v2", "amount": 500, "currency": "EUR"},
            {"id": "INV3", "vendor": "v1", "amount": 2000, "currency": "USD"},
            {"id": "INV4", "vendor": "v3", "amount": 750, "currency": "USD"},
            {"id": "INV5", "vendor": "v2", "amount": 300, "currency": "EUR"},
        ],
        "payments": [
            {"id": "P1", "invoice": "INV1", "amount": 1000, "currency": "USD"},
            {"id": "P2", "invoice": "INV2", "amount": 540, "currency": "USD"},
            {"id": "P3", "invoice": "INV3", "amount": 1200, "currency": "USD"},
            {"id": "P4", "invoice": "INV3", "amount": 800, "currency": "USD"},
            {"id": "P5", "invoice": "INV5", "amount": 324, "currency": "USD"},
        ],
        "fx": [{"id": 1, "currency": "EUR", "usd_per_unit": 1.08}],
        "matched": [],
    },
    instruction=("Three-way match invoices to payments. Convert every amount to USD using the "
                 "fx table (EUR amounts multiply by usd_per_unit; USD is 1). An invoice is "
                 "FULLY matched when the sum of its payments' USD amounts equals its own USD "
                 "amount (within 0.01); PARTIAL when payments exist but sum to less; UNMATCHED "
                 "when it has no payments. For each invoice insert a record into `matched` "
                 "with fields: invoice (id), status ('full'/'partial'/'unmatched'), "
                 "paid_usd (sum of its payments in USD, rounded 2), and "
                 "balance_usd (invoice USD minus paid_usd, rounded 2). Then submit the total "
                 "balance_usd across all invoices, rounded to 2 decimals."),
    solve_body='''    fx = {f["currency"]: f["usd_per_unit"] for f in q(env, "fx")}
    def usd(amt, cur): return amt * fx.get(cur, 1.0)
    pays = {}
    for p in q(env, "payments"):
        pays[p["invoice"]] = pays.get(p["invoice"], 0.0) + usd(p["amount"], p["currency"])
    total_bal = 0.0
    for inv in q(env, "invoices"):
        iu = usd(inv["amount"], inv["currency"])
        paid = round(pays.get(inv["id"], 0.0), 2)
        bal = round(iu - paid, 2)
        if inv["id"] not in pays:
            st = "unmatched"
        elif abs(paid - iu) <= 0.01:
            st = "full"
        else:
            st = "partial"
        ins(env, "matched", {"invoice": inv["id"], "status": st, "paid_usd": paid, "balance_usd": bal})
        total_bal += bal
    env.call("submit", {"answer": str(round(total_bal, 2))})
''',
    checks=[
        {"expr": "len(tables['matched']) == 5", "desc": "one matched row per invoice"},
        {"expr": "[m['status'] for m in tables['matched'] if m['invoice']=='INV3'][0] == 'full'", "desc": "INV3 full (1200+800)"},
        {"expr": "[m['status'] for m in tables['matched'] if m['invoice']=='INV4'][0] == 'unmatched'", "desc": "INV4 unmatched"},
        {"expr": "[m['status'] for m in tables['matched'] if m['invoice']=='INV2'][0] == 'full'", "desc": "INV2 full (500*1.08=540)"},
    ],
))

# 5. booking-conflict --------------------------------------------------------
TASKS.append(dict(
    name="booking-conflict",
    tables={"bookings": [
        {"id": 1, "room": "R1", "start": 9, "end": 11, "priority": 2, "status": "active"},
        {"id": 2, "room": "R1", "start": 10, "end": 12, "priority": 5, "status": "active"},
        {"id": 3, "room": "R1", "start": 12, "end": 14, "priority": 1, "status": "active"},
        {"id": 4, "room": "R2", "start": 9, "end": 10, "priority": 3, "status": "active"},
        {"id": 5, "room": "R2", "start": 9, "end": 10, "priority": 3, "status": "active"},
        {"id": 6, "room": "R2", "start": 13, "end": 15, "priority": 1, "status": "active"},
        {"id": 7, "room": "R3", "start": 8, "end": 17, "priority": 4, "status": "active"},
        {"id": 8, "room": "R3", "start": 10, "end": 11, "priority": 2, "status": "active"},
    ]},
    instruction=("Resolve room booking conflicts. Two bookings conflict if they share a room "
                 "and their [start, end) intervals overlap (touching endpoints like end==start "
                 "do NOT overlap). When a set of bookings overlap, keep the one with the "
                 "HIGHEST priority; if priorities tie, keep the LOWEST id. Set every losing "
                 "booking's status to 'cancelled' (winners stay 'active'). Process so that a "
                 "cancelled booking no longer blocks others. Then submit the number of "
                 "bookings whose final status is 'cancelled', as a number."),
    solve_body='''    bs = q(env, "bookings")
    cancelled = set()
    # greedy: sort by priority desc, id asc; accept if no overlap with already-accepted same room
    accepted = []
    for b in sorted(bs, key=lambda r: (-r["priority"], r["id"])):
        conflict = any(a["room"] == b["room"] and a["start"] < b["end"] and b["start"] < a["end"]
                       for a in accepted)
        if conflict:
            cancelled.add(b["id"])
        else:
            accepted.append(b)
    for b in bs:
        if b["id"] in cancelled:
            upd(env, "bookings", b["id"], status="cancelled")
    env.call("submit", {"answer": str(len(cancelled))})
''',
    checks=[
        {"expr": "sum(1 for b in tables['bookings'] if b['status']=='cancelled') == 3", "desc": "3 cancelled"},
        {"expr": "[b['status'] for b in tables['bookings'] if b['id']==2][0] == 'active'", "desc": "booking 2 wins R1 (priority 5)"},
        {"expr": "[b['status'] for b in tables['bookings'] if b['id']==4][0] == 'active'", "desc": "booking 4 wins R2 tie (lower id)"},
    ],
))

# 6. ticket-sla --------------------------------------------------------------
TASKS.append(dict(
    name="ticket-sla",
    tables={"tickets": [
        {"id": 1, "priority": "high", "opened_h": 0, "resolved_h": None, "now_h": 10, "assignee": "a1"},
        {"id": 2, "priority": "low", "opened_h": 0, "resolved_h": None, "now_h": 30, "assignee": "a2"},
        {"id": 3, "priority": "high", "opened_h": 0, "resolved_h": 3, "now_h": 10, "assignee": "a1"},
        {"id": 4, "priority": "medium", "opened_h": 0, "resolved_h": None, "now_h": 20, "assignee": "a2"},
        {"id": 5, "priority": "high", "opened_h": 0, "resolved_h": None, "now_h": 25, "assignee": "a3"},
        {"id": 6, "priority": "low", "opened_h": 0, "resolved_h": 50, "now_h": 60, "assignee": "a1"},
        {"id": 7, "priority": "medium", "opened_h": 0, "resolved_h": None, "now_h": 5, "assignee": "a3"},
    ]},
    instruction=("Apply SLA policy. Resolution deadlines by priority: high=8h, medium=24h, "
                 "low=72h, measured from opened_h. A ticket is BREACHED if it is unresolved "
                 "(resolved_h is null) and now_h - opened_h exceeds its deadline, OR if it was "
                 "resolved but resolved_h - opened_h exceeded the deadline. For every breached "
                 "ticket set its 'breached' field to true and, if it is still unresolved, "
                 "reassign assignee to 'escalation'. Non-breached tickets get breached=false. "
                 "Then submit the count of breached tickets that are STILL unresolved (an "
                 "integer)."),
    solve_body='''    dl = {"high": 8, "medium": 24, "low": 72}
    unresolved_breach = 0
    for t in q(env, "tickets"):
        d = dl[t["priority"]]
        if t["resolved_h"] is None:
            breached = (t["now_h"] - t["opened_h"]) > d
        else:
            breached = (t["resolved_h"] - t["opened_h"]) > d
        fields = {"breached": breached}
        if breached and t["resolved_h"] is None:
            fields["assignee"] = "escalation"
            unresolved_breach += 1
        upd(env, "tickets", t["id"], **fields)
    env.call("submit", {"answer": str(unresolved_breach)})
''',
    checks=[
        {"expr": "all('breached' in t for t in tables['tickets'])", "desc": "all tickets flagged"},
        {"expr": "[t['assignee'] for t in tables['tickets'] if t['id']==5][0] == 'escalation'", "desc": "ticket 5 escalated"},
        {"expr": "[t['breached'] for t in tables['tickets'] if t['id']==6][0] == False", "desc": "ticket 6 resolved in 50h < 72h"},
    ],
))

# 7. ledger-balancing --------------------------------------------------------
TASKS.append(dict(
    name="ledger-balancing",
    tables={"entries": [
        {"id": 1, "account": "cash", "debit": 1000, "credit": 0},
        {"id": 2, "account": "revenue", "debit": 0, "credit": 1000},
        {"id": 3, "account": "cash", "debit": 500, "credit": 0},
        {"id": 4, "account": "accounts_receivable", "debit": 500, "credit": 0},
        {"id": 5, "account": "cash", "debit": 0, "credit": 200},
        {"id": 6, "account": "expenses", "debit": 200, "credit": 0},
        {"id": 7, "account": "cash", "debit": 300, "credit": 0},
        {"id": 8, "account": "revenue", "debit": 0, "credit": 250},
    ]},
    instruction=("This double-entry ledger has one erroneous entry: total debits must equal "
                 "total credits. Find the imbalance, then correct entry id 8's credit so the "
                 "ledger balances (change only that one field). After correcting, compute each "
                 "account's balance as (sum debits - sum credits) for that account. Insert into "
                 "a new table `balances` one record per account with fields: account and "
                 "balance. Then submit the cash account's balance as a number."),
    solve_body='''    es = q(env, "entries")
    td = sum(e["debit"] for e in es); tc = sum(e["credit"] for e in es)
    diff = td - tc  # entry 8 credit must increase by diff
    e8 = [e for e in es if e["id"] == 8][0]
    upd(env, "entries", 8, credit=e8["credit"] + diff)
    bals = {}
    for e in q(env, "entries"):
        bals[e["account"]] = bals.get(e["account"], 0) + e["debit"] - e["credit"]
    for acc, b in bals.items():
        ins(env, "balances", {"account": acc, "balance": b})
    env.call("submit", {"answer": str(bals["cash"])})
''',
    checks=[
        {"expr": "sum(e['debit'] for e in tables['entries']) == sum(e['credit'] for e in tables['entries'])", "desc": "ledger balances"},
        {"expr": "[e['credit'] for e in tables['entries'] if e['id']==8][0] == 1300", "desc": "entry 8 credit corrected to 1300"},
        {"expr": "len(tables['balances']) == 4", "desc": "4 accounts"},
    ],
))

# 8. grade-policy ------------------------------------------------------------
TASKS.append(dict(
    name="grade-policy",
    tables={"grades": [
        {"id": 1, "student": "s1", "item": "hw1", "score": 80, "weight": 1},
        {"id": 2, "student": "s1", "item": "hw2", "score": 60, "weight": 1},
        {"id": 3, "student": "s1", "item": "hw3", "score": 90, "weight": 1},
        {"id": 4, "student": "s1", "item": "exam", "score": 70, "weight": 3},
        {"id": 5, "student": "s2", "item": "hw1", "score": 50, "weight": 1},
        {"id": 6, "student": "s2", "item": "hw2", "score": 95, "weight": 1},
        {"id": 7, "student": "s2", "item": "hw3", "score": 85, "weight": 1},
        {"id": 8, "student": "s2", "item": "exam", "score": 88, "weight": 3},
        {"id": 9, "student": "s3", "item": "hw1", "score": 100, "weight": 1},
        {"id": 10, "student": "s3", "item": "hw2", "score": 100, "weight": 1},
        {"id": 11, "student": "s3", "item": "hw3", "score": 100, "weight": 1},
        {"id": 12, "student": "s3", "item": "exam", "score": 40, "weight": 3},
    ]},
    instruction=("Compute final grades. Policy: drop each student's SINGLE lowest-scoring "
                 "homework item (items whose name starts with 'hw'; the exam is never dropped). "
                 "Then the final grade is the weighted average of the remaining items "
                 "(sum score*weight / sum weight), rounded to 2 decimals. Insert into `finals` "
                 "one record per student: student and final (the rounded grade). Then submit "
                 "the class average of the final grades (mean of the three finals, rounded to "
                 "2 decimals) as a number."),
    solve_body='''    by = {}
    for g in q(env, "grades"):
        by.setdefault(g["student"], []).append(g)
    finals = []
    for s, items in by.items():
        hw = [i for i in items if i["item"].startswith("hw")]
        drop = min(hw, key=lambda r: r["score"])
        keep = [i for i in items if i["id"] != drop["id"]]
        num = sum(i["score"] * i["weight"] for i in keep)
        den = sum(i["weight"] for i in keep)
        f = round(num / den, 2)
        ins(env, "finals", {"student": s, "final": f})
        finals.append(f)
    env.call("submit", {"answer": str(round(sum(finals) / len(finals), 2))})
''',
    checks=[
        {"expr": "len(tables['finals']) == 3", "desc": "3 students"},
        {"expr": "abs([f['final'] for f in tables['finals'] if f['student']=='s1'][0] - 76.0) < 0.02", "desc": "s1 final ~76.0"},
    ],
))

# 9. access-review -----------------------------------------------------------
TASKS.append(dict(
    name="access-review",
    tables={
        "users": [
            {"id": 1, "name": "u1", "active": True, "last_login_days": 5},
            {"id": 2, "name": "u2", "active": True, "last_login_days": 120},
            {"id": 3, "name": "u3", "active": False, "last_login_days": 200},
            {"id": 4, "name": "u4", "active": True, "last_login_days": 91},
            {"id": 5, "name": "u5", "active": True, "last_login_days": 10},
        ],
        "grants": [
            {"id": 1, "user": 1, "role": "admin"},
            {"id": 2, "user": 1, "role": "deploy"},
            {"id": 3, "user": 2, "role": "admin"},
            {"id": 4, "user": 3, "role": "read"},
            {"id": 5, "user": 4, "role": "deploy"},
            {"id": 6, "user": 5, "role": "admin"},
            {"id": 7, "user": 5, "role": "approve"},
            {"id": 8, "user": 2, "role": "read"},
        ],
    },
    instruction=("Quarterly access review. Revoke (delete) every grant belonging to a user "
                 "who is inactive OR whose last_login_days > 90. Separation-of-duties: no active "
                 "user may hold BOTH 'admin' and 'approve' roles -- for any such user, delete "
                 "their 'approve' grant. Apply the stale-user revocation first, then the SoD "
                 "rule on what remains. Then submit the total number of grants deleted (an "
                 "integer)."),
    solve_body='''    users = {u["id"]: u for u in q(env, "users")}
    grants = q(env, "grants")
    deleted = 0
    keep = []
    for g in grants:
        u = users[g["user"]]
        if (not u["active"]) or u["last_login_days"] > 90:
            dele(env, "grants", g["id"]); deleted += 1
        else:
            keep.append(g)
    byuser = {}
    for g in keep:
        byuser.setdefault(g["user"], set()).add(g["role"])
    for g in keep:
        roles = byuser[g["user"]]
        if "admin" in roles and "approve" in roles and g["role"] == "approve":
            dele(env, "grants", g["id"]); deleted += 1
    env.call("submit", {"answer": str(deleted)})
''',
    checks=[
        {"expr": "len(tables['grants']) == 3", "desc": "3 grants remain"},
        {"expr": "all(g['user'] in (1,5) for g in tables['grants'])", "desc": "only u1,u5 remain"},
        {"expr": "not any(g['role']=='approve' for g in tables['grants'])", "desc": "SoD approve removed"},
    ],
))

# 10. sensor-calibration -----------------------------------------------------
TASKS.append(dict(
    name="sensor-calibration",
    tables={"readings": [
        {"id": 1, "sensor": "s1", "raw": 10.0, "offset": 0.5, "faulty": False},
        {"id": 2, "sensor": "s1", "raw": 12.0, "offset": 0.5, "faulty": False},
        {"id": 3, "sensor": "s1", "raw": 999.0, "offset": 0.5, "faulty": True},
        {"id": 4, "sensor": "s2", "raw": 20.0, "offset": -1.0, "faulty": False},
        {"id": 5, "sensor": "s2", "raw": 22.0, "offset": -1.0, "faulty": False},
        {"id": 6, "sensor": "s2", "raw": 21.0, "offset": -1.0, "faulty": False},
        {"id": 7, "sensor": "s3", "raw": 5.0, "offset": 2.0, "faulty": True},
        {"id": 8, "sensor": "s3", "raw": 6.0, "offset": 2.0, "faulty": True},
    ]},
    instruction=("Calibrate sensor readings. The calibrated value of a reading is raw + offset. "
                 "Readings flagged faulty==true must be EXCLUDED from all statistics and "
                 "deleted from the table. For each remaining sensor, insert into `stats` a "
                 "record: sensor, n (count of valid readings), and mean (mean calibrated value, "
                 "rounded to 3 decimals). Then submit the overall mean calibrated value across "
                 "ALL valid readings (not the mean of sensor means), rounded to 3 decimals."),
    solve_body='''    for r in q(env, "readings"):
        if r["faulty"]:
            dele(env, "readings", r["id"])
    valid = q(env, "readings")
    by = {}
    allvals = []
    for r in valid:
        c = r["raw"] + r["offset"]
        by.setdefault(r["sensor"], []).append(c)
        allvals.append(c)
    for s, vals in by.items():
        ins(env, "stats", {"sensor": s, "n": len(vals), "mean": round(sum(vals) / len(vals), 3)})
    env.call("submit", {"answer": str(round(sum(allvals) / len(allvals), 3))})
''',
    checks=[
        {"expr": "len(tables['readings']) == 5", "desc": "3 faulty deleted"},
        {"expr": "all(not r['faulty'] for r in tables['readings'])", "desc": "no faulty remain"},
        {"expr": "len(tables['stats']) == 2", "desc": "s3 fully removed -> 2 sensors"},
    ],
))


def main():
    ok = 0
    for t in TASKS:
        if make_task(**t):
            ok += 1
    print(f"\n{ok}/{len(TASKS)} agent tasks proven")


if __name__ == "__main__":
    main()
