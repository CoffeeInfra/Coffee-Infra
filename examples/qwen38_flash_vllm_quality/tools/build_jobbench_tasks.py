#!/usr/bin/env python3
"""Author the `jobbench` category: realistic white-collar data jobs.

The published JobBench tasks are graded by LLM-judge rubrics and require
external data retrieval + office-suite deliverables, which do not fit a
deterministic offline regression gate. These tasks cover the same capability
dimension -- realistic occupational data work on tabular inputs -- with an
exact, computable deliverable (a CSV/JSON the model must write) and a pytest
verifier that recomputes the gold from the inputs independently of the model.

Each task: files/ (input data), an instruction with a precise output spec,
tests/test_outputs.py (recomputes gold, checks the model's output file), and
solution/solve.sh (reference producer). Run from the example dir:

    /opt/venv/bin/python -I tools/build_jobbench_tasks.py
"""
import csv
import json
import random
import sys
from pathlib import Path

EX = Path(__file__).resolve().parents[1]
SYSTEM = ("You are a meticulous professional analyst working in a Linux terminal. You have "
          "bash, read_file and write_file tools operating in the task working directory. "
          "Read the input files, perform the analysis exactly as specified, and WRITE the "
          "required output file(s) to the working directory. Verify your output before "
          "finishing. Do not ask questions; make reasonable assumptions and proceed. When "
          "done, reply with a short summary and no tool call.")

# Each task supplies: name, occupation, a setup() that writes input files into a
# dir, the instruction text, the output filename, and a CHECK body (python source
# defining check(out_dir) that raises AssertionError on a wrong/missing output).
# The same CHECK is embedded in tests/test_outputs.py; solution/solve.sh is a
# reference producer. We write inputs once here and also ship them in files/.

TASKS = []


def add(name, occupation, inputs: dict, instruction, output, check_src, solve_src):
    TASKS.append(dict(name=name, occupation=occupation, inputs=inputs,
                      instruction=instruction, output=output,
                      check_src=check_src, solve_src=solve_src))


# 1. financial-analyst: monthly returns -> annualized metrics -----------------
def _fin_inputs():
    rng = random.Random(7)
    rows = []
    for m in range(1, 13):
        r = round(rng.uniform(-0.06, 0.09), 4)
        rows.append({"month": f"2024-{m:02d}", "return": r})
    return {"monthly_returns.csv": rows}

add("portfolio-metrics", "financial_analysts",
    _fin_inputs(),
    ("The file monthly_returns.csv has columns month,return (monthly simple returns as "
     "decimals). Compute portfolio metrics and WRITE metrics.csv with exactly these columns "
     "in order: metric,value. Rows (metric names exactly): total_return (compounded product "
     "of (1+return) minus 1), annualized_vol (sample standard deviation of the monthly "
     "returns, ddof=1, times sqrt(12)), sharpe (mean monthly return times 12 divided by "
     "annualized_vol, risk-free rate 0), max_drawdown (maximum peak-to-trough decline of the "
     "compounded wealth index, as a positive decimal). Round every value to 6 decimals."),
    "metrics.csv",
    '''
import csv, math
from pathlib import Path
def check(out):
    p = Path(out)/"metrics.csv"
    assert p.exists(), "metrics.csv missing"
    rows = list(csv.DictReader(open(p)))
    assert [r["metric"] for r in rows] == ["total_return","annualized_vol","sharpe","max_drawdown"], "metric rows/order"
    vals = {r["metric"]: float(r["value"]) for r in rows}
    rs = [float(r["return"]) for r in csv.DictReader(open(Path(out)/"monthly_returns.csv"))]
    wealth = 1.0; peak = 1.0; mdd = 0.0; w = 1.0
    for r in rs:
        w *= (1+r); peak = max(peak, w); mdd = max(mdd, (peak-w)/peak)
    total = w-1
    mean = sum(rs)/len(rs)
    var = sum((x-mean)**2 for x in rs)/(len(rs)-1)
    avol = math.sqrt(var)*math.sqrt(12)
    sharpe = mean*12/avol
    exp = {"total_return":total,"annualized_vol":avol,"sharpe":sharpe,"max_drawdown":mdd}
    for k,v in exp.items():
        assert abs(vals[k]-round(v,6)) < 1e-5, f"{k}: {vals[k]} != {round(v,6)}"
''',
    '''
import csv, math
rs=[float(r["return"]) for r in csv.DictReader(open("monthly_returns.csv"))]
w=1.0;peak=1.0;mdd=0.0
for r in rs:
    w*=(1+r);peak=max(peak,w);mdd=max(mdd,(peak-w)/peak)
mean=sum(rs)/len(rs);var=sum((x-mean)**2 for x in rs)/(len(rs)-1)
avol=math.sqrt(var)*math.sqrt(12)
rows=[("total_return",w-1),("annualized_vol",avol),("sharpe",mean*12/avol),("max_drawdown",mdd)]
with open("metrics.csv","w",newline="") as f:
    wtr=csv.writer(f);wtr.writerow(["metric","value"])
    for k,v in rows: wtr.writerow([k,f"{round(v,6):.6f}"])
''')

# 2. hr-specialist: turnover + comp ------------------------------------------
def _hr_inputs():
    rng = random.Random(11)
    depts = ["eng", "sales", "ops", "hr"]
    rows = []
    for i in range(1, 41):
        rows.append({"emp_id": f"E{i:03d}", "dept": depts[i % 4],
                     "salary": rng.choice([60000, 75000, 90000, 110000]),
                     "status": "active" if i % 7 else "terminated",
                     "tenure_months": rng.randint(1, 60)})
    return {"employees.csv": rows}

add("workforce-analytics", "human_resources_specialists",
    _hr_inputs(),
    ("employees.csv has emp_id,dept,salary,status,tenure_months. WRITE workforce.csv with "
     "columns dept,headcount,active,terminated,turnover_rate,avg_salary,avg_tenure. One row "
     "per dept (sorted alphabetically). headcount=all rows in dept; active/terminated counts "
     "by status; turnover_rate=terminated/headcount; avg_salary=mean salary of ACTIVE "
     "employees in dept; avg_tenure=mean tenure_months of all employees in dept. Round "
     "turnover_rate to 4 decimals, avg_salary and avg_tenure to 2 decimals."),
    "workforce.csv",
    '''
import csv
from pathlib import Path
def check(out):
    p=Path(out)/"workforce.csv"; assert p.exists(),"workforce.csv missing"
    rows=list(csv.DictReader(open(p)))
    src=list(csv.DictReader(open(Path(out)/"employees.csv")))
    depts=sorted({r["dept"] for r in src})
    assert [r["dept"] for r in rows]==depts,"dept rows/order"
    for r in rows:
        d=r["dept"]; grp=[x for x in src if x["dept"]==d]
        act=[x for x in grp if x["status"]=="active"]; term=[x for x in grp if x["status"]=="terminated"]
        hc=len(grp)
        assert int(r["headcount"])==hc
        assert int(r["active"])==len(act) and int(r["terminated"])==len(term)
        assert abs(float(r["turnover_rate"])-round(len(term)/hc,4))<1e-4
        assert abs(float(r["avg_salary"])-round(sum(int(x["salary"]) for x in act)/len(act),2))<0.01
        assert abs(float(r["avg_tenure"])-round(sum(int(x["tenure_months"]) for x in grp)/hc,2))<0.01
''',
    '''
import csv
src=list(csv.DictReader(open("employees.csv")))
depts=sorted({r["dept"] for r in src})
with open("workforce.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["dept","headcount","active","terminated","turnover_rate","avg_salary","avg_tenure"])
    for d in depts:
        g=[x for x in src if x["dept"]==d];a=[x for x in g if x["status"]=="active"];t=[x for x in g if x["status"]=="terminated"]
        hc=len(g)
        w.writerow([d,hc,len(a),len(t),f"{len(t)/hc:.4f}",f"{sum(int(x['salary']) for x in a)/len(a):.2f}",f"{sum(int(x['tenure_months']) for x in g)/hc:.2f}"])
''')

# 3. accountant: bank reconciliation -----------------------------------------
def _acct_inputs():
    gl = [{"id": f"GL{i}", "amount": a, "desc": d} for i, (a, d) in enumerate([
        (1000, "deposit"), (-250, "vendor A"), (-400, "vendor B"), (1500, "deposit"),
        (-120, "fees"), (-300, "vendor C"), (500, "refund"), (-90, "supplies")], 1)]
    bank = [{"id": f"BK{i}", "amount": a, "desc": d} for i, (a, d) in enumerate([
        (1000, "deposit"), (-250, "vendor A"), (-400, "vendor B"), (1500, "deposit"),
        (-120, "fees"), (500, "refund"), (-90, "supplies"), (-75, "bank charge")], 1)]
    return {"general_ledger.csv": gl, "bank_statement.csv": bank}

add("bank-reconciliation", "bookkeeping_accounting_and_auditing_clerks",
    _acct_inputs(),
    ("Reconcile general_ledger.csv (id,amount,desc) against bank_statement.csv (id,amount,desc). "
     "Match transactions by exact amount AND description. WRITE exceptions.csv with columns "
     "exception_id,source,reference,amount,description,type. List every UNMATCHED transaction "
     "from both files: source is 'GL' or 'BANK', reference is its id, type is 'gl_only' or "
     "'bank_only'. Order rows by source (BANK first) then reference. exception_id sequential "
     "EX001,EX002,... Also WRITE summary.csv with columns gl_total,bank_total,difference "
     "(sum of amounts in each file; difference=bank_total-gl_total), one data row, amounts to "
     "2 decimals."),
    "exceptions.csv",
    '''
import csv
from pathlib import Path
def check(out):
    gl=list(csv.DictReader(open(Path(out)/"general_ledger.csv")))
    bk=list(csv.DictReader(open(Path(out)/"bank_statement.csv")))
    gkey={(float(r["amount"]),r["desc"]) for r in gl}
    bkey={(float(r["amount"]),r["desc"]) for r in bk}
    gl_only=[r for r in gl if (float(r["amount"]),r["desc"]) not in bkey]
    bk_only=[r for r in bk if (float(r["amount"]),r["desc"]) not in gkey]
    exp=[]
    for r in sorted(bk_only,key=lambda x:x["id"]): exp.append(("BANK",r["id"],float(r["amount"]),r["desc"],"bank_only"))
    for r in sorted(gl_only,key=lambda x:x["id"]): exp.append(("GL",r["id"],float(r["amount"]),r["desc"],"gl_only"))
    p=Path(out)/"exceptions.csv"; assert p.exists(),"exceptions.csv missing"
    rows=list(csv.DictReader(open(p)))
    assert len(rows)==len(exp),f"expected {len(exp)} exceptions, got {len(rows)}"
    for i,(r,e) in enumerate(zip(rows,exp)):
        assert r["source"]==e[0] and r["reference"]==e[1] and abs(float(r["amount"])-e[2])<0.01 and r["type"]==e[4],f"row {i} mismatch"
        assert r["exception_id"]==f"EX{i+1:03d}"
    s=Path(out)/"summary.csv"; assert s.exists(),"summary.csv missing"
    sr=list(csv.DictReader(open(s)))[0]
    gt=sum(float(r["amount"]) for r in gl);bt=sum(float(r["amount"]) for r in bk)
    assert abs(float(sr["gl_total"])-gt)<0.01 and abs(float(sr["bank_total"])-bt)<0.01 and abs(float(sr["difference"])-(bt-gt))<0.01
''',
    '''
import csv
gl=list(csv.DictReader(open("general_ledger.csv")));bk=list(csv.DictReader(open("bank_statement.csv")))
gkey={(float(r["amount"]),r["desc"]) for r in gl};bkey={(float(r["amount"]),r["desc"]) for r in bk}
go=[r for r in gl if (float(r["amount"]),r["desc"]) not in bkey];bo=[r for r in bk if (float(r["amount"]),r["desc"]) not in gkey]
exp=[]
for r in sorted(bo,key=lambda x:x["id"]): exp.append(("BANK",r["id"],r["amount"],r["desc"],"bank_only"))
for r in sorted(go,key=lambda x:x["id"]): exp.append(("GL",r["id"],r["amount"],r["desc"],"gl_only"))
with open("exceptions.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["exception_id","source","reference","amount","description","type"])
    for i,e in enumerate(exp): w.writerow([f"EX{i+1:03d}",e[0],e[1],e[2],e[3],e[4]])
gt=sum(float(r["amount"]) for r in gl);bt=sum(float(r["amount"]) for r in bk)
with open("summary.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["gl_total","bank_total","difference"]);w.writerow([f"{gt:.2f}",f"{bt:.2f}",f"{bt-gt:.2f}"])
''')

# 4. sales-ops: tiered commissions -------------------------------------------
def _sales_inputs():
    rows = []
    reps = [("r1", 120000, 0.10), ("r2", 45000, 0.05), ("r3", 210000, 0.12),
            ("r4", 80000, 0.08), ("r5", 300000, 0.15), ("r6", 60000, 0.06)]
    for rid, sales, quota_attain in reps:
        rows.append({"rep_id": rid, "sales": sales, "quota": 100000})
    return {"sales.csv": rows}

add("commission-payout", "sales_representatives_wholesale_and_manufacturing_technical_and_scientific_products",
    _sales_inputs(),
    ("sales.csv has rep_id,sales,quota. Commission tiers on sales: first 50000 at 3%, next "
     "50000 (50000-100000) at 5%, amount above 100000 at 8%. Additionally, if sales >= quota "
     "(quota attainment >= 100%) a bonus of 2% of TOTAL sales is added. WRITE commissions.csv "
     "with columns rep_id,sales,base_commission,bonus,total_commission,attainment. attainment="
     "sales/quota rounded 4; base_commission is the tiered amount; bonus is 0 or 2% of sales; "
     "total=base+bonus. Round money to 2 decimals. Sort by rep_id."),
    "commissions.csv",
    '''
import csv
from pathlib import Path
def check(out):
    src=list(csv.DictReader(open(Path(out)/"sales.csv")))
    p=Path(out)/"commissions.csv";assert p.exists(),"commissions.csv missing"
    rows=list(csv.DictReader(open(p)))
    assert [r["rep_id"] for r in rows]==sorted(x["rep_id"] for x in src),"order"
    for r in rows:
        s=[x for x in src if x["rep_id"]==r["rep_id"]][0]
        sales=float(s["sales"]);quota=float(s["quota"])
        base=min(sales,50000)*0.03+max(0,min(sales,100000)-50000)*0.05+max(0,sales-100000)*0.08
        bonus=0.02*sales if sales>=quota else 0.0
        assert abs(float(r["base_commission"])-round(base,2))<0.01
        assert abs(float(r["bonus"])-round(bonus,2))<0.01
        assert abs(float(r["total_commission"])-round(base+bonus,2))<0.01
        assert abs(float(r["attainment"])-round(sales/quota,4))<1e-4
''',
    '''
import csv
src=sorted(csv.DictReader(open("sales.csv")),key=lambda x:x["rep_id"])
with open("commissions.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["rep_id","sales","base_commission","bonus","total_commission","attainment"])
    for s in src:
        sales=float(s["sales"]);quota=float(s["quota"])
        base=min(sales,50000)*0.03+max(0,min(sales,100000)-50000)*0.05+max(0,sales-100000)*0.08
        bonus=0.02*sales if sales>=quota else 0.0
        w.writerow([s["rep_id"],s["sales"],f"{base:.2f}",f"{bonus:.2f}",f"{base+bonus:.2f}",f"{sales/quota:.4f}"])
''')

# 5. marketing-analyst: campaign funnel --------------------------------------
def _mkt_inputs():
    rows = []
    camps = [("c1", 10000, 500, 50, 2000), ("c2", 8000, 320, 40, 1500),
             ("c3", 12000, 720, 90, 3000), ("c4", 5000, 150, 10, 800)]
    for cid, imp, clicks, conv, spend in camps:
        rows.append({"campaign": cid, "impressions": imp, "clicks": clicks,
                     "conversions": conv, "spend": spend})
    return {"campaigns.csv": rows}

add("campaign-roi", "management_analysts",
    _mkt_inputs(),
    ("campaigns.csv has campaign,impressions,clicks,conversions,spend. Revenue per conversion "
     "is $50. WRITE campaign_metrics.csv with columns campaign,ctr,cpc,cpa,roas. ctr=clicks/"
     "impressions; cpc=spend/clicks; cpa=spend/conversions; roas=(conversions*50)/spend. Round "
     "ctr to 6 decimals, cpc/cpa/roas to 4. Sort by campaign. Also WRITE totals.csv with "
     "columns total_spend,total_revenue,overall_roas (one row; overall_roas=total_revenue/"
     "total_spend rounded 4; money 2 decimals)."),
    "campaign_metrics.csv",
    '''
import csv
from pathlib import Path
def check(out):
    src=list(csv.DictReader(open(Path(out)/"campaigns.csv")))
    p=Path(out)/"campaign_metrics.csv";assert p.exists()
    rows=list(csv.DictReader(open(p)))
    assert [r["campaign"] for r in rows]==sorted(x["campaign"] for x in src)
    for r in rows:
        s=[x for x in src if x["campaign"]==r["campaign"]][0]
        imp=int(s["impressions"]);cl=int(s["clicks"]);co=int(s["conversions"]);sp=float(s["spend"])
        assert abs(float(r["ctr"])-round(cl/imp,6))<1e-6
        assert abs(float(r["cpc"])-round(sp/cl,4))<1e-4
        assert abs(float(r["cpa"])-round(sp/co,4))<1e-4
        assert abs(float(r["roas"])-round(co*50/sp,4))<1e-4
    t=Path(out)/"totals.csv";assert t.exists()
    tr=list(csv.DictReader(open(t)))[0]
    ts=sum(float(x["spend"]) for x in src);trev=sum(int(x["conversions"])*50 for x in src)
    assert abs(float(tr["total_spend"])-ts)<0.01 and abs(float(tr["total_revenue"])-trev)<0.01
    assert abs(float(tr["overall_roas"])-round(trev/ts,4))<1e-4
''',
    '''
import csv
src=sorted(csv.DictReader(open("campaigns.csv")),key=lambda x:x["campaign"])
with open("campaign_metrics.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["campaign","ctr","cpc","cpa","roas"])
    for s in src:
        imp=int(s["impressions"]);cl=int(s["clicks"]);co=int(s["conversions"]);sp=float(s["spend"])
        w.writerow([s["campaign"],f"{cl/imp:.6f}",f"{sp/cl:.4f}",f"{sp/co:.4f}",f"{co*50/sp:.4f}"])
ts=sum(float(x["spend"]) for x in src);trev=sum(int(x["conversions"])*50 for x in src)
with open("totals.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["total_spend","total_revenue","overall_roas"]);w.writerow([f"{ts:.2f}",f"{trev:.2f}",f"{trev/ts:.4f}"])
''')

# 6. supply-chain: ABC classification ----------------------------------------
def _sc_inputs():
    rng = random.Random(3)
    rows = []
    for i in range(1, 25):
        rows.append({"sku": f"S{i:03d}", "annual_demand": rng.randint(100, 5000),
                     "unit_cost": round(rng.uniform(2, 80), 2)})
    return {"inventory.csv": rows}

add("abc-classification", "supply_chain_managers",
    _sc_inputs(),
    ("inventory.csv has sku,annual_demand,unit_cost. Annual usage value = annual_demand * "
     "unit_cost. ABC classify by cumulative value share: sort SKUs by usage value DESCENDING "
     "(ties by sku ascending); class A = SKUs whose cumulative value reaches up to 80% of "
     "total value (include the SKU that crosses 80%), class B = next SKUs up to 95% cumulative, "
     "class C = the rest. WRITE abc.csv with columns sku,usage_value,cum_share_pct,class. "
     "usage_value rounded 2; cum_share_pct = cumulative value / total * 100 rounded 4 (in the "
     "sorted order); class is A/B/C. Rows in the sorted order."),
    "abc.csv",
    '''
import csv
from pathlib import Path
def check(out):
    src=list(csv.DictReader(open(Path(out)/"inventory.csv")))
    for s in src: s["uv"]=int(s["annual_demand"])*float(s["unit_cost"])
    src.sort(key=lambda x:(-x["uv"],x["sku"]))
    total=sum(s["uv"] for s in src)
    cum=0.0;exp=[]
    for s in src:
        cum+=s["uv"];share=cum/total
        cls="A" if share<=0.80+1e-9 else ("B" if share<=0.95+1e-9 else "C")
        # include crossing SKU in the lower class boundary: A if previous cum < 80
        exp.append((s["sku"],round(s["uv"],2),round(share*100,4),cls))
    # recompute class by the "previous cumulative" rule
    cum=0.0;exp=[]
    for s in src:
        prev=cum;cum+=s["uv"];share=cum/total
        cls="A" if prev<0.80*total-1e-6 else ("B" if prev<0.95*total-1e-6 else "C")
        exp.append((s["sku"],round(s["uv"],2),round(share*100,4),cls))
    p=Path(out)/"abc.csv";assert p.exists()
    rows=list(csv.DictReader(open(p)))
    assert len(rows)==len(exp)
    for r,e in zip(rows,exp):
        assert r["sku"]==e[0],f"order {r['sku']}!={e[0]}"
        assert abs(float(r["usage_value"])-e[1])<0.01
        assert abs(float(r["cum_share_pct"])-e[2])<1e-3
        assert r["class"]==e[3],f"{r['sku']} class {r['class']}!={e[3]}"
''',
    '''
import csv
src=list(csv.DictReader(open("inventory.csv")))
for s in src: s["uv"]=int(s["annual_demand"])*float(s["unit_cost"])
src.sort(key=lambda x:(-x["uv"],x["sku"]))
total=sum(s["uv"] for s in src);cum=0.0
with open("abc.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["sku","usage_value","cum_share_pct","class"])
    for s in src:
        prev=cum;cum+=s["uv"];share=cum/total
        cls="A" if prev<0.80*total-1e-6 else ("B" if prev<0.95*total-1e-6 else "C")
        w.writerow([s["sku"],f"{s['uv']:.2f}",f"{share*100:.4f}",cls])
''')

# 7. data-analyst: duplicate detection ---------------------------------------
def _dup_inputs():
    rows = [
        {"txn_id": "T1", "date": "2024-01-01", "vendor": "Acme", "amount": 100.0},
        {"txn_id": "T2", "date": "2024-01-01", "vendor": "Acme", "amount": 100.0},
        {"txn_id": "T3", "date": "2024-01-02", "vendor": "Beta", "amount": 250.0},
        {"txn_id": "T4", "date": "2024-01-02", "vendor": "Beta", "amount": 250.0},
        {"txn_id": "T5", "date": "2024-01-02", "vendor": "Beta", "amount": 250.0},
        {"txn_id": "T6", "date": "2024-01-03", "vendor": "Gamma", "amount": 75.0},
        {"txn_id": "T7", "date": "2024-01-04", "vendor": "Acme", "amount": 100.0},
        {"txn_id": "T8", "date": "2024-01-05", "vendor": "Delta", "amount": 500.0},
    ]
    return {"transactions.csv": rows}

add("duplicate-audit", "licensing_examiners_and_inspectors",
    _dup_inputs(),
    ("transactions.csv has txn_id,date,vendor,amount. A duplicate GROUP is a set of 2+ "
     "transactions sharing the SAME date, vendor AND amount. WRITE duplicates.csv with columns "
     "group_id,date,vendor,amount,txn_ids,n. One row per duplicate group; group_id G001,G002,... "
     "ordered by date then vendor then amount; txn_ids is the member txn_ids joined by '|' in "
     "ascending order; n is the count. Also WRITE summary.csv with columns total_txns,"
     "duplicate_groups,txns_in_duplicate_groups,excess_amount (one row). excess_amount = sum over "
     "groups of (n-1)*amount (the overpayment if duplicates were paid), 2 decimals."),
    "duplicates.csv",
    '''
import csv
from collections import defaultdict
from pathlib import Path
def check(out):
    src=list(csv.DictReader(open(Path(out)/"transactions.csv")))
    groups=defaultdict(list)
    for r in src: groups[(r["date"],r["vendor"],float(r["amount"]))].append(r["txn_id"])
    dups=sorted([(k,sorted(v)) for k,v in groups.items() if len(v)>=2],key=lambda kv:(kv[0][0],kv[0][1],kv[0][2]))
    p=Path(out)/"duplicates.csv";assert p.exists()
    rows=list(csv.DictReader(open(p)))
    assert len(rows)==len(dups)
    for i,(r,(k,ids)) in enumerate(zip(rows,dups)):
        assert r["group_id"]==f"G{i+1:03d}"
        assert r["date"]==k[0] and r["vendor"]==k[1] and abs(float(r["amount"])-k[2])<0.01
        assert r["txn_ids"]=="|".join(ids) and int(r["n"])==len(ids)
    s=Path(out)/"summary.csv";assert s.exists()
    sr=list(csv.DictReader(open(s)))[0]
    excess=sum((len(ids)-1)*k[2] for k,ids in dups)
    assert int(sr["total_txns"])==len(src)
    assert int(sr["duplicate_groups"])==len(dups)
    assert int(sr["txns_in_duplicate_groups"])==sum(len(ids) for _,ids in dups)
    assert abs(float(sr["excess_amount"])-round(excess,2))<0.01
''',
    '''
import csv
from collections import defaultdict
src=list(csv.DictReader(open("transactions.csv")))
groups=defaultdict(list)
for r in src: groups[(r["date"],r["vendor"],float(r["amount"]))].append(r["txn_id"])
dups=sorted([(k,sorted(v)) for k,v in groups.items() if len(v)>=2],key=lambda kv:(kv[0][0],kv[0][1],kv[0][2]))
with open("duplicates.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["group_id","date","vendor","amount","txn_ids","n"])
    for i,(k,ids) in enumerate(dups): w.writerow([f"G{i+1:03d}",k[0],k[1],f"{k[2]:.2f}","|".join(ids),len(ids)])
excess=sum((len(ids)-1)*k[2] for k,ids in dups)
with open("summary.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["total_txns","duplicate_groups","txns_in_duplicate_groups","excess_amount"])
    w.writerow([len(src),len(dups),sum(len(ids) for _,ids in dups),f"{excess:.2f}"])
''')

# 8. operations: weekly coverage roster --------------------------------------
def _ops_inputs():
    demand = [{"day": d, "required": n} for d, n in
              [("Mon", 4), ("Tue", 5), ("Wed", 3), ("Thu", 6), ("Fri", 5), ("Sat", 2), ("Sun", 1)]]
    staff = [{"name": f"w{i}", "max_days": 5, "available": days} for i, days in enumerate([
        "Mon,Tue,Wed,Thu,Fri", "Mon,Tue,Wed,Sat,Sun", "Tue,Wed,Thu,Fri,Sat",
        "Mon,Wed,Thu,Fri,Sun", "Mon,Tue,Thu,Fri,Sat", "Wed,Thu,Fri,Sat,Sun",
        "Mon,Tue,Wed,Thu,Sun"], 1)]
    return {"demand.csv": demand, "staff.csv": staff}

add("coverage-roster", "police_fire_and_ambulance_dispatchers",
    _ops_inputs(),
    ("demand.csv (day,required) gives minimum staff per day. staff.csv (name,max_days,"
     "available) gives each worker's available days (comma-separated) and max days per week. "
     "Assign workers to days to meet every day's required count, respecting availability and "
     "max_days, minimizing total assignments. WRITE roster.csv with columns day,assigned,names "
     "(names comma-separated, sorted) and summary.csv with columns total_assignments,met "
     "(met='yes' if all days meet required else 'no'). Use this deterministic greedy: process "
     "days in order Mon,Tue,Wed,Thu,Fri,Sat,Sun; for each day pick available workers with the "
     "MOST remaining capacity (max_days minus already-assigned), tie-break by name ascending, "
     "until required is met. total_assignments = sum of assigned counts."),
    "roster.csv",
    '''
import csv
from pathlib import Path
def check(out):
    demand=list(csv.DictReader(open(Path(out)/"demand.csv")))
    staff=list(csv.DictReader(open(Path(out)/"staff.csv")))
    order=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    cap={s["name"]:int(s["max_days"]) for s in staff}
    avail={s["name"]:set(s["available"].split(",")) for s in staff}
    used={n:0 for n in cap};roster={}
    for d in order:
        req=int([x for x in demand if x["day"]==d][0]["required"])
        cand=sorted([n for n in cap if d in avail[n] and used[n]<cap[n]],key=lambda n:(-(cap[n]-used[n]),n))
        chosen=cand[:req]
        for n in chosen: used[n]+=1
        roster[d]=sorted(chosen)
    p=Path(out)/"roster.csv";assert p.exists()
    rows=list(csv.DictReader(open(p)))
    assert [r["day"] for r in rows]==order
    for r in rows:
        d=r["day"];assert r["names"]==",".join(roster[d]),f"{d} names"
        assert int(r["assigned"])==len(roster[d])
    s=Path(out)/"summary.csv";assert s.exists()
    sr=list(csv.DictReader(open(s)))[0]
    tot=sum(len(v) for v in roster.values())
    met="yes" if all(len(roster[d])>=int([x for x in demand if x["day"]==d][0]["required"]) for d in order) else "no"
    assert int(sr["total_assignments"])==tot and sr["met"]==met
''',
    '''
import csv
demand=list(csv.DictReader(open("demand.csv")));staff=list(csv.DictReader(open("staff.csv")))
order=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
cap={s["name"]:int(s["max_days"]) for s in staff};avail={s["name"]:set(s["available"].split(",")) for s in staff}
used={n:0 for n in cap};roster={}
for d in order:
    req=int([x for x in demand if x["day"]==d][0]["required"])
    cand=sorted([n for n in cap if d in avail[n] and used[n]<cap[n]],key=lambda n:(-(cap[n]-used[n]),n))
    chosen=cand[:req]
    for n in chosen: used[n]+=1
    roster[d]=sorted(chosen)
with open("roster.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["day","assigned","names"])
    for d in order: w.writerow([d,len(roster[d]),",".join(roster[d])])
tot=sum(len(v) for v in roster.values())
met="yes" if all(len(roster[d])>=int([x for x in demand if x["day"]==d][0]["required"]) for d in order) else "no"
with open("summary.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow(["total_assignments","met"]);w.writerow([tot,met])
''')


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    import subprocess
    ok = 0
    for t in TASKS:
        d = EX / "taskpool" / "jobbench" / t["name"]
        (d / "files").mkdir(parents=True, exist_ok=True)
        (d / "tests").mkdir(exist_ok=True)
        (d / "solution").mkdir(exist_ok=True)
        for fn, rows in t["inputs"].items():
            write_csv(d / "files" / fn, rows)
        # tests: embed check, call it on the sandbox (cwd). conftest adds nothing;
        # the test reads inputs from cwd (the sandbox) which has files/ copied in.
        test_src = (t["check_src"] +
                    "\ndef test_output():\n    import os\n    check(os.getcwd())\n")
        (d / "tests" / "test_outputs.py").write_text(test_src)
        (d / "solution" / "solve.sh").write_text(
            "#!/bin/bash\nset -e\npython3 - <<'PY'\n" + t["solve_src"] + "\nPY\n")
        task = {
            "id": f"jobbench/{t['name']}", "category": "jobbench", "kind": "tools",
            "env": {"type": "sandbox"},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": t["instruction"]}],
            "profile": "general", "max_tokens": 16384, "max_turns": 24,
            "total_token_budget": 131072,
            "verify": {"type": "pytest", "tests": "tests", "timeout": 120},
            "meta": {"source": "authored-jobbench-style", "occupation": t["occupation"]},
        }
        (d / "task.json").write_text(json.dumps(task, indent=1))
        r = subprocess.run([sys.executable, "-I", str(EX / "tools" / "prove_task.py"), str(d)],
                           capture_output=True, text=True, cwd=str(EX))
        proven = "reference solution: passed=True" in r.stdout and "untouched state: passed=False" in r.stdout
        ok += proven
        print(f"{t['name']}: proven={proven}")
        if not proven:
            print(r.stdout[-800:])
    print(f"\n{ok}/{len(TASKS)} jobbench tasks proven")


if __name__ == "__main__":
    main()
