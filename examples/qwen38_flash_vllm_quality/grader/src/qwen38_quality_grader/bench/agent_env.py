"""Deterministic stateful tool environments for the ``agent`` category.

BFCL-style multi-turn function calling: the model is given an API over a small
database (tables of records) and a goal that takes several dependent calls to
reach -- query, reconcile, insert, update, delete, aggregate, then submit an
answer. The environment is a pure-Python state machine: identical calls give
identical results, the final state is fully inspectable, and the verifier
checks it with frozen predicates. No user simulator, no network, no clock --
which is what makes the accuracy a stable regression indicator rather than a
noisy rollout metric.

Tasks declare their initial tables in ``env.spec``; the verifier (``state``)
evaluates frozen boolean expressions over the final state. The expressions are
written by the task author and frozen into taskdata -- never produced by the
model -- so a restricted ``eval`` is appropriate here.
"""

from __future__ import annotations

import json
import re


def _parse_json_arg(s, what: str):
    if isinstance(s, (dict, list)):
        return s
    try:
        return json.loads(s)
    except Exception as exc:
        raise ValueError(f"{what} must be JSON: {exc}")


class DbEnv:
    """Tables of records with an id key, plus a submit slot for the answer."""

    def __init__(self, spec: dict):
        self.tables: dict[str, list[dict]] = {
            name: [dict(r) for r in rows]
            for name, rows in (spec.get("tables") or {}).items()}
        self.submitted = None
        self.calls: list[dict] = []
        self._next_id = int(spec.get("next_id", 1000))

    def tool_defs(self) -> list[dict]:
        def fn(name, desc, props, req):
            return {"type": "function", "function": {
                "name": name, "description": desc,
                "parameters": {"type": "object", "properties": props, "required": req}}}

        s = {"type": "string"}
        return [
            fn("list_tables", "List the tables and their record counts.", {}, []),
            fn("query", "Return records of a table. filter is an optional JSON object of exact field matches; fields an optional list of fields to keep; limit an optional integer.",
               {"table": s, "filter": s, "fields": s, "limit": s}, ["table"]),
            fn("aggregate", "Aggregate a numeric field over a table: op is one of sum, count, min, max, avg. filter is an optional JSON object of exact field matches.",
               {"table": s, "op": s, "field": s, "filter": s}, ["table", "op"]),
            fn("insert", "Insert a record (JSON object) into a table. An id is assigned if absent; returns the record.",
               {"table": s, "record": s}, ["table", "record"]),
            fn("update", "Update fields (JSON object) of the record with the given id. Returns the updated record.",
               {"table": s, "id": s, "fields": s}, ["table", "id", "fields"]),
            fn("delete", "Delete the record with the given id. Returns the deleted record.",
               {"table": s, "id": s}, ["table", "id"]),
            fn("submit", "Submit the final answer to the task (a string). Call exactly once, when done.",
               {"answer": s}, ["answer"]),
        ]

    # ------------------------------------------------------------------ calls

    def call(self, name: str, args: dict) -> str:
        self.calls.append({"name": name, "args": args})
        try:
            return self._call(name, args)
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def _find(self, table: str, rid) -> dict:
        rows = self.tables.get(table)
        if rows is None:
            raise ValueError(f"no such table: {table}")
        for r in rows:
            if str(r.get("id")) == str(rid):
                return r
        raise ValueError(f"no record with id {rid!r} in {table}")

    def _call(self, name: str, args: dict) -> str:
        if name == "list_tables":
            return json.dumps({t: len(rows) for t, rows in self.tables.items()})
        if name == "query":
            rows = self.tables.get(args.get("table"))
            if rows is None:
                raise ValueError(f"no such table: {args.get('table')}")
            flt = _parse_json_arg(args["filter"], "filter") if args.get("filter") else {}
            out = [r for r in rows if all(r.get(k) == v for k, v in flt.items())]
            if args.get("fields"):
                fields = _parse_json_arg(args["fields"], "fields")
                out = [{k: r.get(k) for k in fields} for r in out]
            if args.get("limit"):
                out = out[:int(args["limit"])]
            return json.dumps(out, ensure_ascii=False)
        if name == "aggregate":
            rows = self.tables.get(args.get("table"))
            if rows is None:
                raise ValueError(f"no such table: {args.get('table')}")
            flt = _parse_json_arg(args["filter"], "filter") if args.get("filter") else {}
            rows = [r for r in rows if all(r.get(k) == v for k, v in flt.items())]
            op = args.get("op")
            if op == "count":
                return json.dumps({"count": len(rows)})
            field = args.get("field")
            vals = [float(r[field]) for r in rows if r.get(field) is not None]
            if not vals:
                return json.dumps({"error": "no numeric values"})
            res = {"sum": sum(vals), "min": min(vals), "max": max(vals),
                   "avg": sum(vals) / len(vals)}.get(op)
            if res is None:
                raise ValueError(f"unknown op {op!r}")
            return json.dumps({op: res})
        if name == "insert":
            table = args.get("table")
            if table not in self.tables:
                self.tables[table] = []          # inserting creates a new table
            rec = _parse_json_arg(args.get("record"), "record")
            if not isinstance(rec, dict):
                raise ValueError("record must be a JSON object")
            rec = dict(rec)
            if rec.get("id") is None:
                rec["id"] = self._next_id
                self._next_id += 1
            self.tables[table].append(rec)
            return json.dumps(rec, ensure_ascii=False)
        if name == "update":
            rec = self._find(args.get("table"), args.get("id"))
            fields = _parse_json_arg(args.get("fields"), "fields")
            rec.update(fields)
            return json.dumps(rec, ensure_ascii=False)
        if name == "delete":
            table = args.get("table")
            rec = self._find(table, args.get("id"))
            self.tables[table].remove(rec)
            return json.dumps(rec, ensure_ascii=False)
        if name == "submit":
            self.submitted = str(args.get("answer", ""))
            return json.dumps({"ok": True, "submitted": self.submitted})
        raise ValueError(f"unknown tool {name!r}")

    # -------------------------------------------------------------- lifecycle

    def state(self) -> dict:
        return {"tables": self.tables, "submitted": self.submitted,
                "n_calls": len(self.calls)}

    def cleanup(self):
        pass


AGENT_SYSTEM = (
    "You are a meticulous operations agent. You act on a database through the "
    "provided tools. Inspect the data before changing it, make every change "
    "the task requires, and verify the result with a query before you submit. "
    "When done, call submit with the answer the task asks for. Do not ask "
    "questions; make reasonable assumptions and proceed."
)


def check_state(state: dict, checks: list[dict]) -> tuple[bool, list[dict]]:
    """Evaluate frozen predicates over the final state. All must hold."""
    scope = {"tables": state.get("tables") or {}, "submitted": state.get("submitted"),
             "n_calls": state.get("n_calls", 0), "re": re, "json": json,
             "len": len, "sum": sum, "min": min, "max": max, "abs": abs,
             "any": any, "all": all, "sorted": sorted, "set": set, "str": str,
             "int": int, "float": float, "round": round}
    results = []
    ok = True
    # Scope goes in GLOBALS, not locals: names in eval's locals are invisible
    # inside nested generator/comprehension scopes (a classic eval gotcha), and
    # the predicates use `all(... for ...)` heavily.
    globals_ = {**scope, "__builtins__": {}}
    for c in checks:
        try:
            val = bool(eval(c["expr"], globals_, {}))  # noqa: S307
        except Exception as exc:
            val = False
            c = {**c, "error": f"{type(exc).__name__}: {exc}"}
        ok = ok and val
        results.append({"desc": c.get("desc", c["expr"][:80]), "passed": val,
                        **({"error": c["error"]} if "error" in c else {})})
    return ok, results
