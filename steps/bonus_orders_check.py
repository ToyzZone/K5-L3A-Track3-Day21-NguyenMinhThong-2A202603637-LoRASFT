#!/usr/bin/env python3
"""Bonus · how the orders benchmark fails: wrong content, or no longer a JSON object at all?

    python steps/bonus_orders_check.py        # reads results/bonus/*-orders-zero.json → results/bonus/orders_check.json

pass^k alone cannot tell "extracts as badly as the base" from "the adapter now answers with a tool call".
The second is the damage a regression check is looking for, so count the answers that still parse as the
JSON object the task asks for (the four keys), whatever their values.
"""
import json
import re

from _common import ROOT

KEYS = {"san_pham", "so_luong", "tinh", "giao_nhanh"}


def valid(answer: str) -> bool:
    m = re.search(r"\{.*\}", answer, flags=re.S)       # the base wraps its JSON in a ```json fence
    try:
        return set(json.loads(m.group(0))) == KEYS
    except (AttributeError, ValueError, TypeError):
        return False


assert valid('```json\n{"san_pham": "a", "so_luong": 1, "tinh": "b", "giao_nhanh": true}\n```')
assert not valid('<tool_call>{"name": "get_shipment"}</tool_call>') and not valid("")

out = {}
for p in sorted((ROOT / "results" / "bonus").glob("*-orders-zero.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    out[r["adapter"]] = {"n_items": r["n_tasks"], "k": r["k"], "pass1": r["pass1"], "pass_k": r["pass_k"],
                         "valid_json_object": f'{sum(valid(t["answer"]) for t in r["trials"])}/{len(r["trials"])}'}
(ROOT / "results" / "bonus" / "orders_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
