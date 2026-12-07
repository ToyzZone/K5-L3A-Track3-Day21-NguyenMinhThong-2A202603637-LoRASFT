#!/usr/bin/env python3
"""Bonus · score one more model on the SAME dev task IDs as step 3, without touching the step-3 files.

    python steps/bonus_eval.py --adapter adapters/n21-qv --name qv --backend gguf           # tool·zero + sql·few
    python steps/bonus_eval.py --adapter adapters/n21-both --name both --backend gguf --runs tool:zero sql:zero \
                               --bench examples/free/orders.jsonl                    # + a third, untrained benchmark
    python steps/bonus_eval.py --adapter base --name base --backend gguf --runs sql:zero --bench examples/free/orders.jsonl
    python steps/bonus_eval.py --adapter adapters/n21-lora --name preexport-hf --runs tool:zero --limit 20
                                    # the un-exported transformers model on a slice: the "before" row of step 4

Writes results/bonus/<name>-<contract>-<mode>.json. Step 3's runs are not repeated: k, temperature and
task IDs are taken from results/adapted-tool-zero.json / base-sql-few.json, so every bonus row is
comparable with the step-3 table.
"""
import argparse
import contextlib
import json

from _common import ROOT, banner

from labkit import custom, data, evaluate, export
from labkit.generate import HFBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True, help='adapter dir, or "base" for the plain model')
ap.add_argument("--name", required=True)
ap.add_argument("--runs", nargs="*", default=["tool:zero", "sql:few"], help="contract:mode pairs")
ap.add_argument("--backend", default="hf", choices=["hf", "gguf"])
ap.add_argument("--limit", type=int, help="first N of the step-3 task IDs (in data/tasks.jsonl order)")
ap.add_argument("--bench", help="a benchmark no adapter was trained on (JSONL, scorer json)")
ap.add_argument("--bench-limit", type=int, default=60)
ap.add_argument("--batch", type=int, default=16, help="hf on a CPU: 4 keeps the KV cache of a batch near 1.4 GB")
a = ap.parse_args()

R = ROOT / "results"
ref = {"tool": json.loads((R / "adapted-tool-zero.json").read_text(encoding="utf-8")),
       "sql": json.loads((R / "base-sql-few.json").read_text(encoding="utf-8"))}
k, temp = ref["tool"]["k"], ref["tool"]["temperature"]
dev = [t for t in data.load_tasks() if t["split"] == "dev"]
adapter = None if a.adapter == "base" else a.adapter
(R / "bonus").mkdir(parents=True, exist_ok=True)

out = []
with (export.gguf_backend(adapter) if a.backend == "gguf"
      else contextlib.nullcontext(HFBackend(adapter=str(ROOT / adapter) if adapter else None))) as be:
    for spec in a.runs:
        c, mode = spec.split(":")
        ids = set(ref[c]["task_ids"])
        tasks = [t for t in dev if t["contract"] == c and t["task_id"] in ids][: a.limit]
        assert a.limit or len(tasks) == len(ids), "bonus runs must cover the step-3 task IDs"
        banner(f"{a.name} · {c} · {mode}")
        r = evaluate.run(be, tasks, c, mode=mode, k=k, temperature=temp, batch_size=a.batch)
        out.append(r | {"name": f"{a.name}-{c}-{mode}", "adapter": a.adapter})
    if a.bench:
        bench = custom.Bench(a.bench, default_scorer="json")
        banner(f"{a.name} · {bench.name} · zero")
        r = custom.evaluate(be, bench, bench.items[: a.bench_limit], mode="zero", k=k, temperature=temp)
        out.append(r | {"name": f"{a.name}-{bench.name}-zero", "adapter": a.adapter})
for r in out:
    evaluate.save(r, f"bonus/{r['name']}")
print("\n" + evaluate.table(out))
