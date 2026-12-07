#!/usr/bin/env python3
"""Is dev really held out? Counts train/dev overlap by task_id and by request text → results/heldout_check.json.

    python steps/heldout_check.py
"""
import collections
import json

from _common import ROOT

from labkit import data

tasks = data.load_tasks()
traj = [json.loads(l) for l in (ROOT / "data" / "trajectories.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
dev_ids = {t["task_id"] for t in tasks if t["split"] == "dev"}
out = {"tasks": {f"{s}/{c}": n for (s, c), n in sorted(collections.Counter((t["split"], t["contract"]) for t in tasks).items())},
       "trajectories": len(traj),
       "trajectories_on_dev_task_ids": sum(t["task_id"] in dev_ids for t in traj)}
for c in ("tool", "sql"):
    train_text = {t["user"] for t in tasks if t["split"] == "train" and t["contract"] == c}
    dev_text = [t["user"] for t in tasks if t["split"] == "dev" and t["contract"] == c]
    out[f"dev_{c}_requests_also_in_train"] = f"{sum(u in train_text for u in dev_text)}/{len(dev_text)}"
assert out["trajectories_on_dev_task_ids"] == 0, "a training trajectory belongs to a dev task"
(ROOT / "results" / "heldout_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
