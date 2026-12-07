#!/usr/bin/env python3
"""Step 2 for a slow machine · the same LoRA SFT as labkit.train, with the shared prompt prefix run once per step.

Why: every tool-call row opens with the same 883 tokens (system prompt + rules + 6 tool schemas); only the last
~190 differ. labkit.train runs all ~1076 tokens for each of the 8 rows of an optimizer step (125 s/step on an
M1 CPU = 4.5 h per adapter). Here, per optimizer step:
  1. the common prefix runs ONCE, with gradients (its keys/values depend on the LoRA weights);
  2. each row runs only its own suffix on top of those keys/values and is back-propagated right away:
     that fills the LoRA gradients of the suffix path and d(loss)/d(prefix keys/values);
  3. one backward through the prefix turns those into the LoRA gradients of the prefix path.
By the chain rule this is the same gradient as the plain forward (--selfcheck measures it on real rows).

Unchanged: the rows and the mask (labkit.data.build_example, the mask step 1 audits), the loss (mean CE over a
row's supervised tokens, averaged over the 8 rows of a step), AdamW + cosine + warmup + clipping at 1.0 as in
transformers.Trainer. Changed, and said in the report: rows of one step come from one contract; LoRA dropout
on the prefix is sampled once per step instead of once per row.

    python steps/2_train_fast.py --selfcheck
    python steps/2_train_fast.py                                        # tool → adapters/n21-lora
    python steps/2_train_fast.py --contracts tool sql --out adapters/n21-both
"""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict

import torch
import torch.nn.functional as F
from _common import ROOT, banner
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, get_cosine_schedule_with_warmup

from labkit.data import IGNORE
from labkit.train import Config, build_dataset


def first_supervised(row):
    return next(i for i, l in enumerate(row["labels"]) if l != IGNORE)


def common_prefix(rows):
    """Tokens shared by every row, stopping one short of the first supervised token so that the hidden state
    which predicts it is computed in the row's own pass."""
    ids = [r["input_ids"] for r in rows]
    limit = min(min(len(x) for x in ids), min(first_supervised(r) for r in rows) - 1)
    p = 0
    while p < limit and all(x[p] == ids[0][p] for x in ids):
        p += 1
    return p


def row_loss(head, hidden, labels):
    """Next-token CE on the supervised positions only (the 152k-way logits are not built anywhere else)."""
    y = labels[1:]
    m = y != IGNORE
    return F.cross_entropy(head(hidden[:-1][m]), y[m])


def backward_shared(model, rows, seed=0):
    """Accumulate d(mean row loss)/d(LoRA) into .grad; return the loss value.

    The prefix runs twice with the same dropout mask: first without a graph (rows only need its keys/values),
    then with one, after the rows are done. That way the prefix graph (1.6 GB) and a row graph (1.2 GB) are
    never alive together, which is what makes this fit next to the 2.9 GB of fp32 weights on a 16 GB Mac.
    """
    backbone, head = model.base_model.model.model, model.get_output_embeddings()
    P = common_prefix(rows)
    prefix = torch.tensor([rows[0]["input_ids"][:P]])

    def prefix_kv():
        torch.manual_seed(seed)
        cache = backbone(input_ids=prefix, use_cache=True).cache
        return [t for layer in cache.layers for t in (layer.keys, layer.values)]

    with torch.no_grad():
        leaves = prefix_kv()
    for t in leaves:
        t.requires_grad_()
    total = 0.0
    for r in rows:
        ids, lab = torch.tensor([r["input_ids"][P:]]), torch.tensor(r["labels"][P:])
        cache = DynamicCache(list(zip(leaves[0::2], leaves[1::2])))
        h = backbone(input_ids=ids, cache=cache, use_cache=True).last_hidden_state[0]
        loss = row_loss(head, h, lab) / len(rows)
        loss.backward()                      # grads land in LoRA and in `leaves`
        total += loss.item()
        del h, loss, cache                   # drop this row's graph before the next row builds its own
    seeds = [t.grad for t in leaves]
    del leaves
    # the prefix path, once. With LoRA on q/v only, layer-0 keys are k_proj(frozen embeddings): constants, no graph.
    kv, gr = zip(*[(t, g) for t, g in zip(prefix_kv(), seeds) if t.requires_grad])
    torch.autograd.backward(kv, grad_tensors=gr)
    return total


def backward_plain(model, rows):
    """The reference: one full forward per row, exactly what transformers.Trainer does with batch 1 × accumulation."""
    total = 0.0
    for r in rows:
        out = model(input_ids=torch.tensor([r["input_ids"]]), labels=torch.tensor([r["labels"]]))
        (out.loss / len(rows)).backward()
        total += out.loss.item() / len(rows)
    return total


def groups(feats, size, seed):
    """Steps of `size` rows that share an opening (= one contract), shuffled."""
    by = defaultdict(list)
    for f in feats:
        by[tuple(f["input_ids"][:48])].append(f)
    rng = random.Random(seed)
    out = []
    for rows in by.values():
        rng.shuffle(rows)
        out += [rows[i:i + size] for i in range(0, len(rows), size)]
    rng.shuffle(out)
    return out


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])


ap = argparse.ArgumentParser()
ap.add_argument("--contracts", nargs="+", default=["tool"], choices=["tool", "sql"])
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--target", default="all-linear")
ap.add_argument("--out", default="adapters/n21-lora")
ap.add_argument("--max-rows", type=int)
ap.add_argument("--stop-at", type=int, help="stop after N steps of the unchanged schedule (compare with a step-N checkpoint)")
ap.add_argument("--selfcheck", action="store_true", help="compare loss and gradient with the plain forward on 3 rows")
a = ap.parse_args()

cfg = Config(contracts=tuple(a.contracts), r=a.r, alpha=a.alpha, lr=a.lr, epochs=a.epochs, out=a.out,
             target_modules=a.target if a.target == "all-linear" else a.target.split(","), max_rows=a.max_rows)
banner(f"train (shared prefix) {cfg.contracts} · r={cfg.r} α={cfg.alpha} lr={cfg.lr} target={a.target} → {cfg.out}")
torch.manual_seed(cfg.seed)
tok = AutoTokenizer.from_pretrained(cfg.model_id)
feats, report = build_dataset(tok, cfg)
print(f"dataset: {json.dumps(report)}")
model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=torch.float32)
model = get_peft_model(model, LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                         target_modules=cfg.target_modules, task_type="CAUSAL_LM"))
params = [p for p in model.parameters() if p.requires_grad]
n_train, n_all = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
print(f"trainable params: {n_train:,} / {n_all:,} ({100 * n_train / n_all:.2f}%)")

if a.selfcheck:
    model.eval()                                       # dropout off: the two passes must agree exactly
    for n, p in model.named_parameters():
        if "lora_B" in n:                              # B starts at 0, which would zero every gradient of A
            torch.nn.init.normal_(p, std=0.02)
    rows = feats[:2] + feats[-1:]
    t = time.time(); l1 = backward_plain(model, rows); g1 = grads(model).clone(); t1 = time.time() - t
    model.zero_grad()
    t = time.time(); l2 = backward_shared(model, rows); g2 = grads(model); t2 = time.time() - t
    cos = F.cosine_similarity(g1.double(), g2.double(), dim=0).item()   # fp32 sums over 10M values drift past 1
    rel = ((g1 - g2).norm() / g1.norm()).item()
    print(f"plain  loss {l1:.6f}  {t1:.1f}s\nshared loss {l2:.6f}  {t2:.1f}s  (prefix {common_prefix(rows)} tokens)\n"
          f"gradient: cosine {cos:.6f} · relative difference {rel:.2e} · norm {g1.norm():.4f}")
    assert abs(l1 - l2) < 1e-4 and cos > 0.9999 and rel < 1e-2, "shared-prefix pass disagrees with the plain forward"
    print("OK: same loss, same gradient")
    raise SystemExit(0)

steps_ = groups(feats, cfg.effective_batch, cfg.seed)
steps_ = (steps_ * math.ceil(cfg.epochs))[: round(len(steps_) * cfg.epochs)]
opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, cfg.warmup_steps, len(steps_))
out = ROOT / cfg.out
model.train()
log, t0 = [], time.time()
for i, rows in enumerate(steps_, 1):
    loss = backward_shared(model, rows, seed=cfg.seed * 100003 + i)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad()
    log.append({"step": i, "loss": round(loss, 4)})
    if i % 5 == 0 or i == len(steps_):
        eta = (time.time() - t0) / i * (len(steps_) - i)
        print(f"  step {i}/{len(steps_)}  loss {sum(x['loss'] for x in log[-5:]) / len(log[-5:]):.4f}  eta {eta / 60:.1f} min", flush=True)
    if i % 20 == 0:
        model.save_pretrained(out)                     # a crash late in the run keeps most of the work
    if i == a.stop_at:
        break
wall = time.time() - t0
model.save_pretrained(out)
tok.save_pretrained(out)
meta = {"config": asdict(cfg), "trainer": "steps/2_train_fast.py (shared prefix, one contract per step)",
        "device": {"device": "cpu", "precision": "fp32", "note": "Apple M1 CPU"}, "dataset": report,
        "trainable_params": n_train, "total_params": n_all, "steps": i, "schedule_steps": len(steps_), "wall_s": round(wall, 1), "loss_log": log}
(out / "train_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"saved adapter → {out}  ({wall / 60:.1f} min) · rows {report['rows']} · supervised {report['supervised_share']:.1%} of tokens")
