"""x3 pilot: does plain sequential full fine-tuning of a small pretrained language model forget, and how much?

Measures forgetting only (no lesions, no importance measures), so it cannot inform later criteria.
For one task order it fine-tunes on each task in turn and, before training and after every task,
scores every task's validation set by label-word log-likelihood. Writes one JSON per run.

    python experiments/x3_pilot.py --order O1 --lr 3e-5 --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.lm.data import ORDERS, load_task  # noqa: E402
from exccl.lm.tasks import _pad_id, accuracy, encode, lm_loss, train_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m-deduped")
    ap.add_argument("--revision", default="step143000")  # Pythia's final checkpoint, fixed
    ap.add_argument("--order", default="O1", choices=sorted(ORDERS))
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--val-per-class", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--no-checkpointing", action="store_true",
                    help="store activations instead of recomputing them (needs more GPU memory)")
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x3_pilot"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.float32).to(dev)
    pad = _pad_id(tok)
    if not a.no_checkpointing:  # the GPU is shared; recomputing activations keeps training under ~3 GB
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    order = ORDERS[a.order]
    data = {}
    for name in order:
        spec, (xtr, ytr), (xva, yva) = load_task(name, a.n_train, a.val_per_class, a.data_seed)
        data[name] = (encode(tok, spec, xtr, ytr, a.max_len), encode(tok, spec, xva, yva, a.max_len))
        print(f"{name}: train {len(ytr)}, val {len(yva)}", flush=True)

    def eval_all():
        return {n: round(accuracy(model, data[n][1], pad, dev, a.eval_batch), 2) for n in order}

    t0 = time.time()
    acc = {"before": eval_all()}
    print("before", acc["before"], flush=True)
    log = []
    for k, name in enumerate(order):
        enc = data[name][0]
        steps = a.epochs * math.ceil(len(enc.prompts) / a.batch)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
        warm = max(1, int(a.warmup * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
        model.train()
        step, losses, ts = 0, [], time.time()
        for ep in range(a.epochs):
            perm = list(range(len(enc.prompts)))
            random.shuffle(perm)
            for s in range(0, len(perm), a.batch):
                ids, att, lab, _ = train_batch(enc, perm[s:s + a.batch], pad, dev)
                loss = lm_loss(model, ids, att, lab)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(float(loss))
                step += 1
        acc[f"after_{k + 1}_{name}"] = eval_all()
        log.append({"task": name, "steps": step, "loss_first": round(sum(losses[:20]) / max(1, len(losses[:20])), 4),
                    "loss_last": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
                    "seconds": round(time.time() - ts, 1)})
        print(f"after {name}:", acc[f"after_{k + 1}_{name}"], log[-1], flush=True)

    rows = list(acc.values())
    final = rows[-1]
    just_learned = {n: rows[k + 1][n] for k, n in enumerate(order)}
    forgetting = {n: round(just_learned[n] - final[n], 2) for n in order[:-1]}
    res = {"config": vars(a), "order": order, "acc": acc, "train": log,
           "final_mean": round(sum(final.values()) / len(final), 2),
           "just_learned": just_learned, "forgetting": forgetting,
           "mean_forgetting": round(sum(forgetting.values()) / len(forgetting), 2),
           "seconds": round(time.time() - t0, 1), "split": "val",
           "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"pilot_{a.order}_lr{a.lr:g}_s{a.seed}.json"
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("final_mean", "just_learned", "forgetting", "mean_forgetting",
                                          "seconds", "gpu_mem_gb")}), flush=True)


if __name__ == "__main__":
    main()
