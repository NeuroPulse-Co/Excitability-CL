"""x3-lm-forgetting: sequential fine-tuning with task maps, lesions, per-neuron change and probes.

One run = one task order and one seed. After learning each task t (except the last), every MLP neuron
gets four scores on task t's training examples (label-token positions): activation, Taylor, use and
Fisher-neuron (as in x4). The top 2% per layer by each score, and 10 random 2% draws, are mean-ablated
to measure the drop in task t's validation accuracy. After every later stage s, the per-neuron change
since the end of task t is stored. Accuracy on every task and a linear probe on every task are
measured before training and after every stage. Scoring is in x3_analyse.py.

    python experiments/x3_maps.py --order O1 --seed 0 --lr 1e-5 --out OUT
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.lm.data import ORDERS, load_task  # noqa: E402
from exccl.lm.neurons import MLPNeurons, mlp_layers, snapshot, weight_change  # noqa: E402
from exccl.lm.tasks import _hidden, _pad_id, accuracy, encode, lm_loss, train_batch  # noqa: E402

SCORES = ("activation", "taylor", "use", "fisher")
K_PCT = 2.0
N_RANDOM = 10


def task_maps(model, neurons: MLPNeurons, enc, pad: int, batch: int, device) -> dict[str, torch.Tensor]:
    """Four per-neuron scores plus the mean activation, on label-token positions of ``enc`` (no training)."""
    layers = mlp_layers(model)
    req = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for l in layers:
        for p in (l.dense_h_to_4h.weight, l.dense_h_to_4h.bias, l.dense_4h_to_h.weight):
            p.requires_grad_(True)
    was = model.training
    model.eval()
    fisher = torch.zeros(len(layers), neurons.width)
    neurons.reset_stats()
    neurons.recording = True
    try:
        for s in range(0, len(enc.prompts), batch):
            ids, att, lab, tm = train_batch(enc, list(range(s, min(s + batch, len(enc.prompts)))), pad, device)
            neurons.token_mask = tm
            lm_loss(model, ids, att, lab).backward()
            with torch.no_grad():
                for i, l in enumerate(layers):
                    fisher[i] += ((l.dense_h_to_4h.weight.grad ** 2).sum(1) + l.dense_h_to_4h.bias.grad ** 2
                                  + (l.dense_4h_to_h.weight.grad ** 2).sum(0)).float().cpu()
            model.zero_grad(set_to_none=True)
    finally:
        neurons.recording, neurons.token_mask = False, None
        for n, p in model.named_parameters():
            p.requires_grad_(req[n])
        model.train(was)
    st = neurons.stats()
    w_out = torch.stack([l.dense_4h_to_h.weight.detach().float().norm(dim=0).cpu() for l in layers])
    return {"activation": st["sq"].sqrt() * w_out, "taylor": st["taylor"], "use": st["use"], "fisher": fisher,
            "mean": st["mean"]}


def top_per_layer(score: torch.Tensor, n_k: int) -> torch.Tensor:
    width = score.shape[1]
    return torch.cat([torch.topk(score[i], n_k).indices + i * width for i in range(score.shape[0])])


def random_per_layer(n_layers: int, width: int, n_k: int, gen: torch.Generator) -> torch.Tensor:
    return torch.cat([torch.randperm(width, generator=gen)[:n_k] + i * width for i in range(n_layers)])


def neuron_change(before: dict, model) -> torch.Tensor:
    """(n_layers, width) L2 norm of the change in each neuron's incoming row, bias and outgoing column."""
    wc = weight_change(before, model)
    return torch.sqrt(wc["w_in"] ** 2 + wc["w_out"] ** 2)


@torch.no_grad()
def features(model, enc, pad: int, device, batch: int = 32) -> torch.Tensor:
    """Final hidden state at each prompt's last token, (n, d)."""
    out = []
    for s in range(0, len(enc.prompts), batch):
        idx = list(range(s, min(s + batch, len(enc.prompts))))
        L = max(len(enc.prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        last = torch.tensor([len(enc.prompts[i]) - 1 for i in idx])
        for r, i in enumerate(idx):
            ids[r, :len(enc.prompts[i])] = torch.tensor(enc.prompts[i])
            att[r, :len(enc.prompts[i])] = 1
        h = _hidden(model, ids.to(device), att.to(device))
        out.append(h[torch.arange(len(idx), device=h.device), last.to(h.device)].float().cpu())
    return torch.cat(out)


def probe_accuracy(xtr, ytr, xva, yva, n_classes: int, steps: int = 300, wd: float = 1e-3) -> float:
    """Multinomial logistic regression on standardised features (full-batch, Adam); validation accuracy."""
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    torch.manual_seed(0)
    lin = torch.nn.Linear(xtr.shape[1], n_classes)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(lin(xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        return 100.0 * float((lin(xva).argmax(1) == yva).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m-deduped")
    ap.add_argument("--revision", default="step143000")
    ap.add_argument("--order", default="O1", choices=sorted(ORDERS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--val-per-class", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x3"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.float32).to(dev)
    pad = _pad_id(tok)
    neurons = MLPNeurons(model)
    order = ORDERS[a.order]
    data, n_cls = {}, {}
    for name in order:
        spec, (xtr, ytr), (xva, yva) = load_task(name, a.n_train, a.val_per_class, a.seed)
        data[name] = (encode(tok, spec, xtr, ytr, a.max_len), encode(tok, spec, xva, yva, a.max_len))
        n_cls[name] = len(spec.labels)

    def eval_all():
        return {n: round(accuracy(model, data[n][1], pad, dev, a.eval_batch), 2) for n in order}

    def probe_all():
        model.eval()
        r = {}
        for n in order:
            tr, va = data[n]
            r[n] = round(probe_accuracy(features(model, tr, pad, dev), tr.y, features(model, va, pad, dev), va.y,
                                        n_cls[n]), 2)
        return r

    t0 = time.time()
    acc, probe = {"before": eval_all()}, {"before": probe_all()}
    lesions, snaps, maps, change = {}, {}, {}, {}
    width, n_layers = neurons.width, neurons.n
    n_k = round(K_PCT / 100 * width)
    for k, name in enumerate(order):
        enc = data[name][0]
        steps = a.epochs * math.ceil(len(enc.prompts) / a.batch)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
        warm = max(1, int(a.warmup * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.train()
        for _ in range(a.epochs):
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
        del opt, sched
        model.gradient_checkpointing_disable()
        stage = f"after_{k + 1}_{name}"
        acc[stage], probe[stage] = eval_all(), probe_all()
        for t in snaps:  # change since the end of each earlier task
            change[f"{t}->{name}"] = neuron_change(snaps[t], model)
        if k < len(order) - 1:  # the last task is never forgotten and is not mapped
            m = task_maps(model, neurons, enc, pad, a.batch, dev)
            neurons.set_means(m["mean"])
            va = data[name][1]
            base = accuracy(model, va, pad, dev, a.eval_batch)
            res = {"base": round(base, 2)}
            for sc in SCORES:
                neurons.lesion(top_per_layer(m[sc], n_k))
                res[sc] = round(base - accuracy(model, va, pad, dev, a.eval_batch), 2)
            gen = torch.Generator().manual_seed(1000 * a.seed + k)
            res["random"] = []
            for _ in range(N_RANDOM):
                neurons.lesion(random_per_layer(n_layers, width, n_k, gen))
                res["random"].append(round(base - accuracy(model, va, pad, dev, a.eval_batch), 2))
            neurons.lesion(None)
            neurons.set_means(None)
            lesions[name] = res
            maps[name] = {sc: m[sc] for sc in SCORES}
            snaps[name] = snapshot(model)
        print(f"{stage}: acc {acc[stage]} probe {probe[stage]} lesion {lesions.get(name)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.order}_s{a.seed}"
    torch.save({"maps": {t: {s: v.half() for s, v in d.items()} for t, d in maps.items()},
                "change": {p: v.half() for p, v in change.items()}}, out / f"x3_{tag}.pt")
    (out / f"x3_{tag}.json").write_text(json.dumps({
        "config": vars(a), "order": order, "acc": acc, "probe": probe, "lesions": lesions,
        "n_per_layer": n_k, "seconds": round(time.time() - t0, 1), "split": "val",
        "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None}, indent=1))
    print(f"done {tag} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
