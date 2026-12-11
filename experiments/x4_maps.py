"""x4-use-maps: per-neuron maps of Pythia-160M from its own pretraining data, checked by lesions.

For each map seed (a disjoint sample of the deduplicated Pile), one pass of next-token loss with
gradients (weights frozen; nothing is trained) gives four scores per feed-forward neuron:
use (rate x mean|dL/dh|, x1's trace), Taylor (mean|h dL/dh|), activation (NeuPAT-style:
RMS(h) x output-weight norm) and Fisher-neuron (squared batch gradients of the neuron's incoming
and outgoing weights). Then, within every layer, the top k% neurons by each score, or k% random
neurons, are mean-ablated and general ability is measured: next-token loss on held-out Pile
validation text and zero-shot accuracy on ARC-Easy, SciQ and PIQA validation sets.

    python experiments/x4_maps.py --out OUT          # full run (pre-registered settings)
    python experiments/x4_analyse.py --runs OUT      # checks L1-L3 and the verdict
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.lm.evals import chunk_tokens, lm_batches, lm_eval_loss, load_mc, mc_accuracy, next_token_loss  # noqa: E402
from exccl.lm.neurons import MLPNeurons, mlp_layers  # noqa: E402

SCORES = ("use", "taylor", "activation", "fisher")
MC_TASKS = ("arc_easy", "sciq", "piqa")


def pile_texts(seed: int, n_seeds: int):
    """Documents of the deduplicated Pile training data whose stream index is ``seed`` mod ``n_seeds``,
    so the samples of different seeds are disjoint by construction."""
    from datasets import load_dataset

    for i, r in enumerate(load_dataset("EleutherAI/the_pile_deduplicated", split="train", streaming=True)):
        if i % n_seeds == seed:
            yield r["text"]


def pile_val_texts():
    from datasets import load_dataset

    for r in load_dataset("json", data_files="hf://datasets/monology/pile-uncopyrighted/val.jsonl.zst",
                          split="train", streaming=True):
        yield r["text"]


def compute_maps(model, neurons: MLPNeurons, blocks, batch: int, device) -> dict[str, torch.Tensor]:
    """One gradient pass over ``blocks``; returns the four scores plus the mean activation (n_layers, width)."""
    layers = mlp_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for l in layers:
        for p in (l.dense_h_to_4h.weight, l.dense_h_to_4h.bias, l.dense_4h_to_h.weight):
            p.requires_grad_(True)
    fisher = torch.zeros(len(layers), neurons.width)
    neurons.reset_stats()
    neurons.recording, neurons.token_mask = True, None
    model.eval()
    for ids, att in lm_batches(blocks, batch, device):
        next_token_loss(model, ids, att).backward()
        with torch.no_grad():
            for i, l in enumerate(layers):
                f = (l.dense_h_to_4h.weight.grad ** 2).sum(1) + l.dense_h_to_4h.bias.grad ** 2 \
                    + (l.dense_4h_to_h.weight.grad ** 2).sum(0)
                fisher[i] += f.float().cpu()
        model.zero_grad(set_to_none=True)
    neurons.recording = False
    st = neurons.stats()
    for p in model.parameters():
        p.requires_grad_(False)
    w_out = torch.stack([l.dense_4h_to_h.weight.detach().float().norm(dim=0).cpu() for l in layers])
    return {"use": st["use"], "taylor": st["taylor"], "activation": st["sq"].sqrt() * w_out, "fisher": fisher,
            "mean": st["mean"]}


def top_per_layer(score: torch.Tensor, n_k: int) -> torch.Tensor:
    """Flat (layer-major) indices of the ``n_k`` highest-scoring neurons in every layer."""
    width = score.shape[1]
    return torch.cat([torch.topk(score[i], n_k).indices + i * width for i in range(score.shape[0])])


def random_per_layer(n_layers: int, width: int, n_k: int, gen: torch.Generator) -> torch.Tensor:
    return torch.cat([torch.randperm(width, generator=gen)[:n_k] + i * width for i in range(n_layers)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m-deduped")
    ap.add_argument("--revision", default="step143000")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-map-seeds", type=int, default=3, help="number of disjoint Pile samples")
    ap.add_argument("--map-tokens", type=int, default=2_000_000)
    ap.add_argument("--eval-tokens", type=int, default=200_000)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--mc-n", type=int, default=500)
    ap.add_argument("--ks", type=float, nargs="+", default=[1.0, 2.0, 5.0])
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x4"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.float32).to(dev)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    neurons = MLPNeurons(model)

    t0 = time.time()
    val_blocks = chunk_tokens(tok, pile_val_texts(), a.block, a.eval_tokens)
    mc = {t: load_mc(tok, t, a.mc_n) for t in MC_TASKS}
    print(f"eval data: {len(val_blocks)} Pile validation blocks; " +
          ", ".join(f"{t} {len(v[1])}" for t, v in mc.items()), flush=True)

    def evaluate() -> dict:
        r = {"pile_loss": round(lm_eval_loss(model, val_blocks, a.eval_batch, dev), 5)}
        for t, (items, ans) in mc.items():
            r[t] = round(mc_accuracy(model, items, ans, pad, 32, dev), 2)
        r["mc_mean"] = round(sum(r[t] for t in MC_TASKS) / len(MC_TASKS), 3)
        return r

    neurons.lesion(None)
    intact = evaluate()
    print("intact", intact, f"({time.time() - t0:.0f}s)", flush=True)
    fields = ["seed", "score", "k", "draw", "n_per_layer", "pile_loss", "damage", *MC_TASKS, "mc_mean", "mc_drop"]
    rows = []
    n_layers, width = neurons.n, neurons.width
    for s in a.seeds:
        ts = time.time()
        blocks = chunk_tokens(tok, pile_texts(s, a.n_map_seeds), a.block, a.map_tokens)
        maps = compute_maps(model, neurons, blocks, a.batch, dev)
        torch.save({k: v.half() if k != "mean" else v for k, v in maps.items()}, out / f"maps_s{s}.pt")
        neurons.set_means(maps["mean"])
        print(f"seed {s}: map from {len(blocks)} blocks in {time.time() - ts:.0f}s", flush=True)
        for k in a.ks:
            n_k = round(k / 100 * width)
            conds = [(sc, 0, top_per_layer(maps[sc], n_k)) for sc in SCORES]
            gen = torch.Generator().manual_seed(100_000 * s + 1000 * int(k * 10))
            conds += [("random", d, random_per_layer(n_layers, width, n_k, gen)) for d in range(a.n_random)]
            for sc, d, idx in conds:
                neurons.lesion(idx)
                r = evaluate()
                rows.append({"seed": s, "score": sc, "k": k, "draw": d, "n_per_layer": n_k, **r,
                             "damage": round(r["pile_loss"] - intact["pile_loss"], 5),
                             "mc_drop": round(intact["mc_mean"] - r["mc_mean"], 3)})
                print(f"  s{s} k{k:g} {sc}{d if sc == 'random' else ''}: damage {rows[-1]['damage']:.4f} "
                      f"mc_drop {rows[-1]['mc_drop']:.2f}", flush=True)
            neurons.lesion(None)
        with open(out / "x4_lesions.csv", "w", newline="") as fh:  # rewritten after every seed
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows({f: r[f] for f in fields} for r in rows)
    (out / "x4_intact.json").write_text(json.dumps({"intact": intact, "config": vars(a),
                                                    "seconds": round(time.time() - t0, 1), "split": "val"}, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
