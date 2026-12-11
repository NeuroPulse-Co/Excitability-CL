"""General-ability evaluations for small causal language models: held-out language-modelling loss and
zero-shot multiple choice by summed log-likelihood (the "acc" metric of lm-evaluation-harness).

Only the positions that are scored go through the output layer, as in :mod:`exccl.lm.tasks`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .tasks import _hidden


def chunk_tokens(tok, texts, block: int, max_tokens: int) -> list[list[int]]:
    """Concatenate tokenized documents (each followed by EOS) and cut into blocks of ``block`` tokens,
    stopping once ``max_tokens`` tokens are collected. The last partial block is dropped."""
    eos = tok.eos_token_id
    blocks, buf, total = [], [], 0
    for t in texts:
        buf += tok.encode(t) + [eos]
        while len(buf) >= block:
            blocks.append(buf[:block])
            buf = buf[block:]
            total += block
            if total >= max_tokens:
                return blocks
    return blocks


def lm_batches(blocks: list[list[int]], batch: int, device="cpu"):
    for s in range(0, len(blocks), batch):
        ids = torch.tensor(blocks[s:s + batch], device=device)
        yield ids, torch.ones_like(ids)


def next_token_loss(model, ids, att) -> torch.Tensor:
    """Mean next-token cross-entropy over all positions of full (unpadded) blocks."""
    h = _hidden(model, ids, att)[:, :-1]
    logits = model.get_output_embeddings()(h)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1))


@torch.no_grad()
def lm_eval_loss(model, blocks: list[list[int]], batch: int = 8, device="cpu") -> float:
    """Mean next-token loss (nats per token) over ``blocks``; every block has the same length."""
    tot, n = 0.0, 0
    for ids, att in lm_batches(blocks, batch, device):
        tot += float(next_token_loss(model, ids, att)) * ids.numel()
        n += ids.numel()
    return tot / max(n, 1)


@torch.no_grad()
def choice_logprobs(model, items, pad_id: int, batch: int = 32, device="cpu") -> list[list[float]]:
    """Summed log-probability of every choice continuation.

    ``items`` is a list of (context_ids, [choice_ids, ...]). Returns one list of scores per item.
    """
    pairs = [(k, c, ctx, ch) for k, (ctx, chs) in enumerate(items) for c, ch in enumerate(chs)]
    out = [[0.0] * len(chs) for _, chs in items]
    head = model.get_output_embeddings()
    for s in range(0, len(pairs), batch):
        part = pairs[s:s + batch]
        seqs = [ctx + ch for _, _, ctx, ch in part]
        L = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, q in enumerate(seqs):
            ids[r, :len(q)] = torch.tensor(q)
            att[r, :len(q)] = 1
        h = _hidden(model, ids.to(device), att.to(device))
        for r, (k, c, ctx, ch) in enumerate(part):
            p = len(ctx)
            lp = head(h[r, p - 1:p - 1 + len(ch)]).float().log_softmax(-1)
            out[k][c] = float(lp[torch.arange(len(ch)), torch.tensor(ch, device=lp.device)].sum())
    return out


def mc_accuracy(model, items, answers, pad_id: int, batch: int = 32, device="cpu") -> float:
    was = model.training
    model.eval()
    scores = choice_logprobs(model, items, pad_id, batch, device)
    model.train(was)
    return 100.0 * sum(int(max(range(len(s)), key=s.__getitem__) == a) for s, a in zip(scores, answers)) / len(answers)


# -- benchmark loaders (validation splits only) --------------------------------------------------------

def load_mc(tok, name: str, n: int):
    """(items, answers) for ARC-Easy, SciQ or PIQA validation, first ``n`` examples, lm-eval-harness prompts."""
    from datasets import load_dataset

    enc = tok.encode
    items, answers = [], []
    if name == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        for r in ds.select(range(min(n, len(ds)))):
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            items.append((enc(f'Question: {r["question"]}\nAnswer:'), [enc(" " + t) for t in r["choices"]["text"]]))
            answers.append(labels.index(r["answerKey"]))
    elif name == "sciq":
        ds = load_dataset("allenai/sciq", split="validation")
        for r in ds.select(range(min(n, len(ds)))):
            ch = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
            items.append((enc(f'{r["support"].strip()}\nQuestion: {r["question"]}\nAnswer:'.lstrip()),
                          [enc(" " + t) for t in ch]))
            answers.append(3)
    elif name == "piqa":
        ds = load_dataset("baber/piqa", split="validation")
        for r in ds.select(range(min(n, len(ds)))):
            items.append((enc(f'Question: {r["goal"]}\nAnswer:'), [enc(" " + r["sol1"]), enc(" " + r["sol2"])]))
            answers.append(int(r["label"]))
    else:
        raise ValueError(name)
    return items, answers
