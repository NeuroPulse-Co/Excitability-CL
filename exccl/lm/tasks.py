"""Text classification as language modelling: encoding, training batches and verbalizer scoring.

A task is a prompt template plus one label word (verbalizer) per class. Training
uses the language-model loss on the label tokens only. Evaluation scores every
label word by its summed log-probability after the prompt and predicts the best one,
so accuracy never depends on free generation. The tokenizer needs ``encode(str) ->
list[int]`` and a ``pad_token_id`` (``eos_token_id`` is used when pad is None).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TaskSpec:
    name: str
    template: str            # must contain "{text}"; the label word follows the template
    labels: tuple[str, ...]  # verbalizers, index = class id; a leading space is added


@dataclass
class Encoded:
    prompts: list[list[int]]
    targets: list[list[int]]   # label-word tokens of the true class
    y: torch.Tensor            # class ids
    label_tokens: list[list[int]]


def _pad_id(tok) -> int:
    return tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id


def encode(tok, spec: TaskSpec, texts: list[str], ys: list[int], max_len: int = 256) -> Encoded:
    label_tokens = [tok.encode(" " + w) for w in spec.labels]
    longest = max(len(t) for t in label_tokens)
    head, tail = spec.template.split("{text}")
    h, t = tok.encode(head), tok.encode(tail)
    room = max_len - longest - len(h) - len(t)
    if room <= 0:
        raise ValueError("max_len too small for the template and labels")
    prompts = [h + tok.encode(x)[:room] + t for x in texts]
    return Encoded(prompts, [label_tokens[y] for y in ys], torch.tensor(ys), label_tokens)


def train_batch(enc: Encoded, idx, pad_id: int, device="cpu"):
    """(input_ids, attention_mask, lm_labels, token_mask) for examples ``idx`` (right padding).

    ``lm_labels`` is -100 except on label tokens; ``token_mask`` marks the positions whose
    next-token prediction is a label token (where the label is being produced).
    """
    seqs = [enc.prompts[i] + enc.targets[i] for i in idx]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    tok_mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for r, i in enumerate(idx):
        p, tg = enc.prompts[i], enc.targets[i]
        n = len(p) + len(tg)
        ids[r, :n] = torch.tensor(p + tg)
        att[r, :n] = 1
        lab[r, len(p):n] = torch.tensor(tg)
        tok_mask[r, len(p) - 1:n - 1] = True
    return ids.to(device), att.to(device), lab.to(device), tok_mask.to(device)


def _hidden(model, ids, att) -> torch.Tensor:
    """Final hidden states (batch, length, d). The vocabulary projection is applied only where needed,
    because full logits (batch x length x 50k) dominate memory for small models."""
    return model.base_model(input_ids=ids, attention_mask=att).last_hidden_state


def lm_loss(model, ids, att, lab) -> torch.Tensor:
    """Mean cross-entropy over label tokens (shifted, as in causal LM training)."""
    h = _hidden(model, ids, att)[:, :-1]
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = model.get_output_embeddings()(h[keep])
    return F.cross_entropy(logits.float(), tgt[keep])


@torch.no_grad()
def label_scores(model, enc: Encoded, idx, pad_id: int, device="cpu") -> torch.Tensor:
    """(len(idx), n_classes) summed log-probability of each label word after each prompt."""
    n_cls = len(enc.label_tokens)
    out = torch.empty(len(idx), n_cls)
    single = all(len(t) == 1 for t in enc.label_tokens)
    if single:  # one forward pass: next-token distribution at the last prompt position
        L = max(len(enc.prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        last = torch.empty(len(idx), dtype=torch.long)
        for r, i in enumerate(idx):
            p = enc.prompts[i]
            ids[r, :len(p)] = torch.tensor(p)
            att[r, :len(p)] = 1
            last[r] = len(p) - 1
        h = _hidden(model, ids.to(device), att.to(device))
        h_last = h[torch.arange(len(idx), device=h.device), last.to(h.device)]
        logp = model.get_output_embeddings()(h_last).float().log_softmax(-1)
        first = torch.tensor([t[0] for t in enc.label_tokens], device=logp.device)
        out[:] = logp[:, first].cpu()
        return out
    for c, lt in enumerate(enc.label_tokens):  # general case: one pass per class
        seqs = [enc.prompts[i] + lt for i in idx]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        h = _hidden(model, ids.to(device), att.to(device))
        head = model.get_output_embeddings()
        for r, i in enumerate(idx):
            p = len(enc.prompts[i])
            logp = head(h[r, p - 1:p - 1 + len(lt)]).float().log_softmax(-1)
            out[r, c] = float(sum(logp[k, lt[k]] for k in range(len(lt))))
    return out


@torch.no_grad()
def accuracy(model, enc: Encoded, pad_id: int, device="cpu", batch: int = 64) -> float:
    was = model.training
    model.eval()
    correct = 0
    for s in range(0, len(enc.prompts), batch):
        idx = list(range(s, min(s + batch, len(enc.prompts))))
        pred = label_scores(model, enc, idx, pad_id, device).argmax(1)
        correct += int((pred == enc.y[idx]).sum())
    model.train(was)
    return 100.0 * correct / len(enc.prompts)
