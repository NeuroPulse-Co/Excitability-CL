"""MLP-neuron access for GPT-NeoX models (Pythia): capture, measure and lesion.

A "neuron" is one channel of an MLP's hidden layer: the input of ``mlp.dense_4h_to_h``
(after the activation). :class:`MLPNeurons` installs one forward pre-hook per layer
that can

* record per-neuron statistics while gradients flow (activation magnitude, firing
  rate, |dL/dh|, Taylor |h * dL/dh|, and x1's use-trace inflow rate * |dL/dh|);
* lesion neurons by mean-ablation: h_j <- mean_j (a per-neuron mean measured on
  reference data), or by zeroing when no mean is set.

Statistics are averaged over the positions selected by ``token_mask`` (for example,
answer tokens only); without a mask every position counts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

MEASURES = ("act", "rate", "grad", "taylor", "sq", "mean", "use")


def mlp_layers(model: nn.Module) -> list[nn.Module]:
    """The MLP blocks of a GPT-NeoX model (``model.gpt_neox.layers[i].mlp``)."""
    base = getattr(model, "gpt_neox", model)
    return [layer.mlp for layer in base.layers]


@dataclass
class _Acc:
    sums: dict = field(default_factory=dict)
    count: float = 0.0  # number of counted positions (or steps, for "use")


class MLPNeurons:
    """Per-layer hooks on the MLP hidden layer. Use as a context manager or call remove()."""

    def __init__(self, model: nn.Module):
        self.layers = mlp_layers(model)
        self.width = self.layers[0].dense_4h_to_h.in_features
        self.n = len(self.layers)
        dev = next(model.parameters()).device
        self.masks = [torch.ones(self.width, device=dev) for _ in self.layers]   # 1 keep, 0 lesion
        self.means: list[torch.Tensor | None] = [None] * self.n
        self.recording = False
        self.token_mask: torch.Tensor | None = None   # (B, T) bool, set by the caller per batch
        self._acc = [_Acc() for _ in self.layers]
        self._use = [torch.zeros(self.width, device=dev) for _ in self.layers]
        self._handles = [l.dense_4h_to_h.register_forward_pre_hook(self._make_hook(i))
                         for i, l in enumerate(self.layers)]

    # -- hooks ---------------------------------------------------------------------------------------
    def _make_hook(self, i: int):
        def hook(_mod, args):
            h = args[0]
            m = self.masks[i]
            if bool((m < 1).any()):
                fill = self.means[i] if self.means[i] is not None else torch.zeros_like(m)
                h = h * m + fill.to(h.dtype) * (1 - m)
            if self.recording and h.requires_grad:
                hd = h.detach()
                h.register_hook(lambda g, i=i, hd=hd: self._record(i, hd, g.detach()))
            return (h,) + tuple(args[1:])
        return hook

    def _select(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, W) -> (N, W) over the selected positions."""
        if self.token_mask is None:
            return x.reshape(-1, x.shape[-1])
        return x[self.token_mask.to(x.device)]

    def _record(self, i: int, h: torch.Tensor, g: torch.Tensor) -> None:
        hs, gs = self._select(h).float(), self._select(g).float()
        if hs.shape[0] == 0:
            return
        acc = self._acc[i]
        vals = {"act": hs.abs().sum(0), "rate": (hs > 0).float().sum(0), "grad": gs.abs().sum(0),
                "taylor": (hs * gs).abs().sum(0), "sq": (hs * hs).sum(0), "mean": hs.sum(0)}
        for k, v in vals.items():
            acc.sums[k] = acc.sums.get(k, 0) + v
        acc.count += hs.shape[0]
        # x1's use-trace inflow for this step: firing rate x mean |dL/dh| (per step, not per position)
        self._use[i] += (hs > 0).float().mean(0) * gs.abs().mean(0)

    # -- public API ----------------------------------------------------------------------------------
    def reset_stats(self) -> None:
        self._acc = [_Acc() for _ in self.layers]
        for u in self._use:
            u.zero_()

    def stats(self) -> dict[str, torch.Tensor]:
        """Per-measure (n_layers, width) tensors averaged over counted positions; "use" is summed.

        "sq" is the mean squared activation and "mean" the signed mean activation (the mean-ablation target).
        """
        out = {}
        for k in ("act", "rate", "grad", "taylor", "sq", "mean"):
            rows = []
            for acc in self._acc:
                c = max(acc.count, 1.0)
                rows.append(acc.sums[k] / c if k in acc.sums else torch.zeros(self.width))
            out[k] = torch.stack([r.cpu() for r in rows])
        out["use"] = torch.stack([u.cpu() for u in self._use])
        return out

    @torch.no_grad()
    def set_means(self, means: torch.Tensor | None) -> None:
        """Mean-ablation targets, shape (n_layers, width); None -> ablate to zero."""
        for i in range(self.n):
            self.means[i] = None if means is None else means[i].to(self.masks[i].device)

    @torch.no_grad()
    def lesion(self, flat_idx: torch.Tensor | None) -> None:
        """Silence neurons given as indices into all neurons pooled (layer-major); None restores all."""
        for i, m in enumerate(self.masks):
            m.fill_(1.0)
            if flat_idx is not None:
                lo = i * self.width
                local = flat_idx[(flat_idx >= lo) & (flat_idx < lo + self.width)] - lo
                m[local.to(m.device)] = 0.0

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


@torch.no_grad()
def mean_activations(model: nn.Module, neurons: MLPNeurons, batches) -> torch.Tensor:
    """Per-neuron mean hidden activation over the selected positions of ``batches``.

    ``batches`` yields (input_ids, attention_mask, token_mask). Returns (n_layers, width).
    """
    sums = [torch.zeros(neurons.width) for _ in neurons.layers]
    count = [0.0]
    grabbed: dict[int, torch.Tensor] = {}
    hs = [l.dense_4h_to_h.register_forward_pre_hook(
        lambda _m, a, i=i: grabbed.__setitem__(i, a[0].detach())) for i, l in enumerate(neurons.layers)]
    try:
        for ids, att, tok in batches:
            neurons.token_mask = tok
            model(input_ids=ids, attention_mask=att)
            for i in range(neurons.n):
                sel = neurons._select(grabbed[i]).float().cpu()
                sums[i] += sel.sum(0)
            count[0] += float(tok.sum()) if tok is not None else grabbed[0].shape[0] * grabbed[0].shape[1]
    finally:
        for h in hs:
            h.remove()
        neurons.token_mask = None
    return torch.stack(sums) / max(count[0], 1.0)


@torch.no_grad()
def weight_change(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, torch.Tensor]:
    """Per-neuron L2 change of incoming (dense_h_to_4h row + bias) and outgoing (dense_4h_to_h column) weights.

    ``before`` is a ``{name: tensor}`` snapshot from :func:`snapshot`. Returns (n_layers, width) tensors.
    """
    now = snapshot(model)
    inc, out = [], []
    for i, _ in enumerate(mlp_layers(model)):
        p = f"{i}."
        dw_in = now[p + "in_w"] - before[p + "in_w"]
        db_in = now[p + "in_b"] - before[p + "in_b"]
        dw_out = now[p + "out_w"] - before[p + "out_w"]
        inc.append(torch.sqrt((dw_in ** 2).sum(1) + db_in ** 2))
        out.append(torch.sqrt((dw_out ** 2).sum(0)))
    return {"w_in": torch.stack(inc), "w_out": torch.stack(out)}


@torch.no_grad()
def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy of every MLP's neuron weights (for :func:`weight_change`)."""
    snap = {}
    for i, mlp in enumerate(mlp_layers(model)):
        snap[f"{i}.in_w"] = mlp.dense_h_to_4h.weight.detach().float().cpu().clone()
        snap[f"{i}.in_b"] = mlp.dense_h_to_4h.bias.detach().float().cpu().clone()
        snap[f"{i}.out_w"] = mlp.dense_4h_to_h.weight.detach().float().cpu().clone()
    return snap
