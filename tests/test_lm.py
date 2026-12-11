"""Tests for the x3 language-model tooling, on a tiny random GPT-NeoX (no downloads)."""
import pytest

transformers = pytest.importorskip("transformers")
import torch  # noqa: E402

from exccl.lm.neurons import MLPNeurons, mean_activations, mlp_layers, snapshot, weight_change  # noqa: E402
from exccl.lm.tasks import TaskSpec, accuracy, encode, label_scores, lm_loss, train_batch  # noqa: E402


class CharTok:
    """Character-level stand-in tokenizer: ids 1..95 for printable ASCII, 0 = pad/eos."""
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, s):
        return [min(max(ord(c) - 31, 1), 95) for c in s]


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.GPTNeoXConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                     intermediate_size=64, max_position_embeddings=128)
    return transformers.GPTNeoXForCausalLM(cfg).eval()


SPEC = TaskSpec("toy", "Text: {text}\nLabel:", ("a", "b", "c"))


def test_encode_and_train_batch_layout():
    tok = CharTok()
    enc = encode(tok, SPEC, ["xy", "hello world"], [2, 0], max_len=40)
    ids, att, lab, tm = train_batch(enc, [0, 1], tok.pad_token_id)
    for r in range(2):
        p, tg = enc.prompts[r], enc.targets[r]
        assert ids[r, len(p):len(p) + len(tg)].tolist() == tg
        assert (lab[r] != -100).sum() == len(tg)
        assert tm[r].sum() == len(tg) and tm[r, len(p) - 1]
        assert att[r].sum() == len(p) + len(tg)


def test_truncation_respects_max_len():
    tok = CharTok()
    enc = encode(tok, SPEC, ["z" * 500], [1], max_len=40)
    assert len(enc.prompts[0]) + len(enc.targets[0]) <= 40


def test_label_scores_single_token_fast_path_matches_general():
    tok = CharTok()
    m = tiny()
    enc = encode(tok, SPEC, ["one", "two longer text"], [0, 1], max_len=40)
    fast = label_scores(m, enc, [0, 1], tok.pad_token_id)
    spec2 = TaskSpec("toy2", SPEC.template, ("a", "b", "cc"))  # forces the general path
    enc2 = encode(tok, spec2, ["one", "two longer text"], [0, 1], max_len=40)
    slow = label_scores(m, enc2, [0, 1], tok.pad_token_id)
    assert torch.allclose(fast[:, :2], slow[:, :2], atol=1e-4)
    assert 0.0 <= accuracy(m, enc, tok.pad_token_id) <= 100.0


def test_training_on_labels_raises_accuracy():
    tok = CharTok()
    m = tiny().train()
    texts = ["aaa", "bbb", "ccc"] * 10
    ys = [0, 1, 2] * 10
    enc = encode(tok, SPEC, texts, ys, max_len=40)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(60):
        ids, att, lab, _ = train_batch(enc, list(range(30)), tok.pad_token_id)
        opt.zero_grad()
        lm_loss(m, ids, att, lab).backward()
        opt.step()
    assert accuracy(m, enc, tok.pad_token_id) == 100.0


def test_neuron_stats_match_manual_computation():
    tok = CharTok()
    m = tiny().train()
    enc = encode(tok, SPEC, ["one", "two"], [0, 2], max_len=40)
    ids, att, lab, tm = train_batch(enc, [0, 1], tok.pad_token_id)
    grabbed = {}
    mlp0 = mlp_layers(m)[0].dense_4h_to_h
    hk = mlp0.register_forward_pre_hook(lambda _m, a: (a[0].retain_grad(), grabbed.__setitem__("h", a[0])) and None)
    with MLPNeurons(m) as nr:
        nr.recording, nr.token_mask = True, tm
        lm_loss(m, ids, att, lab).backward()
        st = nr.stats()
    hk.remove()
    # The hook chain passes the same tensor object through (no lesion), so grabbed h is the recorded one.
    h, g = grabbed["h"].detach(), grabbed["h"].grad
    sel_h, sel_g = h[tm], g[tm]
    assert torch.allclose(st["act"][0], sel_h.abs().mean(0), atol=1e-6)
    assert torch.allclose(st["taylor"][0], (sel_h * sel_g).abs().mean(0), atol=1e-6)
    assert torch.allclose(st["use"][0], (sel_h > 0).float().mean(0) * sel_g.abs().mean(0), atol=1e-6)
    assert torch.allclose(st["sq"][0], (sel_h ** 2).mean(0), atol=1e-6)
    assert torch.allclose(st["mean"][0], sel_h.mean(0), atol=1e-6)


def test_lesion_zero_and_mean_ablation():
    tok = CharTok()
    m = tiny()
    enc = encode(tok, SPEC, ["one", "two"], [0, 2], max_len=40)
    ids, att, _, tm = train_batch(enc, [0, 1], tok.pad_token_id)
    seen = {}
    mlp1 = mlp_layers(m)[1].dense_4h_to_h
    with MLPNeurons(m) as nr:  # installed first, so the probe below sees the lesioned input
        hk = mlp1.register_forward_pre_hook(lambda _m, a: seen.__setitem__("h", a[0].detach()))
        nr.lesion(torch.tensor([64 + 3, 64 + 10]))          # layer 1, neurons 3 and 10
        m(input_ids=ids, attention_mask=att)
        assert (seen["h"][..., 3] == 0).all() and (seen["h"][..., 10] == 0).all()
        means = mean_activations(m, nr, [(ids, att, tm)])
        nr.set_means(means)
        m(input_ids=ids, attention_mask=att)
        assert torch.allclose(seen["h"][..., 3], torch.full_like(seen["h"][..., 3], float(means[1, 3])))
        nr.lesion(None)
        m(input_ids=ids, attention_mask=att)
        assert not (seen["h"][..., 3] == float(means[1, 3])).all()
        hk.remove()


def test_weight_change_per_neuron():
    m = tiny()
    before = snapshot(m)
    with torch.no_grad():
        mlp_layers(m)[0].dense_h_to_4h.weight[5].add_(1.0)   # incoming row of neuron 5, layer 0
        mlp_layers(m)[1].dense_4h_to_h.weight[:, 7].add_(2.0)  # outgoing column of neuron 7, layer 1
    wc = weight_change(before, m)
    assert wc["w_in"][0, 5] > 0 and wc["w_in"][0].clone().index_fill_(0, torch.tensor([5]), 0).abs().max() == 0
    assert torch.isclose(wc["w_out"][1, 7], torch.tensor(2.0 * 32 ** 0.5))


def test_balanced_split_disjoint_and_balanced():
    from exccl.lm.data import ORDERS, TASKS, balanced_split

    labels = [i % 3 for i in range(300)]
    tr, va = balanced_split(labels, 3, n_train=10, n_val_per_class=5, seed=1)
    assert not set(tr) & set(va)
    assert sorted(labels[i] for i in tr) == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert sorted(labels[i] for i in va) == [0] * 5 + [1] * 5 + [2] * 5
    assert balanced_split(labels, 3, 10, 5, seed=1) == (tr, va)  # deterministic
    with pytest.raises(ValueError):
        balanced_split(labels, 3, n_train=300, n_val_per_class=5, seed=0)
    assert all(set(o) <= set(TASKS) for o in ORDERS.values())


def test_partial_vocab_projection_matches_full_logits():
    """lm_loss and label_scores project only the needed positions; check against full logits."""
    tok, model = CharTok(), tiny(3)
    spec = TaskSpec("toy2", "T: {text}\nL:", ("ab", "c", "dd"))  # multi-token labels: general path
    enc = encode(tok, spec, ["xy", "hello", "q"], [0, 2, 1], max_len=40)
    ids, att, lab, _ = train_batch(enc, [0, 1, 2], tok.pad_token_id)
    full = model(input_ids=ids, attention_mask=att).logits
    ref = torch.nn.functional.cross_entropy(full[:, :-1].reshape(-1, full.shape[-1]), lab[:, 1:].reshape(-1),
                                            ignore_index=-100)
    assert torch.allclose(lm_loss(model, ids, att, lab), ref, atol=1e-5)
    s = label_scores(model, enc, [0, 1, 2], tok.pad_token_id)
    for c, lt in enumerate(enc.label_tokens):
        for r in range(3):
            seq = enc.prompts[r] + lt
            lp = model(input_ids=torch.tensor([seq])).logits[0].log_softmax(-1)
            p = len(enc.prompts[r])
            assert abs(float(s[r, c]) - sum(float(lp[p - 1 + k, lt[k]]) for k in range(len(lt)))) < 1e-4


def test_evals_choice_logprobs_and_chunking():
    from exccl.lm.evals import choice_logprobs, chunk_tokens, lm_eval_loss

    tok, model = CharTok(), tiny(5)
    blocks = chunk_tokens(tok, ["abcdefgh", "ijklmnop"], block=5, max_tokens=100)
    assert all(len(b) == 5 for b in blocks) and len(blocks) == 3  # 18 tokens (2 EOS) -> 3 full blocks
    assert lm_eval_loss(model, blocks, batch=2) > 0
    items = [(tok.encode("Q: x\nA:"), [tok.encode(" ab"), tok.encode(" c")])]
    s = choice_logprobs(model, items, tok.pad_token_id)
    for c, ch in enumerate(items[0][1]):
        seq = items[0][0] + ch
        lp = model(input_ids=torch.tensor([seq])).logits[0].log_softmax(-1)
        p = len(items[0][0])
        assert abs(s[0][c] - sum(float(lp[p - 1 + k, ch[k]]) for k in range(len(ch)))) < 1e-4


def test_x4_maps_selection_and_verdict():
    import importlib.util
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("x4m", root / "experiments/x4_maps.py")
    x4m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(x4m)
    spec2 = importlib.util.spec_from_file_location("x4a", root / "experiments/x4_analyse.py")
    x4a = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(x4a)

    score = torch.tensor([[0.1, 0.9, 0.5, 0.2], [0.7, 0.1, 0.8, 0.3]])
    assert sorted(x4m.top_per_layer(score, 2).tolist()) == [1, 2, 4, 6]
    g = torch.Generator().manual_seed(0)
    r = x4m.random_per_layer(2, 4, 2, g)
    assert len(r) == 4 and len(set(r.tolist())) == 4 and all((r[:2] < 4).tolist()) and all((r[2:] >= 4).tolist())

    model = tiny(7)
    with MLPNeurons(model) as nr:
        blocks = [[5, 6, 7, 8, 9, 10]] * 4
        maps = x4m.compute_maps(model, nr, blocks, batch=2, device="cpu")
    assert set(maps) == {"use", "taylor", "activation", "fisher", "mean"}
    assert all(v.shape == (2, 64) for v in maps.values())
    assert all(float(maps[k].min()) >= 0 for k in ("use", "taylor", "activation", "fisher"))
    assert not any(p.requires_grad for p in model.parameters())

    # verdict rules cover all 8 outcomes
    outs = {(l1, l2, l3): x4a.verdict(l1, l2, l3)["verdict"] for l1 in (0, 1) for l2 in (0, 1) for l3 in (0, 1)}
    assert outs[(1, 1, 1)] == "GO" and outs[(1, 0, 1)] == "NARROW"
    assert all(v == "NO-GO" for k, v in outs.items() if not (k[0] and k[2]))
    rows = [{"seed": 0, "score": sc, "k": 2.0, "damage": d} for sc, d in
            [("use", 0.9), ("taylor", 0.95), ("activation", 0.2), ("fisher", 0.5)]]
    rows += [{"seed": 0, "score": "random", "k": 2.0, "damage": 0.1 + 0.01 * i} for i in range(10)]
    res = x4a.check(rows, {0: {"use": score}, 1: {"use": score * 2}})
    assert res["L1"] and res["L2"] and res["L3"] and res["verdict"] == "GO"
    assert abs(res["spearman_use"]["0-1"] - 1.0) < 1e-9


def _load(name):
    import importlib.util
    import pathlib

    p = pathlib.Path(__file__).resolve().parents[1] / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_x3_maps_change_and_probe():
    x3 = _load("x3_maps")
    tok, model = CharTok(), tiny(11).train()
    enc = encode(tok, SPEC, ["one", "two", "three", "four"], [0, 1, 2, 0], max_len=40)
    req_before = {n: p.requires_grad for n, p in model.named_parameters()}
    with MLPNeurons(model) as nr:
        m = x3.task_maps(model, nr, enc, tok.pad_token_id, batch=2, device="cpu")
    assert set(m) == {"activation", "taylor", "use", "fisher", "mean"}
    assert all(v.shape == (2, 64) for v in m.values())
    assert {n: p.requires_grad for n, p in model.named_parameters()} == req_before  # restored
    assert model.training  # restored
    before = snapshot(model)
    assert float(x3.neuron_change(before, model).abs().max()) == 0.0
    with torch.no_grad():
        mlp_layers(model)[1].dense_4h_to_h.weight[:, 5] += 1.0
    ch = x3.neuron_change(before, model)
    assert ch[1, 5] > 0 and float(ch.sum() - ch[1, 5]) == 0.0
    feats = x3.features(model, enc, tok.pad_token_id, "cpu")
    assert feats.shape == (4, 32)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 5, generator=g)
    y = (x[:, 0] > 0).long()
    assert x3.probe_accuracy(x[:150], y[:150], x[150:], y[150:], 2) > 90


def test_x3_recovery_restores_model_and_layer_features():
    import random as pyrandom

    x3 = _load("x3_maps")
    tok, model = CharTok(), tiny(12)
    texts, ys = ["aaa", "bbb", "ccc"] * 6, [0, 1, 2] * 6
    tr = encode(tok, SPEC, texts, ys, max_len=40)
    va = encode(tok, SPEC, texts[:6], ys[:6], max_len=40)
    for n, p in model.named_parameters():
        if "embed_in" in n:
            p.requires_grad_(False)
    req = {n: p.requires_grad for n, p in model.named_parameters()}
    before = {k: v.clone() for k, v in model.state_dict().items()}
    acc0 = accuracy(model, va, tok.pad_token_id)
    pyrandom.seed(5)
    torch.manual_seed(5)
    r_py, r_t = pyrandom.random(), torch.rand(1)
    pyrandom.seed(5)
    torch.manual_seed(5)
    trained = {}
    restore = model.load_state_dict

    def spy(sd, *args, **kw):  # called once, at the restore: record whether the fine-tune moved the weights
        trained["moved"] = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        return restore(sd, *args, **kw)

    model.load_state_dict = spy
    got = x3.recover(model, tr, va, tok.pad_token_id, "cpu", n=18, lr=1e-2, batch=2, seed=0)
    model.load_state_dict = restore
    assert pyrandom.random() == r_py and torch.equal(torch.rand(1), r_t)  # global RNGs untouched
    assert trained["moved"] and 0.0 <= got <= 100.0  # the brief fine-tune changed the weights
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # restored exactly
    assert {n: p.requires_grad for n, p in model.named_parameters()} == req
    assert not model.training and not getattr(model, "is_gradient_checkpointing", False)
    assert accuracy(model, va, tok.pad_token_id) == acc0
    lf = x3.layer_features(model, tr, tok.pad_token_id, "cpu", batch=4)
    assert lf.shape == (3, 18, 32)  # embeddings + 2 layers
    assert torch.allclose(lf[-1], x3.features(model, tr, tok.pad_token_id, "cpu"), atol=1e-5)


def test_x3_analysis_recovery_split():
    xa = _load("x3_analyse")
    order = ("a", "b", "c")
    st = [f"after_{k + 1}_{n}" for k, n in enumerate(order)]
    acc = {st[0]: {"a": 90, "b": 0, "c": 0}, st[1]: {"a": 60, "b": 90, "c": 0}, st[2]: {"a": 50, "b": 70, "c": 90}}
    rec = {"before": {"a": 40, "b": 40, "c": 40}, st[1]: {"a": 85}, st[2]: {"a": 80, "b": 88}}
    pl = {s: {t: [10.0, 20.0, 30.0] for t in order} for s in st}
    pl[st[2]]["a"] = [10.0, 25.0, 5.0]
    maps = {t: {sc: torch.rand(2, 10) for sc in xa.SCORES} for t in order[:2]}
    change = {f"{t}->{s}": torch.rand(2, 10) for i, t in enumerate(order) for s in order[i + 1:]}
    run = {"order": order, "acc": acc, "probe": acc, "maps": maps, "change": change, "tag": "r0",
           "recovery": rec, "probe_layers": pl}
    rows = {(r["t"], r["s"]): r for r in xa.pair_table([run], "activation")}
    r = rows[("a", "c")]
    assert r["F"] == 40 and r["F_recov"] == 30 and r["F_resid"] == 10 and r["rec_adv"] == 40
    assert r["F_probe_best"] == 5.0
    assert rows[("b", "c")]["F_recov"] == 18 and rows[("b", "c")]["F_resid"] == 2


def test_x3_analysis_rules():
    xa = _load("x3_analyse")
    outs = {(m, p1, p2): xa.verdict(m, p1, p2)["verdict"] for m in (0, 1) for p1 in (0, 1) for p2 in (0, 1)}
    assert outs[(1, 1, 1)] == "GO" and outs[(1, 1, 0)] == "NARROW" and outs[(1, 0, 1)] == "NARROW"
    assert all(v == "NO-GO" for k, v in outs.items() if not k[0] or not (k[1] or k[2]))
    cases = [{"activation": 10, "taylor": 5, "use": 1, "fisher": 10, "random": [1, 1]}] * 3
    primary, summ = xa.choose_primary(cases)
    assert primary in ("activation", "fisher") and summ["use"]["valid"] == 0
    # synthetic runs where forgetting equals change on the mapped neurons only
    order = ("a", "b", "c", "d")
    runs = []
    for u in range(4):
        g = torch.Generator().manual_seed(u)
        imp = {t: torch.zeros(2, 50) for t in order[:3]}
        for i, t in enumerate(order[:3]):
            imp[t][0, i * 10:(i + 1) * 10] = 1.0
        change, acc = {}, {}
        stages = [f"after_{k + 1}_{n}" for k, n in enumerate(order)]
        hit = {}
        for i, t in enumerate(order[:3]):
            for j in range(i + 1, 4):
                d = torch.rand(2, 50, generator=g)
                change[f"{t}->{order[j]}"] = d
                hit[(t, order[j])] = float((imp[t] * d).sum() / imp[t].sum())
        for j, s in enumerate(stages):
            acc[s] = {t: (90.0 - 50 * hit[(t, order[j])] if (t, order[j]) in hit else 90.0) for t in order}
        maps = {t: {sc: imp[t] + 0.01 for sc in xa.SCORES} for t in order[:3]}
        lesions = {t: {"activation": 9, "taylor": 9, "use": 9, "fisher": 9, "random": [1] * 10} for t in order[:3]}
        runs.append({"order": order, "acc": acc, "probe": acc, "maps": maps, "change": change,
                     "lesions": lesions, "tag": f"r{u}"})
    res, rows = xa.analyse(runs, n_boot=200)
    assert len(rows) == 24 and res["M"]
    assert res["P1_detail"]["rho_x"] > 0.9 and res["P2"]
