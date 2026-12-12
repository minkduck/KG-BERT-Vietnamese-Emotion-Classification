"""Training / evaluation of one run spec (one system x dataset x backbone x seed x setting)."""
import copy, gc, json, math, os, time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from . import data as D
from . import metrics as MT
from .common import BACKBONES, DATASETS, RESULTS, TMP, CACHE, find_resources, find_result, log, run_id, save_json, set_seed, load_json
from .models import Encoder, build, fz_eval, Fuzzy
from .onto import ABox, build_tbox, norm_text, export_revised_abox, tbox_path

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_CACHE = {}


# ----------------------------------------------------------------------------- data preparation
def dataset_ctx(name, labels, tb_raw, spec):
    dl = tb_raw["dataset_labels"]
    if name in ("uit-vsmec", "uit-vsfc"):
        formulas = dict(dl[name]["formulas"])
        if name == "uit-vsmec" and spec.get("other_mode") == "neutral":
            formulas["Other"] = dl[name]["other_as_neutral"]
        return {"task": "single", "labels": labels, "formulas": formulas, "valence": dl[name]["valence"]}
    if name == "crowd-envent":
        return {"task": "single", "labels": labels, "formulas": {e: ["E", e] for e in labels},
                "valence": {e: tb_raw["valence_of"][e] for e in labels}}
    inv = {l: e for e, ls in tb_raw["goemotions_ekman"].items() for l in ls}
    return {"task": "multi", "labels": labels, "ekman_index": [inv[l] for l in labels],
            "valence": {l: tb_raw["valence_of"][inv[l]] for l in labels}}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def features(split_df, name, ctx, abox, res, spec, K, split):
    """Per-split arrays shared by all systems."""
    texts = split_df["text"].astype(str).tolist()
    f = {"text": texts}
    if ctx["task"] == "single":
        lab = {l: i for i, l in enumerate(ctx["labels"])}
        f["y"] = np.array([lab.get(l, -100) for l in split_df["label"]], dtype=np.int64)
    else:
        lab = {l: i for i, l in enumerate(ctx["labels"])}
        Y = np.zeros((len(texts), len(lab)), dtype=np.float32)
        for i, ls in enumerate(split_df["labels"]):
            for l in ls:
                if l in lab:
                    Y[i, lab[l]] = 1
        f["y"] = Y
    lang = DATASETS[name]["lang"]
    if abox is not None and lang == "vi":
        key = ("match", name, split, len(texts), hash(tuple(texts[:50])), abox.raw.get("_tag", ""), id(abox))
        ms = _cached(key, lambda: [abox.match(t) for t in texts])
        f["tokens"] = [m[0] for m in ms]
        f["matches"] = [m[1] for m in ms]
        W = [abox.kappa_weak_labels(m[1]) for m in ms]
        f["cw"] = np.stack([w[0] for w in W]); f["cwm"] = np.stack([w[1] for w in W])
        f["flat"] = np.stack([abox.flat_vector(m[1]) for m in ms])
    else:
        f["tokens"] = [norm_text(t).split() for t in texts]
        f["matches"] = [[] for _ in texts]
        f["cw"] = np.zeros((len(texts), K), np.float32); f["cwm"] = np.zeros((len(texts), K), np.float32)
        f["flat"] = np.zeros((len(texts), 7), np.float32)
    f["cg"] = np.zeros((len(texts), K), np.float32); f["cgm"] = np.zeros((len(texts), K), np.float32)
    if name == "crowd-envent":
        f["cg"], f["cgm"] = D.gold_concepts_from_crowd(split_df, abox_concepts(res))
    if name == "uit-vsmec" and "row_index" in split_df:
        src = (spec or {}).get("vn_concepts", D.DEFAULT_VN_CONCEPTS)
        g, prov = _cached(("vnconcepts", src), lambda: D.load_vn_concepts(res, src))
        ctx["concept_supervision"] = prov  # provenance recorded in every result file (not in f: f holds per-item arrays)
        if g is not None:
            gs = g[g["split"] == split].set_index("row_index")
            for i, ri in enumerate(split_df["row_index"]):
                if ri in gs.index:
                    for k, c in enumerate(abox_concepts(res)):
                        v = gs.loc[ri, c] if c in gs.columns else np.nan
                        if pd.notna(v):
                            f["cg"][i, k] = float(v); f["cgm"][i, k] = 1
    # valence targets for the constraint baselines
    vmap = ctx["valence"]
    vt = np.zeros((len(texts), 2), np.float32); vm = np.zeros((len(texts), 2), np.float32)
    if ctx["task"] == "single":
        for i, l in enumerate(split_df["label"]):
            v = vmap.get(l, None) if l in vmap else None
            if v in ("Pos", "Neg", "none"):
                vt[i] = [v == "Pos", v == "Neg"]; vm[i] = 1
    else:
        for i, ls in enumerate(split_df["labels"]):
            vs = [vmap.get(l) for l in ls]
            if any(v is not None for v in vs):
                vt[i] = [any(v == "Pos" for v in vs), any(v == "Neg" for v in vs)]; vm[i] = 1
    f["vt"], f["vm"] = vt, vm
    return f


def abox_concepts(res):
    return _cached(("concepts", res), lambda: load_json(os.path.join(res, "tbox", "tbox.json"))["concepts"])


def add_model_text(f, backbone):
    if BACKBONES[backbone]["segment"]:
        seg = _cached(("segmenter",), D.Segmenter)
        f["mtext"] = seg(f["text"])
    else:
        f["mtext"] = f["text"]


def add_acs(fs, res):
    """CB-LLM-style concept activation scores from a multilingual sentence encoder."""
    from sentence_transformers import SentenceTransformer
    concepts = load_json(os.path.join(res, "concepts", "cbllm_concepts_vi.json"))["concepts"]
    st = _cached(("st",), lambda: SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", device=DEV))
    ce = st.encode(concepts, normalize_embeddings=True, batch_size=64)
    sims = {sp: st.encode(f["text"], normalize_embeddings=True, batch_size=128) @ ce.T for sp, f in fs.items()}
    mu, sd = sims["train"].mean(0), sims["train"].std(0) + 1e-6
    for sp, f in fs.items():
        f["acs"] = ((sims[sp] - mu) / sd).astype(np.float32)
    return len(concepts)


# ----------------------------------------------------------------------------- batching
def make_batch(f, idx, tok, max_len, K, Kc):
    texts = [f["mtext"][i] for i in idx]
    enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    b = {"ids": enc["input_ids"], "mask": enc["attention_mask"]}
    y = f["y"][idx]
    b["y"] = torch.tensor(y)
    for k in ("cw", "cwm", "cg", "cgm", "vt", "vm", "flat"):
        b[k] = torch.tensor(f[k][idx])
    if "legacy" in f:
        b["legacy"] = torch.tensor(f["legacy"][idx])
    if "acs" in f:
        b["acs"] = torch.tensor(f["acs"][idx])
    M = max([len(f["matches"][i]) for i in idx] + [1])
    mj = np.zeros((len(idx), M), np.int64); mn = np.zeros((len(idx), M), bool)
    mq = -np.ones((len(idx), M), np.int64); mv = np.zeros((len(idx), M), bool)
    for r, i in enumerate(idx):
        for c, (j, neg, q, s, e) in enumerate(f["matches"][i]):
            mj[r, c], mn[r, c], mq[r, c], mv[r, c] = j, neg, q, True
    b.update(mj=torch.tensor(mj), mneg=torch.tensor(mn), mq=torch.tensor(mq), mvalid=torch.tensor(mv))
    return {k: v.to(DEV) for k, v in b.items()}


@torch.no_grad()
def predict(model, f, tok, max_len, K, Kc, bs=64, want_h=False):
    model.eval()
    order = np.argsort([len(t) for t in f["mtext"]])
    P, C, H = [None] * len(order), [None] * len(order), [None] * len(order)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        b = make_batch(f, idx, tok, max_len, K, Kc)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            out = model(b)
        p = model.probs(out["logits"]).float().cpu().numpy()
        for r, i in enumerate(idx):
            P[i] = p[r]
            if "c" in out:
                C[i] = out["c"][r].float().cpu().numpy()
            if want_h:
                H[i] = out["h"][r].float().cpu().numpy()
    P = np.stack(P)
    C = np.stack(C) if C[0] is not None else None
    H = np.stack(H) if want_h else None
    return P, C, H


# ----------------------------------------------------------------------------- logical evaluation
def truths(p, c, tb, ctx):
    """Per-example truth degrees of all axioms of the REAL TBox under product semantics (Eq. 19)."""
    fz = Fuzzy("product")
    p, c = torch.tensor(p, dtype=torch.float32), torch.tensor(c, dtype=torch.float32)
    E = {e: fz_eval(f, c, tb.cidx, fz) for e, f in tb.defs.items()}
    if ctx["task"] == "multi":
        s = torch.stack([E[e] for e in ctx["ekman_index"]], -1)
    else:
        s = torch.stack([fz_eval(ctx["formulas"][l], c, tb.cidx, fz, E) for l in ctx["labels"]], -1)
    T = [fz.IMP(p, s)]
    for a, b in tb.subs:
        T.append(fz.IMP(c[:, tb.cidx[a]], c[:, tb.cidx[b]]).unsqueeze(-1))
    for a, b in tb.disj:
        T.append(fz.DISJ(c[:, tb.cidx[a]], c[:, tb.cidx[b]]).unsqueeze(-1))
    return torch.cat(T, -1).numpy(), s.numpy()


def cvr(p, c, tb, ctx):
    T, _ = truths(p, c, tb, ctx)
    return 100.0 * float((T.min(1) < 0.5).mean())


def hard(p, ctx):
    """Predicted labels as 0/1 (argmax, or >= 0.5 for multi-label). With soft p the Goguen implication p -> s holds
    whenever s >= p/2, so an unconfident model looks consistent; the hard version asks whether the PREDICTED label's
    definition is satisfied (s >= 0.5)."""
    p = np.asarray(p, dtype=np.float32)
    if ctx["task"] == "single":
        h = np.zeros_like(p); h[np.arange(len(p)), p.argmax(1)] = 1
        return h
    return (p >= 0.5).astype(np.float32)


def probe_concepts(H_train, CW_train, CWM_train, H_test):
    """Linear probe: P(lexical evidence for concept k | sentence representation). Absence of evidence counts as 0."""
    from sklearn.linear_model import LogisticRegression
    K = CW_train.shape[1]
    out = np.zeros((len(H_test), K), np.float32)
    for k in range(K):
        yk = ((CWM_train[:, k] > 0) & (CW_train[:, k] >= 0.5)).astype(int)
        if yk.sum() < 10 or (1 - yk).sum() < 10:
            out[:, k] = float(yk.mean())
            continue
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(H_train, yk)
        out[:, k] = clf.predict_proba(H_test)[:, 1]
    return out


@torch.no_grad()
def intervention_fidelity(model, f, tok, max_len, K, Kc, tb, ctx, bs=64):
    if not hasattr(model, "head_from_c") or ctx["task"] != "single":
        return None, 0
    model.eval()
    fz = Fuzzy("product")
    agree = total = 0
    for s in range(0, len(f["mtext"]), bs):
        idx = np.arange(s, min(s + bs, len(f["mtext"])))
        b = make_batch(f, idx, tok, max_len, K, Kc)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            out = model(b)
        c = out["c"].float()
        p = model.probs(model.head_from_c(c, out))
        yhat = p.argmax(-1)
        E0 = {e: fz_eval(fm, c, tb.cidx, fz) for e, fm in tb.defs.items()}
        s0 = torch.stack([fz_eval(ctx["formulas"][l], c, tb.cidx, fz, E0) for l in ctx["labels"]], -1)
        for k in range(K):
            on = c[:, k] > 0.5
            if not on.any():
                continue
            c2 = c.clone(); c2[:, k] = 0
            p2 = model.probs(model.head_from_c(c2, out))
            E2 = {e: fz_eval(fm, c2, tb.cidx, fz) for e, fm in tb.defs.items()}
            s2 = torch.stack([fz_eval(ctx["formulas"][l], c2, tb.cidx, fz, E2) for l in ctx["labels"]], -1)
            ar = torch.arange(len(idx), device=c.device)
            dp = p[ar, yhat] - p2[ar, yhat]
            ds = s0[ar, yhat] - s2[ar, yhat]
            sel = on & (ds.abs() > 1e-6)
            agree += int(((torch.sign(dp) == torch.sign(ds)) & sel).sum())
            total += int(sel.sum())
    return (100.0 * agree / total if total else None), total


def eraser(model, f, tok, max_len, K, Kc, backbone, refeat, bs=64):
    """ERASER comprehensiveness / sufficiency with matched-evocation tokens as rationales."""
    rows = [i for i, m in enumerate(f["matches"]) if m]
    if not rows:
        return None, None
    full, minus, only = [], [], []
    for i in rows:
        toks = f["tokens"][i]
        keep = np.ones(len(toks), bool)
        for (_, _, _, s, e) in f["matches"][i]:
            keep[s:e] = False
        full.append(" ".join(toks))
        minus.append(" ".join(t for t, k in zip(toks, keep) if k) or ".")
        only.append(" ".join(t for t, k in zip(toks, keep) if not k))
    def probs_of(texts):
        g = {k: (v[rows] if isinstance(v, np.ndarray) else [v[i] for i in rows]) for k, v in f.items() if k not in ("mtext", "text")}
        g["text"] = texts
        refeat(g)
        add_model_text(g, backbone)
        P, _, _ = predict(model, g, tok, max_len, K, Kc, bs)
        return P
    P0, P1, P2 = probs_of(full), probs_of(minus), probs_of(only)
    yh = P0.argmax(1)
    ar = np.arange(len(rows))
    return float(np.mean(P0[ar, yh] - P1[ar, yh])), float(np.mean(P0[ar, yh] - P2[ar, yh]))


# ----------------------------------------------------------------------------- main entry
def load_split_frames(name, res, tb_raw, tbox_file=None):
    def load():
        sp, labels = D.load(name, res, tb_raw)
        for k, df in sp.items():
            df = df.reset_index(drop=True)
            df["row_index"] = np.arange(len(df))
            sp[k] = df
        return sp, labels
    # the crowd-enVENT concept columns depend on the appraisal map of the TBox file
    return _cached(("frames", name) + ((tbox_file,) if name == "crowd-envent" and tbox_file else ()), load)


def train_model(spec, res=None, save=True, return_model=False):
    res = res or find_resources()
    job = spec.get("job", "adhoc")
    rid = run_id(spec)
    if save and not return_model and find_result(rid, job):
        log("skip (done):", rid)
        return None
    t0 = time.time()
    set_seed(spec["seed"])
    name, backbone, system = spec["dataset"], spec["backbone"], spec["system"]
    tfile = spec.get("tbox_file")  # lib 4.5: alternative TBox (expert-revised), None = tbox/tbox.json
    tb_raw = _cached(("tbraw", tfile), lambda: load_json(tbox_path(res, tfile)))
    frames, labels = load_split_frames(name, res, tb_raw, tfile)
    ctx = dataset_ctx(name, labels, tb_raw, spec)
    tb = build_tbox(res, spec.get("tbox", "real"), spec["seed"], spec.get("drop", ()), tfile)
    tb_real = build_tbox(res)
    tb_eval = build_tbox(res, tbox_file=tfile) if tfile else tb_real  # extras: CVR / IF under the run's own TBox
    lang = DATASETS[name]["lang"]
    abox = None
    if lang == "vi":
        abox = _cached(("abox", spec.get("abox_shuffle", False), spec["seed"] if spec.get("abox_shuffle") else 0),
                       lambda: ABox(res, shuffle_seed=spec["seed"] if spec.get("abox_shuffle") else None))
    K = len(tb.concepts)
    train_df = D.subsample(frames["train"], spec.get("frac"), spec.get("kshot"), spec["seed"],
                           "label" if ctx["task"] == "single" else "__none__")
    fs = {"train": features(train_df, name, ctx, abox, res, spec, K, "train"),
          "dev": features(frames["dev"], name, ctx, abox, res, spec, K, "dev"),
          "test": features(frames["test"], name, ctx, abox, res, spec, K, "test")}
    for f in fs.values():
        add_model_text(f, backbone)
    if system == "rawgate":
        for sp, f in fs.items():
            f["legacy"] = D.legacy_vectors(res, f["text"], name)
    Kc = add_acs(fs, res) if system == "cbllm" else 0
    ctx.update(K=K, Kc=Kc, n_train=len(train_df))
    if ctx["task"] == "single":
        y = fs["train"]["y"]; y = y[y >= 0]
        cnt = np.bincount(y, minlength=len(labels)).astype(float)
        w = np.where(cnt > 0, cnt.sum() / (len(labels) * np.maximum(cnt, 1)), 0.0)
        ctx["class_weights"] = (w / w[w > 0].mean()).tolist() if spec.get("class_weights", True) else None
        ctx["label_prior"] = (cnt / max(1, cnt.sum())).tolist()
    else:
        ctx["label_prior"] = fs["train"]["y"].mean(0).tolist()
    if spec.get("theta_path"):
        ctx["theta_init"] = np.load(spec["theta_path"])
    hf = BACKBONES[backbone]["hf"]
    tok = _cached(("tok", hf), lambda: AutoTokenizer.from_pretrained(hf))
    enc = Encoder(hf)
    model = build(system, enc, ctx, spec, tb, abox).to(DEV)
    if spec.get("pretrain"):
        init_from_pretrain(model, spec, res, ctx)
    large = BACKBONES[backbone]["large"]
    bs, accum = (16, 2) if large else (32, 1)
    bs, accum = spec.get("bs", bs), spec.get("accum", accum)
    lr = spec.get("lr", 1e-5 if large else 2e-5)
    max_len = spec.get("max_len", 128)
    n = len(fs["train"]["text"])
    steps_ep = math.ceil(n / (bs * accum))
    epochs = spec.get("epochs", DATASETS[name]["max_epochs"])
    epochs = min(100, max(epochs, math.ceil(spec.get("min_steps", 300) / max(1, steps_ep))))
    patience = spec.get("patience", 3 if epochs <= 15 else max(3, epochs // 5))
    enc_params = [p for n_, p in model.named_parameters() if n_.startswith("enc.")]
    abox_params = [p for n_, p in model.named_parameters() if n_.startswith("abox.") and p.requires_grad]
    head_params = [p for n_, p in model.named_parameters() if not n_.startswith(("enc.", "abox.")) and p.requires_grad]
    groups = [{"params": enc_params, "lr": lr, "weight_decay": 0.01},
              {"params": head_params, "lr": spec.get("lr_head", 1e-3 if system == "cbm" else 1e-4), "weight_decay": 0.01}]
    if abox_params:
        groups.append({"params": abox_params, "lr": spec.get("lr_abox", 5e-3), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    total = steps_ep * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
    warm_steps = max(1, 2 * steps_ep)
    best, best_state, bad, step, hist = -1, None, 0, 0, []
    rnd = np.random.RandomState(spec["seed"])
    for ep in range(epochs):
        model.train()
        perm = rnd.permutation(n)
        tl = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            b = make_batch(fs["train"], idx, tok, max_len, K, Kc)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                out = model(b)
            Ls = model.losses(out, b, min(1.0, step / warm_steps))
            loss = sum(Ls.values()) / accum
            scaler.scale(loss).backward()
            tl += float(loss.detach()) * accum
            if (s // bs + 1) % accum == 0 or s + bs >= n:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
        P, _, _ = predict(model, fs["dev"], tok, max_len, K, Kc)
        if ctx["task"] == "single":
            m = MT.single_metrics(fs["dev"]["y"], P)["macro_f1"]
        else:
            m = MT.multi_metrics(fs["dev"]["y"], P, MT.best_threshold(fs["dev"]["y"], P))["macro_f1"]
        hist.append({"epoch": ep + 1, "train_loss": tl / max(1, math.ceil(n / bs)), "dev_macro_f1": m,
                     "terms": {k: round(float(v.detach() if torch.is_tensor(v) else v), 4) for k, v in Ls.items()}})
        log(f"[{system}|{name}|{backbone}|s{spec['seed']}] ep{ep + 1}/{epochs} loss={hist[-1]['train_loss']:.4f} devF1={m:.2f}")
        if m > best:
            best, bad = m, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    train_s = time.time() - t0
    if return_model:
        if name == "crowd-envent":  # concept F1 against gold appraisal ratings (Section 6.4)
            try:
                Pt, Ct, _ = predict(model, fs["test"], tok, max_len, K, Kc)
                yt = fs["test"]["y"]
                m = yt >= 0
                prec = {"rid": rid, "spec": spec, "n_test": int(len(yt)), "test_emotion_macro_f1": MT.single_metrics(yt[m], Pt[m])["macro_f1"]}
                if Ct is not None:
                    prec["concept_f1_mean"], per = MT.concept_f1(Ct, fs["test"]["cg"], fs["test"]["cgm"])
                    prec["concept_f1_per_concept"] = {tb.concepts[k]: v for k, v in per.items()}
                save_json(prec, os.path.join(RESULTS, "pretrain", rid + ".json"))
                log("pretrain test:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in prec.items() if k not in ("spec", "concept_f1_per_concept")})
            except Exception as e:
                log("pretrain evaluation skipped:", repr(e)[:200])
        return model, ctx, tok
    # ------------------------------------------------------------------ test evaluation
    t1 = time.time()
    want_h = bool(spec.get("extras", False))
    P, C, H = predict(model, fs["test"], tok, max_len, K, Kc, want_h=want_h)
    rec = {"rid": rid, "spec": spec, "dev_best_macro_f1": best, "history": hist, "n_train": n,
           "epochs_run": len(hist), "labels": labels, "concept_supervision": ctx.get("concept_supervision")}
    if ctx["task"] == "single":
        rec["test"] = MT.single_metrics(fs["test"]["y"], P)
    else:
        Pd, _, _ = predict(model, fs["dev"], tok, max_len, K, Kc)
        thr = MT.best_threshold(fs["dev"]["y"], Pd)
        rec["test"] = MT.multi_metrics(fs["test"]["y"], P, thr)
        rec["test_at_0.5"] = MT.multi_metrics(fs["test"]["y"], P, 0.5)
    if spec.get("extras", False):
        rec["extras"] = extras(model, fs, tok, max_len, K, Kc, tb_eval, ctx, P, C, H, spec, res, backbone, name, labels)
        if tfile:
            rec["extras"]["tbox_eval"] = os.path.basename(tfile)
    if C is not None and C.ndim == 2 and fs["test"]["cgm"].sum() > 0:
        rec["concept_f1_test"], _ = MT.concept_f1(C, fs["test"]["cg"], fs["test"]["cgm"])
    rec["timing"] = {"train_s": train_s, "eval_s": time.time() - t1,
                     "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                     "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0}
    outdir = os.path.join(RESULTS, job)
    np.savez_compressed(os.path.join(outdir, rid + ".npz") if os.path.isdir(outdir) else _mk(outdir, rid),
                        P=P.astype(np.float16), y=fs["test"]["y"], C=C if C is not None else np.zeros(0))
    if system == "ocab" and getattr(model, "abox", None) is not None and model.abox.psi.requires_grad:
        th = model.abox.theta().detach().cpu().numpy()
        om = torch.sigmoid(model.abox.xi).detach().cpu().numpy()
        cnt = np.zeros(len(th), np.int32)
        for ms in fs["train"]["matches"]:
            for (j, *_r) in ms:
                cnt[j] += 1
        np.savez_compressed(os.path.join(outdir, rid + "_abox.npz"), theta=th, omega=om, counts=cnt)
    save_json(rec, os.path.join(outdir, rid + ".json"))
    log("DONE", rid, {k: round(v, 2) for k, v in rec["test"].items() if isinstance(v, float)})
    del model, enc, opt
    gc.collect(); torch.cuda.empty_cache()
    return rec


def _mk(outdir, rid):
    os.makedirs(outdir, exist_ok=True)
    return os.path.join(outdir, rid + ".npz")


def extras(model, fs, tok, max_len, K, Kc, tb_real, ctx, P, C, H, spec, res, backbone, name, labels):
    ex = {}
    sub = _subset(fs["train"], 4000, spec["seed"])
    Htr = None
    if H is not None and sub["cwm"].sum() > 0:
        _, _, Htr = predict(model, sub, tok, max_len, K, Kc, want_h=True)
        Cp = probe_concepts(Htr, sub["cw"], sub["cwm"], H)
        ex["cvr_probe"] = cvr(P, Cp, tb_real, ctx)  # same read-out for every system (comparable column)
        ex["cvr_probe_hard"] = cvr(hard(P, ctx), Cp, tb_real, ctx)
        if C is None:
            C = Cp
            ex["concepts_from_probe"] = True
    if C is not None:
        ex["cvr_in_domain"] = cvr(P, C, tb_real, ctx)
        ex["cvr_in_domain_hard"] = cvr(hard(P, ctx), C, tb_real, ctx)
    ex["ece"] = MT.ece(fs["test"]["y"], P) * 100 if ctx["task"] == "single" else None
    ex["intervention_fidelity"], ex["if_pairs"] = intervention_fidelity(model, fs["test"], tok, max_len, K, Kc, tb_real, ctx)
    abox_x = ABox(res) if DATASETS[name]["lang"] == "vi" else None

    def refeat(g):
        if abox_x is not None and "flat" in g:
            g["flat"] = np.stack([abox_x.flat_vector(abox_x.match(t)[1]) for t in g["text"]])
        if "legacy" in g:
            g["legacy"] = D.legacy_vectors(res, g["text"], name)
    if ctx["task"] == "single" and DATASETS[name]["lang"] == "vi":
        comp, suff = eraser(model, fs["test"], tok, max_len, K, Kc, backbone, refeat)
        ex["comprehensiveness"], ex["sufficiency"] = comp, suff
    if spec.get("ood") and name == "uit-vsmec":
        try:
            tb_raw = load_json(os.path.join(res, "tbox", "tbox.json"))
            vf, _ = load_split_frames("vigoemotions", res, tb_raw)
            ood = vf["test"]
            abox = abox_x or ABox(res)
            ms = [abox.match(t) for t in ood["text"]]
            g = {"text": ood["text"].tolist(), "y": np.zeros(len(ood), np.int64), "matches": [m[1] for m in ms],
                 "tokens": [m[0] for m in ms]}
            for k_ in ("cw", "cwm", "cg", "cgm"):
                g[k_] = np.zeros((len(ood), K), np.float32)
            W = [abox.kappa_weak_labels(m[1]) for m in ms]
            g["cw"] = np.stack([w[0] for w in W]); g["cwm"] = np.stack([w[1] for w in W])
            g["vt"] = np.zeros((len(ood), 2), np.float32); g["vm"] = g["vt"].copy()
            g["flat"] = np.stack([abox.flat_vector(m[1]) for m in ms])
            if "legacy" in fs["test"]:
                g["legacy"] = D.legacy_vectors(res, g["text"], name)
            if "acs" in fs["test"]:
                g["acs"] = np.zeros((len(ood), Kc), np.float32)
            add_model_text(g, backbone)
            Po, Co, Ho = predict(model, g, tok, max_len, K, Kc, want_h=True)
            if Htr is not None:
                ex["cvr_probe_out_of_domain"] = cvr(Po, probe_concepts(Htr, sub["cw"], sub["cwm"], Ho), tb_real, ctx)
            if Co is None and Htr is not None:
                Co = probe_concepts(Htr, sub["cw"], sub["cwm"], Ho)
            if Co is not None:
                ex["cvr_out_of_domain"] = cvr(Po, Co, tb_real, ctx)
                ex["cvr_out_of_domain_hard"] = cvr(hard(Po, ctx), Co, tb_real, ctx)
        except Exception as e:
            log("OOD CVR skipped:", repr(e)[:200])
    return ex


def _subset(f, n, seed):
    N = len(f["text"])
    idx = np.random.RandomState(seed).permutation(N)[: min(n, N)]
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in f.items()}


# ----------------------------------------------------------------------------- pre-training for H6
NAME_MAP = {"Anger": "Anger", "Disgust": "Disgust", "Enjoyment": "Happiness", "Fear": "Fear", "Other": "Neutral",
            "Sadness": "Sadness", "Surprise": "Surprise"}


def init_from_pretrain(model, spec, res, ctx):
    kind = spec["pretrain"]  # 'crowd_ocab' (appraisal layer) or 'crowd_ft' (label-name mapping)
    key = f"{kind}_{spec['backbone']}_s{spec['seed']}" + (f"_f{spec['pretrain_frac']}" if spec.get("pretrain_frac") else "") \
        + (f"_{os.path.splitext(os.path.basename(spec['tbox_file']))[0]}" if spec.get("tbox_file") else "")
    path = os.path.join(TMP, "pretrain", key + ".pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock = path + ".lock"
    t_wait = time.time()
    while not os.path.exists(path) and os.path.exists(lock) and time.time() - t_wait < 3600:
        time.sleep(20)  # the other GPU is pre-training the same model
    got_lock = False
    if not os.path.exists(path):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); got_lock = True
        except FileExistsError:
            pass
    if not got_lock:
        while not os.path.exists(path) and os.path.exists(lock) and time.time() - t_wait < 3600:
            time.sleep(20)
    if not os.path.exists(path):
        log("Pre-training on crowd-enVENT:", key)
        pspec = {"job": "pretrain", "system": "ocab" if kind == "crowd_ocab" else "ft", "dataset": "crowd-envent",
                 "backbone": spec["backbone"], "seed": spec["seed"], "epochs": spec.get("pretrain_epochs", 5),
                 "min_steps": spec.get("pretrain_min_steps", 300), "frac": spec.get("pretrain_frac"),
                 "lam_ax": spec.get("lam_ax", 0.5), "rho": spec.get("rho", 1.0), "beta": spec.get("beta", 1.0)}
        if spec.get("tbox_file"):  # lib 4.5: expert-revised TBox incl. its crowd-enVENT appraisal map
            pspec["tbox_file"] = spec["tbox_file"]
        try:
            pm, pctx, _ = train_model(pspec, res, save=False, return_model=True)
        except Exception:
            if got_lock and os.path.exists(lock):
                os.remove(lock)
            raise
        state = {k: v.half().cpu() for k, v in pm.state_dict().items() if k.startswith(("enc.", "chead.", "head."))}
        state["__labels__"] = pctx["labels"]
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)  # atomic: the other GPU never reads a half-written file
        if got_lock:
            try:
                os.remove(lock)
            except OSError:
                pass
        del pm
        gc.collect(); torch.cuda.empty_cache()
    state = torch.load(path, map_location="cpu")
    src_labels = state.pop("__labels__")
    own = model.state_dict()
    load = {k: v.float() for k, v in state.items() if k.startswith(("enc.", "chead.")) and k in own and own[k].shape == v.shape}
    if kind == "crowd_ft" and "head.weight" in state:
        W, B = own["head.weight"].clone(), own["head.bias"].clone()
        for i, l in enumerate(ctx["labels"]):
            src = NAME_MAP.get(l, l)
            if src in src_labels:
                W[i] = state["head.weight"][src_labels.index(src)].float()
                B[i] = state["head.bias"][src_labels.index(src)].float()
        load["head.weight"], load["head.bias"] = W, B
    model.load_state_dict(load, strict=False)
    log(f"initialised {len(load)} tensors from {key}")
