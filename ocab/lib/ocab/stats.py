"""Aggregate run records into Tables 11-16 and Fig. 6 (Section 7) with significance tests."""
import glob, json, os

import numpy as np
import pandas as pd

from . import metrics as MT
from .common import RESULTS, TABLES, find_resources, load_json, log, result_dirs, run_id, save_json
from .plan import MAIN_ROWS, CORE_MAIN_ROWS, CONTROL_ROWS, CURVE_ROWS, FEWSHOT_ROWS, main_rows, plan
from .plan import best_lr as plan_best_lr, best_mlsel as plan_mlsel


def records(job):
    out, seen = [], set()
    for d in result_dirs():
        for p in sorted(glob.glob(os.path.join(d, job, "*.json"))):
            if p.endswith("best_hparams.json"):
                continue
            r = load_json(p)
            if "rid" not in r or r["rid"] in seen:
                continue
            seen.add(r["rid"])
            r["_npz"] = p[:-5] + ".npz"
            out.append(r)
    return out


def fmt(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "–"
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def _rows_for(job, budget, label_key="row"):
    """Map plan rows to run ids so that identical specs (e.g. Table 16 rows 4 and 6) share results."""
    m = {}
    for s in plan(job, budget):
        m.setdefault(s["row"], []).append(s)
    return m


def _lookup(recs):
    return {r["rid"]: r for r in recs}


def table_main(budget):
    recs = _lookup(records("main"))
    rows = _rows_for("main", budget)
    dsets = ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]
    tab, raw = [], {}
    for row, _, _ in main_rows(budget):
        line = {"System": row}
        for ds in dsets:
            vals = [recs[run_id(s)]["test"]["macro_f1"] for s in rows.get(row, []) if s["dataset"] == ds and run_id(s) in recs]
            raw[(row, ds)] = {recs[run_id(s)]["spec"]["seed"]: recs[run_id(s)] for s in rows.get(row, [])
                              if s["dataset"] == ds and run_id(s) in recs}
            line[ds] = fmt(vals)
        tab.append(line)
    for r in records_llm():
        if r.get("shots", 0) == 0:
            continue
        name = {"qwen2.5-7b": "Qwen2.5-7B, few-shot", "llama3.1-8b": "Llama-3.1-8B, few-shot"}.get(r["model"], f"{r['model']} (API), few-shot")
        line = next((l for l in tab if l["System"] == name), None)
        if line is None:
            line = {"System": name, **{d: "–" for d in dsets}}
            tab.insert(len(tab) - 2, line)
        line[r["dataset"]] = f"{r['test']['macro_f1']:.2f}" + ("*" if r.get("n_test", 0) < 1000 and r["dataset"] in ("goemotions", "vigoemotions") else "")
    df = pd.DataFrame(tab)
    sig = significance(raw, dsets, budget)
    return df, sig


def _comparisons(budget, ds):
    """(reference OCAB row, rows compared with it) for one dataset."""
    if budget in ("core", "ext"):
        if ds == "goemotions":
            return [("OCAB (XLM-R-base)", [r for r, _, d in main_rows(budget) if ds in d and not r.startswith("OCAB")])]
        base = "OCAB (PhoBERT-base)"
        others = [r for r, _, d in main_rows(budget) if ds in d and not r.startswith("OCAB") and r != "PhoBERT-large (segmented)"]
        return [(base, others), ("OCAB (PhoBERT-large)", ["PhoBERT-large (segmented)", "OCAB (PhoBERT-base)"])]
    ref = "OCAB (XLM-R-large)" if ds == "goemotions" else "OCAB (PhoBERT-large)"
    return [(ref, None)]


def significance(raw, dsets, budget="standard"):
    """OCAB vs other systems: Wilcoxon over seeds (>= 5 seeds) + paired bootstrap over test items; Holm per dataset."""
    out = []
    for ds in dsets:
        rows = []
        for ref, comp in _comparisons(budget, ds):
            A = raw.get((ref, ds), {})
            if not A:
                continue
            for (row, d2), B in raw.items():
                if d2 != ds or row == ref or not B or (comp is not None and row not in comp):
                    continue
                rows.append(_compare(ds, ref, row, A, B))
        if rows:
            ph = MT.holm([r["p_bootstrap"] for r in rows])
            pw = MT.holm([r["p_wilcoxon"] for r in rows])
            for r, a, b in zip(rows, ph, pw):
                r["p_bootstrap_holm"], r["p_wilcoxon_holm"] = (round(float(a), 4) if a == a else a), (round(float(b), 4) if b == b else b)
            out += rows
    return pd.DataFrame(out)


def _compare(ds, ref, row, A, B):
    seeds = sorted(set(A) & set(B))
    wil = MT.wilcoxon_seeds([A[s]["test"]["macro_f1"] for s in seeds], [B[s]["test"]["macro_f1"] for s in seeds]) if len(seeds) >= 5 else np.nan
    diff = np.mean([A[s]["test"]["macro_f1"] for s in A]) - np.mean([B[s]["test"]["macro_f1"] for s in B])
    boot_p, ci = np.nan, (np.nan, np.nan)
    try:
        PA = [np.load(A[s]["_npz"])["P"].astype(np.float32) for s in A]
        PB = [np.load(B[s]["_npz"])["P"].astype(np.float32) for s in B]
        y = np.load(next(iter(A.values()))["_npz"])["y"]
        if y.ndim == 1:
            L = PA[0].shape[1]
            PA, PB = [P.argmax(1) for P in PA], [P.argmax(1) for P in PB]
            met = lambda yy, yh: MT.fast_macro_f1(yy, yh, L)
        else:
            tA = next(iter(A.values()))["test"].get("threshold", 0.5)
            tB = next(iter(B.values()))["test"].get("threshold", 0.5)
            PA, PB = [(P >= tA).astype(np.float32) for P in PA], [(P >= tB).astype(np.float32) for P in PB]
            met = MT.fast_multi_macro_f1
        _, ci, boot_p = MT.paired_bootstrap(y, PA, PB, met, n=10000)
    except Exception as e:
        log("bootstrap skipped", row, ds, repr(e)[:80])
    return {"dataset": ds, "reference": ref, "system": row, "diff_macro_f1": round(diff, 2),
            "boot_ci95": f"[{ci[0]:.2f}, {ci[1]:.2f}]", "p_bootstrap": boot_p, "p_wilcoxon": wil, "n_seeds_paired": len(seeds)}


def records_llm():
    """LLM results; when a newer prompt version exists for the same model/dataset/shots, only that one is kept."""
    out = {}
    for d in result_dirs():
        for p in sorted(glob.glob(os.path.join(d, "llm", "*.json"))):
            r = load_json(p)
            if r.get("prompt_version", 1) < 2:  # lib 4.2: version-1 scoring was broken for Llama (chance level); never report it
                continue
            k = (r.get("model"), r.get("dataset"), r.get("shots"), r.get("n_test"))
            if k not in out or r.get("prompt_version", 1) > out[k].get("prompt_version", 1):
                out[k] = r
    # lib 4.3.3: fixed order (model, dataset, shots), independent of the file-system listing order
    return [out[k] for k in sorted(out, key=lambda k: tuple(str(x) for x in k))]


def table_curves(budget):
    recs = _lookup(records("curves"))
    rows = _rows_for("curves", budget)
    pts = []
    for row, _ in CURVE_ROWS:
        for frac in [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]:
            v = [recs[run_id(s)]["test"]["macro_f1"] for s in rows.get(row, []) if s["frac"] == frac and run_id(s) in recs]
            if v:
                bs = [np.mean(np.random.RandomState(i).choice(v, len(v))) for i in range(2000)]
                pts.append({"system": row, "fraction": frac, "mean": np.mean(v), "lo": np.percentile(bs, 2.5),
                            "hi": np.percentile(bs, 97.5), "n": len(v)})
    df = pd.DataFrame(pts)
    if len(df):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
        for row, _ in CURVE_ROWS:
            d = df[df.system == row]
            if len(d):
                ax.plot(d.fraction * 100, d["mean"], marker="o", lw=1.6, ms=4, label=row)
                ax.fill_between(d.fraction * 100, d.lo, d.hi, alpha=0.15)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100]); ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
        ax.set_xlabel("Training data used (%)"); ax.set_ylabel("Macro-F1 (%)")
        ax.grid(alpha=0.3, lw=0.5); ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(TABLES, "fig6_learning_curves.png"))
        plt.close(fig)
    return df


def table_controls(budget):
    recs = _lookup(records("controls"))
    rows = _rows_for("controls", budget)
    tab = []
    for row, _ in CONTROL_ROWS:
        S = rows.get(row, [])
        g = lambda frac, key: [(recs[run_id(s)]["extras"] or {}).get(key) if key != "f1" else recs[run_id(s)]["test"]["macro_f1"]
                               for s in S if s["frac"] == frac and run_id(s) in recs]
        full = [recs[run_id(s)] for s in S if s["frac"] == 1.0 and run_id(s) in recs]
        tab.append({"Variant": row, "Macro-F1, 10% data": fmt(g(0.10, "f1")), "Macro-F1, 100% data": fmt(g(1.0, "f1")),
                    "CVR, own concepts (%)": fmt([(r.get("extras") or {}).get("cvr_in_domain_hard", (r.get("extras") or {}).get("cvr_in_domain")) for r in full]),
                    "CVR vs annotated appraisals (%)": fmt([cvr_vs_reference(r) for r in full]),
                    "IF (%)": fmt([x for x in g(1.0, "intervention_fidelity")])})
    return pd.DataFrame(tab)


def _fz(f, c, E):
    op = f[0]
    if op == "C":
        return c[f[1]]
    if op == "top":  # lib 4.5: label without TBox definition
        return 1.0
    if op == "E":
        return E[f[1]]
    if op == "not":
        return 1 - _fz(f[1], c, E)
    if op == "and":
        v = 1.0
        for g in f[1:]:
            v *= _fz(g, c, E)
        return v
    if op == "or":
        v = 0.0
        for g in f[1:]:
            x = _fz(g, c, E); v = v + x - v * x
        return v
    raise KeyError(op)


_REF_CACHE = {}


def _tbraw(tbox_file=None):
    from .onto import tbox_path
    return load_json(tbox_path(find_resources(), tbox_file))


def _ref_scores(dataset="uit-vsmec", tbox_file=None):
    """Label scores s_l(c*) of the TBox definitions evaluated on the annotated appraisals of the test items
    (product semantics, blank = 0.5). Returns ({row_index: {label: score}}, reference source) or (None, None).
    lib 4.5: tbox_file selects an alternative TBox (e.g. tbox_expert.json); None = tbox/tbox.json."""
    if (dataset, tbox_file) in _REF_CACHE:
        return _REF_CACHE[(dataset, tbox_file)]
    res = find_resources()
    tb = _tbraw(tbox_file)
    ref, src = vn_reference(res)
    if ref is None or dataset not in tb.get("dataset_labels", {}):
        return None, None
    forms = tb["dataset_labels"][dataset]["formulas"]
    out = {}
    for _, r in ref.iterrows():
        c = {k: (0.5 if pd.isna(r[k]) else float(r[k])) for k in tb["concepts"]}
        E = {e: _fz(f, c, {}) for e, f in tb["definitions"].items()}
        out[int(r["row_index"])] = {l: _fz(f, c, E) for l, f in forms.items()}
    _REF_CACHE[(dataset, tbox_file)] = (out, src)
    return out, src


def cvr_vs_reference(rec, use_gold=False, tbox_file=None):
    """% of annotated test items whose predicted label (or, with use_gold, the gold label) is not supported by the
    annotated appraisals: s_label(c*) < 0.5. The same reading of c for every system, so systems are comparable."""
    sc, _ = _ref_scores(rec["spec"]["dataset"], tbox_file)
    if not sc or not os.path.exists(rec.get("_npz", "")):
        return None
    z = np.load(rec["_npz"])
    labels = rec.get("labels")
    if not labels:
        return None
    idx = np.array([i for i in sc if i < len(z["y"])])
    lab = z["y"][idx].astype(int) if use_gold else z["P"].astype(np.float32)[idx].argmax(1)
    viol = [sc[i][labels[l]] < 0.5 for i, l in zip(idx, lab) if labels[l] in sc[i]]
    return 100 * float(np.mean(viol)) if viol else None


def table_consistency(budget):
    recs = _lookup(records("main"))
    rows = _rows_for("main", budget)
    names = {"PhoBERT-large (segmented)": "PhoBERT-large", "RawGate (segmented input)": "RawGate", "Semantic loss": "Semantic loss",
             "Fuzzy loss": "Fuzzy loss", "CBM, same concepts": "CBM, same concepts", "CB-LLM-style bottleneck": "CB-LLM-style bottleneck",
             "OCAB (PhoBERT-large)": "OCAB"}
    if budget in ("core", "ext"):
        names = {r: r for r, _, d in main_rows(budget) if "uit-vsmec" in d}
    tab, gold = [], None
    for row, short in names.items():
        R = [recs[run_id(s)] for s in rows.get(row, []) if s["dataset"] == "uit-vsmec" and run_id(s) in recs]
        ex = lambda k: [(r.get("extras") or {}).get(k) for r in R]
        own = bool(R) and R[0]["spec"]["system"] in ("ocab", "cbm")  # systems with their own concept layer
        hd = lambda k: [(r.get("extras") or {}).get(k + "_hard", (r.get("extras") or {}).get(k)) for r in R]
        tab.append({"System": short, "CVR vs annotated appraisals (%)": fmt([cvr_vs_reference(r) for r in R]),
                    "CVR in-domain, own concepts (%)": fmt(hd("cvr_in_domain")) if own else "–",
                    "CVR out-of-domain (%)": fmt(hd("cvr_out_of_domain")) if own else "–",
                    "CVR, probe read-out (%)": fmt(hd("cvr_probe")), "ECE": fmt(ex("ece")),
                    "IF (%)": fmt(ex("intervention_fidelity")) if own else "–", "IF pairs": fmt(ex("if_pairs")) if own else "–",
                    "Comp.": fmt(ex("comprehensiveness")), "Suff.": fmt(ex("sufficiency"))})
        if gold is None and R:
            gold = cvr_vs_reference(R[0], use_gold=True)
    if gold is not None:
        tab.append({"System": "Gold labels (reference)", "CVR vs annotated appraisals (%)": f"{gold:.2f}"})
    return pd.DataFrame(tab).fillna("–")


def abox_export(budget, topk=20, row="OCAB (PhoBERT-large)"):
    """Average learned theta over the OCAB UIT-VSMEC main runs, export RDF+PROV and Table 14."""
    from .onto import export_revised_abox
    res = find_resources()
    recs = _lookup(records("main"))
    S = [s for s in _rows_for("main", budget).get(row, []) if s["dataset"] == "uit-vsmec" and run_id(s) in recs]
    if budget == "ext":  # the revised ABox of the ext session: the first five seeds (kept fixed when more seeds are added)
        from .plan import SEEDS10
        S = [s for s in S if s["seed"] in SEEDS10[:5]]
    th, om, cnt = [], [], None
    for s in S:
        p = recs[run_id(s)]["_npz"].replace(".npz", "_abox.npz")
        if os.path.exists(p):
            z = np.load(p)
            th.append(z["theta"]); om.append(z["omega"]); cnt = z["counts"]
    if not th:
        log("Chưa có theta từ các run OCAB trên UIT-VSMEC (job main).")
        return None
    th, om = np.stack(th), np.stack(om)
    out = os.path.join(RESULTS, "abox")
    os.makedirs(out, exist_ok=True)
    tpath = os.path.join(out, "theta_revised_all.npy")
    if os.path.exists(tpath) and not np.allclose(np.load(tpath), th.mean(0), atol=1e-6):
        log("theta_revised_all.npy đã có (đã dùng cho Bảng 15) và khác bản tính lại; giữ nguyên file cũ.")
    elif not os.path.exists(tpath):
        np.save(tpath, th.mean(0))
    df = export_revised_abox(res, th.mean(0), out, "uitvsmec_mean", "uit-vsmec", theta_std=th.std(0), match_counts=cnt, omega=om.mean(0))
    a = load_json(os.path.join(res, "abox", "abox_compiled.json"))
    cur = sorted(glob.glob("/kaggle/input/**/abox_revisions_curated.csv", recursive=True))
    if cur:
        c = pd.read_csv(cur[0], encoding="utf-8-sig")  # lib 4.4.1: the curator page writes a BOM; 'unsure' counts as reject
        log("Quyết định của chuyên gia:", cur[0], c["curator_decision"].fillna("(trống)").astype(str).str.lower().value_counts().to_dict())
        acc = {r.evocation for r in c.itertuples() if str(r.curator_decision).strip().lower() in ("accept", "1", "yes", "đồng ý", "chap nhan", "chấp nhận")}
        kappa = np.array([e["kappa"] for e in a["evocations"]], np.float32)
        theta_cur = np.array([th.mean(0)[j] if e["id"] in acc else kappa[j] for j, e in enumerate(a["evocations"])], np.float32)
        np.save(os.path.join(out, "theta_curated.npy"), theta_cur)
        log("theta_curated.npy:", len(acc), "accepted revisions")
        dec = {r.evocation: ("" if pd.isna(r.curator_decision) else str(r.curator_decision)) for r in c.itertuples()}
        df = df.assign(curator_decision=df["evocation"].map(dec).fillna(""))  # Table 14: show the curator's decision
    t14 = df.head(topk)[["lexical_entry", "emotion", "evidence_type", "kappa", "theta", "theta_std", "train_matches", "curator_decision"]]
    t14 = t14.rename(columns={"lexical_entry": "Lexical entry", "emotion": "Stimulus / emotion", "evidence_type": "Evidence type",
                              "kappa": "κ_j", "theta": "θ_j", "curator_decision": "Curator decision"})
    summary = df.assign(changed=df.abs_change >= 0.05).groupby("evidence_type")["changed"].agg(["sum", "count"]).reset_index()
    return t14, summary


def table_transfer(budget):
    recs = _lookup(records("abox_transfer"))
    specs = plan("abox_transfer", budget)
    xl = [s["backbone"] for s in specs if s["backbone"].startswith("xlmr")]
    xl = xl[0] if xl else "xlmr-large"
    tab = {}
    for s in specs:
        if run_id(s) in recs:
            tab.setdefault(s["row"], {}).setdefault((s["dataset"], s["backbone"]), []).append(recs[run_id(s)]["test"]["macro_f1"])
    out = []
    for row in ["Original VEO-A ABox", "Revised ABox (all changes)", "Revised ABox (curator-approved changes)"]:
        d = tab.get(row, {})
        out.append({"ABox used by OCAB": row, "ViGoEmotions (ViSoBERT)": fmt(d.get(("vigoemotions", "visobert"), [])),
                    "ViGoEmotions (XLM-R)": fmt(d.get(("vigoemotions", xl), [])), "UIT-VSFC (ViSoBERT)": fmt(d.get(("uit-vsfc", "visobert"), [])),
                    "UIT-VSFC (XLM-R)": fmt(d.get(("uit-vsfc", xl), []))})
    return pd.DataFrame(out)


def table_fewshot(budget):
    recs = _lookup(records("fewshot"))
    rows = _rows_for("fewshot", budget)
    out = []
    fb = None
    for row, _ in FEWSHOT_ROWS:
        ss = rows.get(row, [])
        fb = fb or (ss[0]["backbone"] if ss else None)
        if fb and fb != "xlmr-large":  # the row labels of the paper name XLM-R-large; show the backbone actually used
            row_shown = row.replace("XLM-R-large", {"xlmr-base": "XLM-R-base"}.get(fb, fb))
        else:
            row_shown = row
        line = {"System": row_shown}
        for k in [16, 32, 64]:
            line[f"{k} per class"] = fmt([recs[run_id(s)]["test"]["macro_f1"] for s in rows.get(row, []) if s["kshot"] == k and run_id(s) in recs])
        out.append(line)
    return pd.DataFrame(out)


def table_llm(budget):
    out = []
    for r in records_llm():
        out.append({"Model": r["model"], "Dataset": r["dataset"], "Shots": r.get("shots"), "n_test": r.get("n_test"),
                    "Macro-F1": round(r["test"]["macro_f1"], 2), "ECE": round(r["test"].get("ece", np.nan), 2) if "ece" in r["test"] else "–",
                    "s / 1000 texts": round(r.get("timing", {}).get("sec_per_1000", np.nan), 1),
                    "Peak GPU GB": round(r.get("timing", {}).get("peak_mem_gb", np.nan), 2),
                    "Label-level CVR (%)": r.get("label_level_cvr", "–")})
    recs = _lookup(records("main"))
    for s in _rows_for("main", budget).get("OCAB (PhoBERT-large)", []):
        r = recs.get(run_id(s))
        if r and s["seed"] == 0:
            out.append({"Model": "OCAB (PhoBERT-large), seed 0", "Dataset": s["dataset"], "Shots": "full", "n_test": None,
                        "Macro-F1": round(r["test"]["macro_f1"], 2), "ECE": round(r["test"].get("ece", np.nan), 2) if "ece" in r["test"] else "–",
                        "s / 1000 texts": None, "Peak GPU GB": round((r.get("timing") or {}).get("peak_mem_gb", np.nan), 2),
                        "Label-level CVR (%)": (r.get("extras") or {}).get("cvr_in_domain", "–")})
    return pd.DataFrame(out)


def table_lrcheck(budget="ext", allow_partial=False):
    """Encoder learning rate for PhoBERT-large chosen on UIT-VSMEC dev (job lrcheck); best_lr.json is written once."""
    want = {run_id(s) for s in plan("lrcheck", budget)}
    R = [r for r in records("lrcheck") if r["rid"] in want]
    if not R:
        return None
    g = pd.DataFrame([{"lr": r["spec"]["lr"], "seed": r["spec"]["seed"], "dev": r["dev_best_macro_f1"],
                       "test": (r.get("test") or {}).get("macro_f1")} for r in R])
    g = g.groupby("lr").agg(dev=("dev", "mean"), dev_sd=("dev", "std"), test=("test", "mean"), n=("dev", "size")).reset_index()
    g = g.sort_values("dev", ascending=False)
    if len(R) < len(want) and not allow_partial:
        return g
    if allow_partial:
        g = g[g.n == g.n.max()]
    path = os.path.join(RESULTS, "lrcheck", "best_lr.json")
    if not os.path.exists(path):
        best = float(g.iloc[0]["lr"])
        log("Learning rate PhoBERT-large chọn trên dev:", best)
        save_json({"phobert-large": best, "selected_by": "mean dev Macro-F1, UIT-VSMEC, FT PhoBERT-large",
                   "runs_used": len(R), "runs_planned": len(want)}, path)
    return g


def table_mlcheck(budget="ext", allow_partial=False):
    """Settings for the 28-label datasets chosen on the ViGoEmotions dev set (job mlcheck): OCAB (rho, beta) and the
    constraint weight of the semantic and fuzzy losses. mlsel.json is written once."""
    want = {run_id(s) for s in plan("mlcheck", budget)}
    R = [r for r in records("mlcheck") if r["rid"] in want]
    if not R:
        return None
    rows = []
    for r in R:
        s = r["spec"]
        knob = {"ocab": {"rho": s.get("rho"), "beta": s.get("beta"), "ml_head": s.get("ml_head", "additive")}}.get(
            s["system"], {"lam_con": s.get("lam_con", 0.5)})
        rows.append({"system": s["system"], "setting": json.dumps(knob, sort_keys=True), "dev": r["dev_best_macro_f1"],
                     "test": (r.get("test") or {}).get("macro_f1")})
    g = pd.DataFrame(rows).groupby(["system", "setting"]).agg(dev=("dev", "mean"), test=("test", "mean"), n=("dev", "size")).reset_index()
    g = g.sort_values(["system", "dev"], ascending=[True, False])
    from .plan import MLSEL_FILE
    path = os.path.join(RESULTS, "mlcheck", MLSEL_FILE)
    if (len(R) == len(want) or allow_partial) and not os.path.exists(path):
        sel = {sys_: json.loads(gg.iloc[0]["setting"]) for sys_, gg in g.groupby("system")}
        log("Lựa chọn cho bộ 28 nhãn (dev ViGoEmotions):", sel)
        save_json(sel | {"selected_by": "dev Macro-F1, ViGoEmotions, seed 0", "runs_used": len(R), "runs_planned": len(want)}, path)
    return g


def table_tune(budget="standard", allow_partial=False):
    want = {run_id(s) for s in plan("tune", budget)}
    R = [r for r in records("tune") if r["rid"] in want]  # only runs of the current plan and code version
    if not R:
        return None
    rows = []
    for r in R:
        s = r["spec"]
        rows.append({"cfg": s["row"], "lam_ax": s["lam_ax"], "lam_c": s["lam_c"], "rho": s["rho"], "beta": s["beta"], "lam_s": s["lam_s"],
                     "seed": s["seed"], "dev": r["dev_best_macro_f1"], "test": r["test"]["macro_f1"]})
    df = pd.DataFrame(rows)
    g = df.groupby(["cfg", "lam_ax", "lam_c", "rho", "beta", "lam_s"]).agg(dev=("dev", "mean"), dev_sd=("dev", "std"), n=("seed", "count")).reset_index()
    g = g.sort_values("dev", ascending=False)
    if len(R) < len(want) and not allow_partial:
        log(f"tune chưa xong: {len(R)}/{len(want)} run. Chưa ghi best_hparams.json – chạy lại JOB='tune' (các run đã xong được bỏ qua).")
        return g
    if allow_partial:
        g = g[g.n == g.n.max()]  # among configurations with the most finished seeds
    best = g.iloc[0]
    path = os.path.join(RESULTS, "tune", "best_hparams.json")
    if os.path.exists(path):  # write-once: later jobs' run ids depend on these values
        old = load_json(path)
        if any(abs(float(old.get(k, -1)) - float(best[k])) > 1e-9 for k in ["lam_ax", "lam_c", "rho", "beta", "lam_s"]):
            log("Lưu ý: cấu hình tốt nhất tính lại khác best_hparams.json đã dùng; giữ nguyên file cũ để không làm lệch các run đã chạy.")
        return g
    log("Cấu hình tốt nhất (dev):", {k: float(best[k]) for k in ["lam_ax", "lam_c", "rho", "beta", "lam_s"]})
    save_json({k: float(best[k]) for k in ["lam_ax", "lam_c", "rho", "beta", "lam_s"]}
              | {"selected_by": "mean dev Macro-F1", "n_seeds": int(best["n"]), "budget": budget, "runs_used": len(R), "runs_planned": len(want)},
              os.path.join(RESULTS, "tune", "best_hparams.json"))
    return g


def table_pretrain():
    rows = []
    for d in result_dirs():
        for p in glob.glob(os.path.join(d, "pretrain", "*.json")):
            r = load_json(p)
            if r.get("spec", {}).get("frac"):
                continue  # smoke-size pre-training
            rows.append({"pretrain": r["spec"]["system"], "backbone": r["spec"]["backbone"], "seed": r["spec"]["seed"],
                         "TBox": r["spec"].get("tbox_file") or "tbox.json",
                         **{f"F1 {k}": round(v, 1) for k, v in (r.get("concept_f1_per_concept") or {}).items()},
                         "emotion Macro-F1 (7 shared classes)": round(r["test_emotion_macro_f1"], 2),
                         "concept F1 (mean)": None if r.get("concept_f1_mean") is None else round(r["concept_f1_mean"], 2)})
    return pd.DataFrame(rows).drop_duplicates() if rows else None


def vn_reference(res=None):
    """Reference concept labels for the 200 UIT-VSMEC test items: human gold when available, else silver (LLM)."""
    from . import data as D
    res = res or find_resources()
    for src in ("gold", "silver"):
        try:
            g, _ = D.load_vn_concepts(res, src)
        except FileNotFoundError:
            continue
        g = g[g.split == "test"]
        if len(g):
            return g, src
    return None, None


def concept_f1_from_npz(npz_path, ref, concepts):
    """Concept F1 of a saved run against a reference table (recomputable offline, no retraining needed)."""
    C = np.load(npz_path)["C"].astype(np.float32)
    if C.ndim != 2 or C.shape[1] != len(concepts):
        return None, {}
    G = np.zeros_like(C); M = np.zeros_like(C)
    for _, r in ref.iterrows():
        ri = int(r["row_index"])
        if ri >= len(C):
            continue
        for k, c in enumerate(concepts):
            if c in ref.columns and pd.notna(r[c]):
                G[ri, k] = float(r[c]); M[ri, k] = 1
    return MT.concept_f1(C, G, M)


def table_concepts(budget):
    """Vietnamese concept F1 on the annotated UIT-VSMEC test items, for systems with the 14-concept layer."""
    res = find_resources()
    concepts = load_json(os.path.join(res, "tbox", "tbox.json"))["concepts"]
    ref, src = vn_reference(res)
    if ref is None:
        return None
    recs = _lookup(records("main"))
    rows = _rows_for("main", budget)
    out = []
    for row, _, _ in main_rows(budget):
        vals, per = [], {}
        for s in rows.get(row, []):
            r = recs.get(run_id(s))
            if s["dataset"] != "uit-vsmec" or r is None or not os.path.exists(r["_npz"]):
                continue
            m, pc = concept_f1_from_npz(r["_npz"], ref, concepts)
            if m is None:
                continue
            vals.append(m)
            for k, v in pc.items():
                per.setdefault(concepts[k], []).append(v)
        if vals:
            sup = sorted({(r.get("concept_supervision") or {}).get("source", "?") for s in rows.get(row, [])
                          for r in [recs.get(run_id(s))] if r is not None and s["dataset"] == "uit-vsmec"})
            out.append({"System": row, "reference (test)": src, "training supervision": ",".join(sup), "concept F1": fmt(vals),
                        **{c: round(float(np.mean(v)), 1) for c, v in per.items()}})
    if src == "gold":  # lib 4.3.2: the LLM annotator itself (silver labels, blank = 0) against the human reference
        from . import data as D
        try:
            sil, _ = D.load_vn_concepts(res, "silver")
        except FileNotFoundError:
            sil = None
        if sil is not None:
            sil = sil.set_index("item_id").reindex(ref["item_id"])
            C = sil[concepts].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
            G = ref[concepts].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
            M = (~np.isnan(G)).astype(np.float32)
            m, pc = MT.concept_f1(C, np.nan_to_num(G), M)
            if m is not None:
                out.append({"System": "LLM annotator (silver labels)", "reference (test)": src, "training supervision": "–",
                            "concept F1": f"{m:.2f}", **{concepts[k]: round(float(v), 1) for k, v in pc.items()}})
    return pd.DataFrame(out) if out else None


def table_tbox_support(tbox_file=None):
    """lib 4.3.2: how often the TBox definition of the GOLD emotion label holds on the annotated appraisals of the 200
    UIT-VSMEC test items (blank = 0.5, as in cvr_vs_reference), for the human reference and for the silver labels.
    lib 4.5: tbox_file = alternative TBox (expert-revised)."""
    from . import data as D
    res = find_resources()
    tb = _tbraw(tbox_file)
    forms = tb["dataset_labels"]["uit-vsmec"]["formulas"]
    key = pd.read_csv(os.path.join(res, "annotation", "sample_key.csv")).set_index("item_id")
    out = []
    for src in ("gold", "silver"):
        try:
            g, prov = D.load_vn_concepts(res, src)
        except FileNotFoundError:
            continue
        g = g[g.split == "test"]
        sup, per, loss = [], {}, 0
        for _, r in g.iterrows():
            c = {k: (0.5 if pd.isna(r[k]) else float(r[k])) for k in tb["concepts"]}
            E = {e: _fz(f, c, {}) for e, f in tb["definitions"].items()}
            lab = key.loc[r["item_id"], "gold_emotion"]
            ok = _fz(forms[lab], c, E) >= 0.5
            sup.append(ok); per.setdefault(lab, []).append(ok)
            loss += int(c["Loss"] == 1)
        out.append({"reference": src, "file": os.path.basename(prov.get("file") or ""), "n": len(sup),
                    "gold label supported (%)": round(100 * float(np.mean(sup)), 1), "Loss = 1 (items)": loss,
                    **{f"{l} not supported (%)": round(100 * (1 - float(np.mean(v))), 1) for l, v in sorted(per.items())}})
    return pd.DataFrame(out) if out else None


# ----------------------------------------------------------------------------- lib 4.5: expert-revised TBox (TBox-R)
TBOX_R = "tbox_expert.json"


def _np_label_scores(C, tb, labels, dataset):
    """Label scores of a TBox (raw json) for concept degrees C (n x K), numpy, product semantics."""
    forms = tb["dataset_labels"][dataset]["formulas"]
    c = {k: C[:, i] for i, k in enumerate(tb["concepts"])}
    E = {e: _fz(f, c, {}) for e, f in tb["definitions"].items()}
    return np.stack([np.broadcast_to(np.asarray(_fz(forms[l], c, E), dtype=np.float64), (len(C),)) for l in labels], 1)


def cvr_own(rec, tbox_file=None):
    """CVR with the model's own concepts and its argmax label, recomputed from the saved .npz under any TBox: an item
    violates when the definition of the predicted label, a subsumption or a disjointness axiom has truth < 0.5
    (product t-norm, Reichenbach implication; = extras['cvr_in_domain_hard'] for the TBox the run was evaluated with)."""
    if not os.path.exists(rec.get("_npz", "")) or not rec.get("labels"):
        return None
    z = np.load(rec["_npz"])
    C = z["C"].astype(np.float64)
    if C.ndim != 2 or C.size == 0:
        return None
    P = z["P"].astype(np.float32)
    tb = _tbraw(tbox_file)
    S = _np_label_scores(C, tb, rec["labels"], rec["spec"]["dataset"])
    ci = {k: i for i, k in enumerate(tb["concepts"])}
    T = [S[np.arange(len(P)), P.argmax(1)]]
    T += [1 - C[:, ci[a]] * (1 - C[:, ci[b]]) for a, b in tb["subsumptions"]]
    T += [1 - C[:, ci[a]] * C[:, ci[b]] for a, b in tb["disjointness"]]
    return 100.0 * float((np.min(np.stack(T, 1), 1) < 0.5).mean())


def _class_f1(rec, label):
    if not os.path.exists(rec.get("_npz", "")) or label not in (rec.get("labels") or []):
        return None
    z = np.load(rec["_npz"])
    y, yh, k = z["y"], z["P"].astype(np.float32).argmax(1), rec["labels"].index(label)
    tp = float(((yh == k) & (y == k)).sum()); fp = float(((yh == k) & (y != k)).sum()); fn = float(((yh != k) & (y == k)).sum())
    return 100.0 * 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None


def _tbox_pairs(budget="ext"):
    """{(v1 row, variant, kshot): {seed: (v1 record, TBox-R record)}} for every finished tbox_expert run."""
    from .plan import v1_counterpart_id, tbox_variant
    v1 = {**_lookup(records("main")), **_lookup(records("fewshot"))}
    out = {}
    for r in records("tbox_expert"):
        s = r["spec"]
        a = v1.get(v1_counterpart_id(s))
        if a is None:
            log("TBox-R: không tìm thấy run TBox v1 tương ứng:", r["rid"])
            continue
        out.setdefault((s.get("_v1_row"), tbox_variant(s), s.get("kshot")), {})[s["seed"]] = (a, r)
    return out


def table_tbox_sensitivity(budget="ext"):
    """Sensitivity of the UIT-VSMEC results to the expert-revised TBox: OCAB retrained with TBox-R (and its two
    components) vs the TBox-v1 runs with the same seeds and settings. CVR columns re-read every run under BOTH TBoxes."""
    pairs = _tbox_pairs(budget)
    ref, _ = vn_reference()
    concepts = _tbraw()["concepts"]
    rows, done_v1 = [], set()
    for v1_row in ("OCAB (PhoBERT-base)", "OCAB (PhoBERT-large)"):
        for variant in ("TBox-R", "Other undefined only", "Sadness change only", "TBox-R, axioms only", "TBox-R, Other kept"):
            P = pairs.get((v1_row, variant, None))
            if not P:
                continue
            seeds = sorted(P)
            groups = ([("TBox v1 (main runs)", [P[s][0] for s in seeds])] if v1_row not in done_v1 else []) + \
                     [(variant, [P[s][1] for s in seeds])]
            done_v1.add(v1_row)
            for name, R in groups:
                cf = [concept_f1_from_npz(r["_npz"], ref, concepts)[0] for r in R] if ref is not None else []
                row = {"System": v1_row, "TBox": name, "seeds": len(R), "Macro-F1": fmt([r["test"]["macro_f1"] for r in R])}
                if name != "TBox v1 (main runs)":
                    cmp = _compare("uit-vsmec", variant, v1_row, {s: P[s][1] for s in seeds}, {s: P[s][0] for s in seeds})
                    row.update({"Δ vs v1": f"{cmp['diff_macro_f1']:+.2f}", "95% CI (bootstrap)": cmp["boot_ci95"],
                                "p (Wilcoxon)": round(float(cmp["p_wilcoxon"]), 3) if cmp["p_wilcoxon"] == cmp["p_wilcoxon"] else "–",
                                "p (bootstrap)": round(float(cmp["p_bootstrap"]), 3) if cmp["p_bootstrap"] == cmp["p_bootstrap"] else "–"})
                row.update({"F1 Sadness": fmt([_class_f1(r, "Sadness") for r in R]), "F1 Other": fmt([_class_f1(r, "Other") for r in R]),
                            "CVR annot (v1 TBox)": fmt([cvr_vs_reference(r) for r in R]),
                            "CVR annot (TBox-R)": fmt([cvr_vs_reference(r, tbox_file=TBOX_R) for r in R]),
                            "CVR own (v1 TBox)": fmt([cvr_own(r) for r in R]), "CVR own (TBox-R)": fmt([cvr_own(r, TBOX_R) for r in R]),
                            "concept F1": fmt(cf), "IF (own TBox)": fmt([(r.get("extras") or {}).get("intervention_fidelity") for r in R]),
                            "ECE": fmt([(r.get("extras") or {}).get("ece") for r in R])})
                rows.append(row)
    if rows:
        any_rec = next(iter(next(iter(pairs.values())).values()))[0]
        rows.append({"System": "Gold labels (floor)", "TBox": "–",
                     "CVR annot (v1 TBox)": f"{cvr_vs_reference(any_rec, use_gold=True):.2f}",
                     "CVR annot (TBox-R)": f"{cvr_vs_reference(any_rec, use_gold=True, tbox_file=TBOX_R):.2f}"})
    if not rows:
        return None
    cols = ["System", "TBox", "seeds", "Macro-F1", "Δ vs v1", "95% CI (bootstrap)", "p (Wilcoxon)", "p (bootstrap)", "F1 Sadness",
            "F1 Other", "CVR annot (v1 TBox)", "CVR annot (TBox-R)", "CVR own (v1 TBox)", "CVR own (TBox-R)", "concept F1",
            "IF (own TBox)", "ECE"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df["seeds"] = df["seeds"].map(lambda v: "–" if v != v else str(int(v)))
    return df.fillna("–")


def table_tbox_fewshot(budget="ext"):
    """Few-shot transfer (Table 'fewshot') with TBox-R incl. the revised crowd-enVENT appraisal map."""
    pairs = _tbox_pairs(budget)
    rows = []
    for (v1_row, variant, k), P in sorted(pairs.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), kv[0][2] or 0)):
        if k is None:
            continue
        seeds = sorted(P)
        A, B = [P[s][0]["test"]["macro_f1"] for s in seeds], [P[s][1]["test"]["macro_f1"] for s in seeds]
        rows.append({"System": v1_row, "k": k, "seeds": len(seeds), "TBox v1": fmt(A), variant: fmt(B),
                     "Δ (R − v1)": f"{np.mean(B) - np.mean(A):+.2f}"})
    return pd.DataFrame(rows).fillna("–") if rows else None


def table_tbox_posthoc(budget="ext"):
    """No retraining: every UIT-VSMEC main row re-read under TBox-R (definition-level CVR against the human reference,
    and own-concept CVR for systems with the 14-concept layer)."""
    recs = _lookup(records("main"))
    rows = _rows_for("main", budget)
    out, gold = [], None
    for row, _, _ in main_rows(budget):
        R = [recs[run_id(s)] for s in rows.get(row, []) if s["dataset"] == "uit-vsmec" and run_id(s) in recs]
        if not R:
            continue
        own = R[0]["spec"]["system"] in ("ocab", "cbm")
        out.append({"System": row, "CVR annot (v1 TBox)": fmt([cvr_vs_reference(r) for r in R]),
                    "CVR annot (TBox-R)": fmt([cvr_vs_reference(r, tbox_file=TBOX_R) for r in R]),
                    "CVR own (v1 TBox)": fmt([cvr_own(r) for r in R]) if own else "–",
                    "CVR own (TBox-R)": fmt([cvr_own(r, TBOX_R) for r in R]) if own else "–"})
        if gold is None:
            gold = (cvr_vs_reference(R[0], use_gold=True), cvr_vs_reference(R[0], use_gold=True, tbox_file=TBOX_R))
    if gold and gold[0] is not None:
        out.append({"System": "Gold labels (floor)", "CVR annot (v1 TBox)": f"{gold[0]:.2f}", "CVR annot (TBox-R)": f"{gold[1]:.2f}",
                    "CVR own (v1 TBox)": "–", "CVR own (TBox-R)": "–"})
    return pd.DataFrame(out) if out else None


def _human_gold_files(res):
    """lib 4.4: one gold file per human annotator listed in annotation/human_reference.json, plus their consensus
    (cells where all of them agree; other cells blank). Written to /tmp/ocab/gold_<code>.csv; returns {name: path}."""
    from .data import human_reference_info
    info = human_reference_info(res)
    codes = info.get("annotators", [])
    tb = load_json(os.path.join(res, "tbox", "tbox.json")); con = tb["concepts"]
    os.makedirs("/tmp/ocab", exist_ok=True)
    tabs, out = {}, {}
    for c in codes:
        f = os.path.join(res, "annotation", f"annotator_{c}.csv")
        if not os.path.exists(f):
            continue
        t = pd.read_csv(f, encoding="utf-8-sig").set_index("item_id")[con].apply(pd.to_numeric, errors="coerce")
        tabs[c] = t
        p = f"/tmp/ocab/gold_{c}.csv"; t.reset_index().to_csv(p, index=False); out[c] = p
    if len(tabs) >= 2:
        ids = sorted(set.intersection(*[set(t.index) for t in tabs.values()]))
        T = [t.loc[ids] for t in tabs.values()]
        agree = np.logical_and.reduce([(T[0] == t).values for t in T[1:]])
        cons = T[0].where(agree)
        p = "/tmp/ocab/gold_consensus.csv"; cons.reset_index().to_csv(p, index=False)
        out["∩".join(tabs)] = p
    return out


def table_reference_robustness(budget):
    """lib 4.4: are the human-reference results robust to the choice of annotator? For every human annotator (and
    their consensus) as the reference: CVR vs annotated appraisals of each UIT-VSMEC main row, the gold-label floor,
    concept F1 of the concept models and of the LLM annotator, and the share of gold labels the TBox supports."""
    res = find_resources()
    refs = _human_gold_files(res)
    if len(refs) < 2:
        return None
    # lib 4.4.2: the main reference first, when it is an adjudicated file rather than one annotator's labels
    from .data import human_reference_info, _find_gold_file
    info = human_reference_info(res)
    main = _find_gold_file(res) if not os.environ.get("OCAB_GOLD") else None
    if main and not any(os.path.basename(main) == f"annotator_{c}.csv" for c in info.get("annotators", [])):
        refs = {f"adjudicated ({info.get('adjudicator', 'ADJ')})": main, **refs}
    recs = _lookup(records("main")); rows = _rows_for("main", budget)
    names = [r for r, _, d in main_rows(budget) if "uit-vsmec" in d]
    old = os.environ.get("OCAB_GOLD")
    cols = {}
    try:
        for name, path in refs.items():
            os.environ["OCAB_GOLD"] = path; _REF_CACHE.clear()
            col, gold = {}, None
            for row in names:
                R = [recs[run_id(s)] for s in rows.get(row, []) if s["dataset"] == "uit-vsmec" and run_id(s) in recs]
                v = [x for x in (cvr_vs_reference(r) for r in R) if x is not None]
                if v:
                    col[f"CVR: {row}"] = fmt(v)
                if gold is None and R:
                    gold = cvr_vs_reference(R[0], use_gold=True)
            if gold is not None:
                col["CVR: gold labels (floor)"] = f"{gold:.2f}"
            tc = table_concepts(budget)
            if tc is not None:
                for _, r in tc.iterrows():
                    col[f"concept F1: {r['System']}"] = r["concept F1"]
            ts = table_tbox_support()
            if ts is not None and (ts.reference == "gold").any():
                g = ts[ts.reference == "gold"].iloc[0]
                col["TBox supports gold label (%)"] = g["gold label supported (%)"]
                col["Sadness not supported (%)"] = g.get("Sadness not supported (%)", np.nan)
            cols[f"reference = {name}"] = col
    finally:
        if old is None:
            os.environ.pop("OCAB_GOLD", None)
        else:
            os.environ["OCAB_GOLD"] = old
        _REF_CACHE.clear()
    df = pd.DataFrame(cols)
    df.index.name = "quantity"
    return df.reset_index()


def _own_truth(P, C, labels, tb, forms):
    """Per-item truth degree of the least satisfied TBox axiom for the predicted label (product semantics, as train.truths)."""
    ci = {c: i for i, c in enumerate(tb["concepts"])}
    cd = {c: C[:, i] for c, i in ci.items()}
    E = {e: _fz(f, cd, {}) for e, f in tb["definitions"].items()}
    S = np.stack([_fz(forms[l], cd, E) for l in labels], 1)
    T = [S[np.arange(len(P)), P.argmax(1)]]
    T += [1 - C[:, ci[a]] * (1 - C[:, ci[b]]) for a, b in tb["subsumptions"]]
    T += [1 - C[:, ci[a]] * C[:, ci[b]] for a, b in tb["disjointness"]]
    return np.min(np.stack(T, 1), 1), S


def _aurc(conf, correct):
    """Area under the risk-coverage curve, invariant to the order of tied confidences (lib 4.3.3): probabilities are
    stored in float16, so many predictions share the same maximum probability and argsort's tie order (which differs
    between numpy builds) changed the 2nd decimal. Within a tie group every error is replaced by the group's mean error,
    which gives the exact expectation of the AURC over random orderings of the ties."""
    conf = np.asarray(conf, dtype=np.float64); err = 1.0 - np.asarray(correct, dtype=np.float64)
    o = np.argsort(-conf, kind="stable"); c, e = conf[o], err[o]
    _, start, cnt = np.unique(-c, return_index=True, return_counts=True)
    for a, n in zip(start, cnt):
        if n > 1:
            e[a:a + n] = e[a:a + n].mean()
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def _mh_or(cells):
    """Mantel-Haenszel odds ratio with Robins-Breslow-Greenland 95% CI; cells = [(a, b, c, d)] per stratum,
    a = errors among violating, b = correct among violating, c = errors among consistent, d = correct among consistent."""
    R = S = PR = PS = QS = 0.0
    for a, b, c, d in cells:
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        r, s_ = a * d / n, b * c / n; p_, q_ = (a + d) / n, (b + c) / n
        R += r; S += s_; PR += p_ * r; PS += p_ * s_ + q_ * r; QS += q_ * s_
    if R == 0 or S == 0:
        return np.nan, np.nan, np.nan
    orr = R / S; se = np.sqrt(PR / (2 * R ** 2) + PS / (2 * R * S) + QS / (2 * S ** 2))
    return orr, float(np.exp(np.log(orr) - 1.96 * se)), float(np.exp(np.log(orr) + 1.96 * se))


def table_errsig(budget, rows=None):
    """lib 4.3.2 (Table 18 of the paper v10): axiom violations and errors on UIT-VSMEC, from the saved .npz of the main runs.
    Error rates for consistent vs violating predictions; Mantel-Haenszel OR stratified by seed x quintile of the max
    probability; AURC of the max probability vs a logistic combination (max-prob logit, violation, log truth degree)
    cross-fitted on the OTHER seeds and the OTHER half of the test items; macro-F1 before/after definitional repair."""
    from scipy.stats import wilcoxon
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    res = find_resources()
    tb = load_json(os.path.join(res, "tbox", "tbox.json"))
    forms = tb["dataset_labels"]["uit-vsmec"]["formulas"]
    recs = _lookup(records("main"))
    mrows = _rows_for("main", budget)
    if rows is None:  # every main row whose UIT-VSMEC runs have a 14-concept layer (CBM and OCAB)
        rows = [r for r, _, d in main_rows(budget) if "uit-vsmec" in d
                and any(s["dataset"] == "uit-vsmec" and s.get("system") in ("cbm", "ocab") for s in mrows.get(r, []))]
    out, tests = [], []
    for row in rows:
        runs = []
        for s in mrows.get(row, []):
            r = recs.get(run_id(s))
            if s["dataset"] != "uit-vsmec" or r is None or not os.path.exists(r["_npz"]):
                continue
            z = np.load(r["_npz"])
            if "C" not in z.files or z["C"].ndim != 2 or z["C"].shape[1] != len(tb["concepts"]):
                continue
            P, y, C = z["P"].astype(float), z["y"].astype(int), z["C"].astype(float)
            T, S = _own_truth(P, C, r["labels"], tb, forms)
            runs.append((s["seed"], P, y, T, S))
        if len(runs) < 3:
            continue
        n = len(runs[0][2])
        fold = np.random.RandomState(0).permutation(n) % 2
        feat = lambda P, T: np.c_[np.log(P.max(1) / (1 - P.max(1) + 1e-6) + 1e-6), T < 0.5, np.log(T + 1e-4)]
        per, cells = [], []
        for k, (seed, P, y, T, S) in enumerate(runs):
            corr = (P.argmax(1) == y).astype(float); msp = P.max(1); viol = T < 0.5
            score = np.zeros(n)
            for f in (0, 1):
                Xtr = np.vstack([feat(q[1], q[3])[fold != f] for j, q in enumerate(runs) if j != k])
                ytr = np.concatenate([(q[1].argmax(1) != q[2])[fold != f] for j, q in enumerate(runs) if j != k])
                score[fold == f] = -LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(feat(P, T)[fold == f])[:, 1]
            yh = P.argmax(1); rep = yh.copy()
            for i in np.where(S[np.arange(n), yh] < 0.5)[0]:
                ok = np.where(S[i] >= 0.5)[0]
                if len(ok):
                    rep[i] = ok[np.argmax(P[i, ok])]
            q = np.quantile(msp, [0, .2, .4, .6, .8, 1.0])
            for b in range(5):
                m = (msp >= q[b]) & ((msp <= q[b + 1]) if b == 4 else (msp < q[b + 1]))
                cells.append(((m & viol & (corr == 0)).sum(), (m & viol & (corr == 1)).sum(),
                              (m & ~viol & (corr == 0)).sum(), (m & ~viol & (corr == 1)).sum()))
            per.append(dict(err_cons=100 * (1 - corr[~viol].mean()), err_viol=100 * (1 - corr[viol].mean()) if viol.any() else np.nan,
                            aurc_msp=100 * _aurc(msp, corr), aurc_comb=100 * _aurc(score, corr),
                            f1=100 * f1_score(y, yh, average="macro"), f1_rep=100 * f1_score(y, rep, average="macro"),
                            changed=100 * float((rep != yh).mean())))
        d = pd.DataFrame(per)
        orr, lo, hi = _mh_or(cells)
        p_aurc = wilcoxon(d.aurc_msp, d.aurc_comb).pvalue if (d.aurc_msp != d.aurc_comb).any() else 1.0
        p_rep = wilcoxon(d.f1, d.f1_rep).pvalue if (d.f1 != d.f1_rep).any() else 1.0
        tests += [(row, "aurc", p_aurc), (row, "repair", p_rep)]
        out.append({"System": row, "seeds": len(d), "Error, consistent (%)": fmt(d.err_cons), "Error, violating (%)": fmt(d.err_viol),
                    "OR [95% CI]": f"{orr:.2f} [{lo:.2f}, {hi:.2f}]", "AURC (conf.)": fmt(d.aurc_msp), "AURC (+ viol.)": fmt(d.aurc_comb),
                    "Macro-F1": fmt(d.f1), "Macro-F1, repaired": fmt(d.f1_rep), "changed by repair (%)": f"{d.changed.mean():.1f}",
                    "p AURC": p_aurc, "p repair": p_rep})
    if not out:
        return None
    df = pd.DataFrame(out)
    ps = np.array([t[2] for t in tests]); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for r_, i in enumerate(o):  # Holm over all tests in the table
        run = max(run, min(1.0, (len(ps) - r_) * ps[i])); adj[i] = run
    hol = {(t[0], t[1]): a for t, a in zip(tests, adj)}
    df["p AURC (Holm)"] = [round(hol[(r, "aurc")], 4) for r in df.System]
    df["p repair (Holm)"] = [round(hol[(r, "repair")], 4) for r in df.System]
    return df.drop(columns=["p AURC", "p repair"])


def _r(v, nd=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def runs_overview():
    """One row per finished run of every job (any budget), plus errors that have no result yet.

    Makes smoke / partial sessions readable: the paper tables only map runs of the chosen budget."""
    rows, done = [], set()
    for d in result_dirs():
        for p in sorted(glob.glob(os.path.join(d, "*", "*.json"))):
            job = os.path.basename(os.path.dirname(p))
            if job in ("errors", "plans", "pretrain", "llm", "smoke_llm", "abox") or p.endswith("best_hparams.json"):
                continue
            try:
                r = load_json(p)
            except Exception:
                continue
            if "rid" not in r or "spec" not in r or (job, r["rid"]) in done:
                continue
            done.add((job, r["rid"]))
            s, t, ex = r["spec"], r.get("test", {}) or {}, r.get("extras", {}) or {}
            row = {"job": job, "row": s.get("row"), "system": s.get("system"), "dataset": s.get("dataset"),
                   "backbone": s.get("backbone"), "seed": s.get("seed"), "current_code": r["rid"] == run_id(s),
                   "n_train": r.get("n_train"), "epochs": r.get("epochs_run"),
                   "macro_f1": _r(t.get("macro_f1")), "dev_best": _r(r.get("dev_best_macro_f1")),
                   "ece": _r(ex.get("ece")), "cvr_in": _r(ex.get("cvr_in_domain")), "cvr_probe": _r(ex.get("cvr_probe")),
                   "cvr_ood": _r(ex.get("cvr_out_of_domain")), "if": _r(ex.get("intervention_fidelity")),
                   "if_pairs": ex.get("if_pairs"), "comp": _r(ex.get("comprehensiveness"), 3),
                   "suff": _r(ex.get("sufficiency"), 3), "concept_f1": _r(r.get("concept_f1_test")),
                   "train_min": _r((r.get("timing") or {}).get("train_s", 0) / 60, 1),
                   "vn_concepts": (r.get("concept_supervision") or {}).get("source")}
            npz = p[:-5] + ".npz"
            if os.path.exists(npz):
                try:
                    P = np.load(npz)["P"].astype(np.float32)
                    if P.ndim == 2 and len(P):
                        if s.get("dataset") in ("uit-vsmec", "uit-vsfc"):
                            cnt = np.bincount(P.argmax(1), minlength=P.shape[1])
                            row["pred_classes_used"] = int((cnt > 0).sum())
                            row["top_class_share"] = _r(100 * cnt.max() / cnt.sum(), 1)
                        else:
                            row["mean_labels_ge_0.5"] = _r((P >= 0.5).sum(1).mean())
                except Exception:
                    pass
            rows.append(row)
    ov = pd.DataFrame(rows)
    errs = []
    finished = {k[1] for k in done}
    for p in sorted(glob.glob(os.path.join(RESULTS, "errors", "*.json"))):
        try:
            e = load_json(p)
        except Exception:
            continue
        s = e.get("spec", {})
        try:
            rid = run_id(s)
        except Exception:
            rid = None
        if rid in finished:
            continue  # fixed and re-run since
        tb = [l for l in str(e.get("error", "")).strip().splitlines() if l.strip()]
        where = [l.strip() for l in tb if l.strip().startswith("File ") and "/ocab/" in l]
        errs.append({"file": os.path.basename(p), "job": s.get("job"), "row": s.get("row"), "system": s.get("system"),
                     "dataset": s.get("dataset"), "error": tb[-1][:300] if tb else "",
                     "where": where[-1][-160:] if where else ""})
    er = pd.DataFrame(errs).drop_duplicates(subset=["job", "row", "dataset", "error"]) if errs else pd.DataFrame()
    return ov, er


def to_md(df):
    if df is None or len(df) == 0:
        return "_(chưa có kết quả)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


def bold_best(df, cols):
    df = df.copy()
    for c in cols:
        vals = [float(str(v).split(" ")[0].rstrip("*")) if str(v)[0].isdigit() else -1 for v in df[c]]
        if max(vals) > 0:
            i = int(np.argmax(vals))
            df.loc[df.index[i], c] = f"**{df.loc[df.index[i], c]}**"
    return df


def aggregate(budget="standard"):
    os.makedirs(TABLES, exist_ok=True)
    from .common import CODE_VERSION, LIB_VERSION, resources_version
    import datetime
    md = ["# Section 7 – kết quả tổng hợp\n",
          f"Tạo lúc {datetime.datetime.utcnow():%Y-%m-%d %H:%M} UTC · mã OCAB lib {LIB_VERSION} (code {CODE_VERSION}) · "
          f"ocab-resources {resources_version().get('resources_version')} · VN_CONCEPTS = `{os.environ.get('OCAB_VN_CONCEPTS', 'silver')}`\n",
          f"Ngân sách (budget) dùng để ánh xạ hàng: `{budget}`. Giá trị: trung bình ± độ lệch chuẩn qua các seed.\n"]
    tune = table_tune(budget)
    if tune is not None:
        tune.to_csv(os.path.join(TABLES, "tuning.csv"), index=False)
        md += ["## Tinh chỉnh siêu tham số (dev, UIT-VSMEC)\n", to_md(tune.head(12).round(2))]
    if budget == "ext":
        mlc = table_mlcheck(budget)
        if mlc is not None:
            mlc.to_csv(os.path.join(TABLES, "mlcheck.csv"), index=False)
            md += ["## Thiết lập cho bộ 28 nhãn (dev ViGoEmotions, seed 0)\n", to_md(mlc.round(2)),
                   f"\nĐã chọn: `{plan_mlsel()}`\n"]
        lrc = table_lrcheck(budget)
        if lrc is not None:
            lrc.to_csv(os.path.join(TABLES, "lrcheck.csv"), index=False)
            md += ["## Learning rate cho PhoBERT-large (FT, dev UIT-VSMEC)\n", to_md(lrc.assign(lr=lrc["lr"].map(lambda v: f"{v:g}")).round(2)),
                   f"\nĐã chọn: `{plan_best_lr()}`\n"]
    t11, sig = table_main(budget)
    t11.to_csv(os.path.join(TABLES, "table11_main.csv"), index=False); sig.to_csv(os.path.join(TABLES, "table11_significance.csv"), index=False)
    if budget == "ext":
        md += ["> **Budget `ext`** (một phiên ~10 giờ): UIT-VSMEC và UIT-VSFC 5 seed (0, 42, 123, 1234, 2025), ViGoEmotions và "
               "GoEmotions 3 seed; baseline dùng PhoBERT-base (GoEmotions: XLM-R-base); FT và OCAB có thêm bản PhoBERT-large trên "
               "UIT-VSMEC với learning rate chọn trên dev; CBM đọc logit khái niệm; siêu tham số OCAB chọn bằng 6 cấu hình × 2 seed; "
               "Bảng 12: 3 seed ở cả 10% và 100% dữ liệu; Hình 6: 6 hệ thống × 5 tỉ lệ × 2 seed. So sánh ý nghĩa: OCAB (PhoBERT-base) "
               "với các hệ thống base; OCAB (PhoBERT-large) với PhoBERT-large; GoEmotions: OCAB (XLM-R-base) với các hệ thống XLM-R-base.\n"]
    if budget == "core":
        md += ["> **Budget `core`** (kết quả sơ bộ, một phiên ~6 giờ): 3 seed (0, 42, 123); baseline dùng PhoBERT-base; FT và OCAB có thêm "
               "bản PhoBERT-large trên UIT-VSMEC; siêu tham số OCAB chọn bằng 6 cấu hình × 2 seed; Bảng 12: 10% dữ liệu 2 seed, "
               "100% dữ liệu 1 seed; Hình 6: 4 hệ thống × 5 tỉ lệ × 2 seed; Wilcoxon cần ≥ 5 seed nên chỉ báo bootstrap. "
               "So sánh ý nghĩa: OCAB (PhoBERT-base) với các hệ thống base; OCAB (PhoBERT-large) với PhoBERT-large.\n"]
    cols11 = [c for c in ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"] if (t11[c] != "–").any()] if len(t11) else []
    t11_show = t11[["System"] + cols11] if cols11 else t11
    md += ["## Table 11. Macro-F1 trên toàn bộ tập huấn luyện\n", to_md(bold_best(t11_show, cols11)),
           "\n### Kiểm định ý nghĩa (OCAB so với từng hệ thống; Holm theo từng bộ dữ liệu)\n", to_md(sig)]
    cur = table_curves(budget)
    cur.to_csv(os.path.join(TABLES, "fig6_learning_curves.csv"), index=False)
    md += ["## Fig. 6. Đường cong học (UIT-VSMEC)\n", "Hình: `fig6_learning_curves.png`\n\n", to_md(cur.round(2) if len(cur) else cur)]
    t12 = table_controls(budget); t12.to_csv(os.path.join(TABLES, "table12_controls.csv"), index=False)
    md += ["## Table 12. Đối chứng theo tầng ontology\n", to_md(t12)]
    t13 = table_consistency(budget); t13.to_csv(os.path.join(TABLES, "table13_consistency.csv"), index=False)
    _, ref_src = _ref_scores("uit-vsmec")
    md += ["## Table 13. Nhất quán, hiệu chỉnh, trung thực\n", to_md(t13),
           "\n_Mọi cột CVR dùng nhãn dự đoán dạng cứng (argmax): một câu vi phạm khi định nghĩa TBox của nhãn dự đoán (hoặc một tiên đề khái niệm) "
           f"có độ đúng < 0,5. CVR vs annotated appraisals: % câu test có nhãn appraisal ({ref_src or 'chưa có'}) mà nhãn dự đoán không được định nghĩa TBox "
           "hỗ trợ (s ≥ 0,5) khi đọc c từ nhãn appraisal – cùng một cách đọc cho mọi hệ thống; dòng Gold labels là mức sàn của chính nhãn gốc. "
           "CVR own concepts và IF chỉ có nghĩa với hệ thống có tầng khái niệm. Probe read-out: c đọc bằng probe tuyến tính huấn luyện "
           "trên nhãn yếu ABox._\n"]
    ab = abox_export(budget)
    if ab is not None:
        t14, summ = ab
        t14.to_csv(os.path.join(TABLES, "table14_abox_top.csv"), index=False, encoding="utf-8-sig")
        md += ["## Table 14. Evocation thay đổi nhiều nhất\n", to_md(t14), "\nTỉ lệ thay đổi ≥0,05 theo loại bằng chứng:\n", to_md(summ)]
    t15 = table_transfer(budget); t15.to_csv(os.path.join(TABLES, "table15_transfer.csv"), index=False)
    md += ["## Table 15. Chuyển giao ABox đã sửa\n", to_md(t15)]
    t16 = table_fewshot(budget); t16.to_csv(os.path.join(TABLES, "table16_fewshot.csv"), index=False)
    md += ["## Table 16. Few-shot tiếng Việt\n", to_md(t16)]
    tp = table_pretrain()
    if tp is not None:
        tp = tp.sort_values([c for c in ("TBox", "pretrain", "backbone", "seed") if c in tp.columns]).reset_index(drop=True)  # fixed order
        tp.to_csv(os.path.join(TABLES, "crowd_envent_pretrain.csv"), index=False)
        md += ["## crowd-enVENT: F1 khái niệm appraisal của tầng khái niệm sau tiền huấn luyện (Mục 6.4)\n", to_md(tp)]
    tc = table_concepts(budget)
    if tc is not None:
        tc.to_csv(os.path.join(TABLES, "concept_f1_vsmec.csv"), index=False)
        md += ["## F1 khái niệm appraisal tiếng Việt (200 câu test UIT-VSMEC)\n",
               "Tham chiếu `gold` = nhãn người tham chiếu (annotation/human_reference.json, hiện là người B); `silver` = nhãn LLM (Claude). Tính lại từ file .npz nên có thể "
               "cập nhật khi có nhãn người mà không cần huấn luyện lại.\n", to_md(tc)]
    ts = table_tbox_support()
    if ts is not None:
        ts.to_csv(os.path.join(TABLES, "tbox_support_vsmec_test.csv"), index=False)
        md += ["## TBox: tỉ lệ nhãn cảm xúc gốc được định nghĩa ủng hộ trên 200 câu test (nhãn người / silver)\n", to_md(ts)]
    tr = table_reference_robustness(budget)
    if tr is not None:
        tr.to_csv(os.path.join(TABLES, "human_reference_robustness.csv"), index=False)
        md += ["## Bảng 17. Độ bền theo tham chiếu: nhãn đã phân xử (tham chiếu chính), H1 = B, H2 = D, và phần đồng thuận\n", to_md(tr)]
    # lib 4.5: expert-revised TBox (TBox-R) – post-hoc re-reading (no retraining) and retraining sensitivity
    try:
        s1, s2 = table_tbox_support(), table_tbox_support(TBOX_R)
        if s1 is not None and s2 is not None:
            sv = pd.concat([s1.assign(TBox="v1"), s2.assign(TBox="TBox-R")], ignore_index=True)
            sv.to_csv(os.path.join(TABLES, "tbox_support_v1_vs_R.csv"), index=False)
            md += ["## TBox-R: tỉ lệ nhãn gốc được định nghĩa ủng hộ (200 câu test), TBox v1 và TBox-R\n", to_md(sv)]
        ph = table_tbox_posthoc(budget)
        if ph is not None:
            ph.to_csv(os.path.join(TABLES, "tbox_posthoc_cvr.csv"), index=False)
            md += ["## TBox-R: đọc lại mọi hệ thống theo TBox-R (không huấn luyện lại)\n", to_md(ph)]
        tsn = table_tbox_sensitivity(budget)
        if tsn is not None:
            tsn.to_csv(os.path.join(TABLES, "tbox_sensitivity_main.csv"), index=False)
            md += ["## TBox-R: OCAB huấn luyện lại với TBox đã được chuyên gia sửa (UIT-VSMEC, cùng seed và thiết lập)\n", to_md(tsn),
                   "\n_Δ: Macro-F1 TBox-R trừ TBox v1, ghép cặp theo seed; CI và p (bootstrap) ghép cặp theo câu test; p (Wilcoxon) qua seed. "
                   "CVR annot (TBox-R) không so sánh trực tiếp được với CVR annot (v1 TBox) vì TBox-R ít ràng buộc hơn (Other không có định nghĩa)._\n"]
        tfs = table_tbox_fewshot(budget)
        if tfs is not None:
            tfs.to_csv(os.path.join(TABLES, "tbox_sensitivity_fewshot.csv"), index=False)
            md += ["## TBox-R: few-shot (ánh xạ crowd-enVENT đã sửa)\n", to_md(tfs)]
    except Exception as e:
        log("Bảng TBox-R bỏ qua:", repr(e)[:300])
    te = table_errsig(budget)
    if te is not None:
        te.to_csv(os.path.join(TABLES, "errsig_axiom_violations.csv"), index=False)
        md += ["## Bảng 18 (bài v10). Vi phạm tiên đề và lỗi dự đoán (UIT-VSMEC)\n", to_md(te)]
    tl = table_llm(budget); tl.to_csv(os.path.join(TABLES, "section7_7_llm.csv"), index=False)
    md += ["## Mục 7.7. So sánh với LLM\n", to_md(tl)]
    ov, er = runs_overview()
    ov.to_csv(os.path.join(TABLES, "table00_runs_overview.csv"), index=False)
    er.to_csv(os.path.join(TABLES, "errors_overview.csv"), index=False)
    md += ["## Tổng quan các run đã xong (mọi job, mọi budget)\n",
           "Chi tiết từng run: `table00_runs_overview.csv` (Macro-F1, CVR, ECE, IF, ERASER, số lớp được dự đoán, thời gian).\n"]
    if len(ov):
        cnt = ov.groupby(["job", "dataset"]).size().reset_index(name="runs")
        md += [to_md(cnt)]
        sm = ov[ov.job == "smoke"]
        if len(sm):
            cols = [c for c in ["row", "dataset", "backbone", "macro_f1", "cvr_in", "cvr_probe", "cvr_ood", "ece", "if", "if_pairs",
                                "comp", "suff", "pred_classes_used", "top_class_share", "mean_labels_ge_0.5", "current_code"] if c in sm]
            md += ["\n### Run smoke\n", to_md(sm[cols])]
    if len(er):
        md += [f"\n**Cảnh báo:** có {len(er)} run lỗi chưa được chạy lại thành công (chi tiết: `errors_overview.csv`).\n",
               to_md(er[["job", "row", "dataset", "error"]])]
    open(os.path.join(TABLES, "section7_tables.md"), "w", encoding="utf-8").write("\n".join(md))
    log("Đã ghi", os.path.join(TABLES, "section7_tables.md"))
    return "\n".join(md)
