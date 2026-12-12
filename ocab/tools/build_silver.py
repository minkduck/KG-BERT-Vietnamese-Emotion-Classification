"""Turn the compact LLM annotation codes into annotator / silver files and check them against the gold emotions.

Usage: python3 build_silver.py CODES_DIR RESOURCES_DIR

Code format, one line per item (item n = row n of annotation/annotator_template.csv, 1-based):
    n APPRAISALS VALENCE [INTENSITY]
    APPRAISALS: P=Pleasantness U=Unpleasantness G=GoalObstruction F=Unfairness D=Dangerousness
                L=LowPredictability S=Suddenness X=Unpredictability O=Loss; "?X" = unsure -> blank
    VALENCE: + (Pos=1) | - (Neg=1) | 0 (Pos=Neg=0)
    INTENSITY: 1/2/3 -> Low/Medium/HighIntensity=1 (others 0); absent -> all three 0
Unlisted appraisals are 0. The annotator saw only the text (gold emotions were not opened before all 800 were coded).

Second pass (u_rev_*.txt, lines "n 1|0|?"): Unpleasantness re-decided for every item first coded U or ?U, with the
narrow, theory-aligned reading used by the VEO-A ABox/TBox (intrinsic aversion: gross, dirty, repulsive, contemptible,
"ngứa mắt"), not "any negative event". This pass was made after a TBox check showed the broad reading made
Disgust = Neg AND Unpleasantness true for most Anger/Sadness items. The first-pass labels are kept as *_v1_broadU.csv.
"""
import glob, json, os, sys

import numpy as np
import pandas as pd

CODE = {"P": "Pleasantness", "U": "Unpleasantness", "G": "GoalObstruction", "F": "Unfairness", "D": "Dangerousness",
        "L": "LowPredictability", "S": "Suddenness", "X": "Unpredictability", "O": "Loss"}
APPR = list(CODE.values())
INT = {"1": "LowIntensity", "2": "MediumIntensity", "3": "HighIntensity"}
ANNOTATOR_NOTE = "LLM annotator (Claude Opus 5.5), text only; ? = unsure -> blank"


def parse(lines, n_items):
    rows = {}
    for ln in lines:
        tok = ln.split()
        if not tok:
            continue
        n = int(tok[0]); r = {c: 0.0 for c in APPR}
        r.update({"Pos": 0.0, "Neg": 0.0, "LowIntensity": 0.0, "MediumIntensity": 0.0, "HighIntensity": 0.0})
        val = None
        for t in tok[1:]:
            if t in ("+", "-", "0"):
                assert val is None, ln
                val = t
            elif t in INT:
                assert val is not None, ln
                r[INT[t]] = 1.0
            elif t.startswith("?") and t[1:] in CODE:
                r[CODE[t[1:]]] = np.nan
            elif t in CODE:
                r[CODE[t]] = 1.0
            else:
                raise ValueError(f"bad token {t!r} in line {ln!r}")
        assert val is not None, ln
        r["Pos"], r["Neg"] = float(val == "+"), float(val == "-")
        assert n not in rows, f"duplicate item {n}"
        rows[n] = r
    assert sorted(rows) == list(range(1, n_items + 1)), "missing items"
    return rows


def apply_u_revision(lines, rows):
    rev = {}
    for ln in lines:
        t = ln.split()
        if t:
            rev[int(t[0])] = {"1": 1.0, "0": 0.0, "?": np.nan}[t[1]]
    coded_u = {n for n, r in rows.items() if r["Unpleasantness"] == 1 or np.isnan(r["Unpleasantness"])}
    assert coded_u == set(rev), f"revision must cover exactly the U/?U items: missing {sorted(coded_u - set(rev))[:10]}, extra {sorted(set(rev) - coded_u)[:10]}"
    out = {n: dict(r) for n, r in rows.items()}
    for n, v in rev.items():
        out[n]["Unpleasantness"] = v
    return out


def consistency(silver, key, tb, concepts):
    m = silver.merge(key, on="item_id")
    labels = tb["dataset_labels"]["uit-vsmec"]["labels"]
    forms = tb["dataset_labels"]["uit-vsmec"]["formulas"]
    recs = []
    for _, r in m.iterrows():
        c = {k: (0.5 if pd.isna(r[k]) else float(r[k])) for k in concepts}
        E = {e: fz(f, c, {}) for e, f in tb["definitions"].items()}
        s = {l: fz(forms[l], c, E) for l in labels}
        top = max(s.values())
        ties = [l for l in labels if abs(s[l] - top) < 1e-9]
        recs.append({"item_id": r.item_id, "split": r.split, "gold": r.gold_emotion, "score_gold": s[r.gold_emotion],
                     "tbox_top": "|".join(ties), "gold_in_top": r.gold_emotion in ties,
                     "gold_unique_top": ties == [r.gold_emotion], **{f"s_{l}": round(s[l], 3) for l in labels}})
    ck = pd.DataFrame(recs)
    summ = ck.groupby("gold").agg(n=("item_id", "size"), satisfied_ge_0_5=("score_gold", lambda x: 100 * (x >= 0.5).mean()),
                                  gold_in_top=("gold_in_top", lambda x: 100 * x.mean()),
                                  gold_unique_top=("gold_unique_top", lambda x: 100 * x.mean())).round(1)
    summ.loc["ALL"] = [len(ck), round(100 * (ck.score_gold >= 0.5).mean(), 1), round(100 * ck.gold_in_top.mean(), 1),
                       round(100 * ck.gold_unique_top.mean(), 1)]
    # macro-F1 of the crisp TBox read-out (unique top only; ties and no-top count as errors)
    pred = ck.tbox_top.where(~ck.tbox_top.str.contains(r"\|"), "tie")
    f1s = []
    for l in labels:
        tp = ((pred == l) & (ck.gold == l)).sum(); fp = ((pred == l) & (ck.gold != l)).sum(); fn = ((pred != l) & (ck.gold == l)).sum()
        f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return ck, summ, round(100 * float(np.mean(f1s)), 1), pd.crosstab(ck.gold, pred)


def fz(f, c, E):
    op = f[0]
    if op == "C":
        return c[f[1]]
    if op == "E":
        return E[f[1]]
    if op == "not":
        return 1 - fz(f[1], c, E)
    if op == "and":
        v = 1.0
        for g in f[1:]:
            v *= fz(g, c, E)
        return v
    if op == "or":
        v = 0.0
        for g in f[1:]:
            x = fz(g, c, E); v = v + x - v * x
        return v
    raise KeyError(op)


def main(codes_dir, res):
    tb = json.load(open(os.path.join(res, "tbox", "tbox.json"), encoding="utf-8"))
    concepts = tb["concepts"]
    ann = os.path.join(res, "annotation")
    tpl = pd.read_csv(os.path.join(ann, "annotator_template.csv"))
    lines = []
    for p in sorted(glob.glob(os.path.join(codes_dir, "b*.txt"))):
        lines += open(p, encoding="utf-8").read().splitlines()
    rows_v1 = parse(lines, len(tpl))
    rlines = []
    for p in sorted(glob.glob(os.path.join(codes_dir, "u_rev_*.txt"))):
        rlines += open(p, encoding="utf-8").read().splitlines()
    rows = apply_u_revision(rlines, rows_v1) if rlines else rows_v1
    key = pd.read_csv(os.path.join(ann, "sample_key.csv"))
    report = {}
    for tag, rr in (("v1_broadU", rows_v1), ("final", rows)):
        lab = pd.DataFrame([rr[i + 1] for i in range(len(tpl))])[concepts]
        silver = pd.concat([tpl[["item_id"]], lab], axis=1)
        ck, summ, f1, cm = consistency(silver, key, tb, concepts)
        report[tag] = {"positives_per_concept": {c: int((silver[c] == 1).sum()) for c in concepts},
                       "blank_(unsure)_per_concept": {c: int(silver[c].isna().sum()) for c in concepts},
                       "tbox_consistency_by_gold_emotion": summ.reset_index().to_dict("records"),
                       "tbox_readout_macro_f1_unique_top": f1}
        print(f"== {tag}: TBox read-out Macro-F1 (unique top) = {f1}"); print(summ.to_string()); print(cm.to_string())
        if tag == "v1_broadU":
            silver.to_csv(os.path.join(ann, "vsmec_appraisal_silver_v1_broadU.csv"), index=False, encoding="utf-8-sig")
            continue
        out = pd.concat([tpl[["item_id", "text"]], lab], axis=1)
        out["ghi_chu"] = ANNOTATOR_NOTE
        out.to_csv(os.path.join(ann, "annotator_C_claude.csv"), index=False, encoding="utf-8-sig")
        silver.to_csv(os.path.join(ann, "vsmec_appraisal_silver.csv"), index=False, encoding="utf-8-sig")
        ck.to_csv(os.path.join(ann, "silver_vs_gold_emotion.csv"), index=False, encoding="utf-8-sig")
        cm.to_csv(os.path.join(ann, "silver_tbox_confusion.csv"), encoding="utf-8-sig")
        vmap = tb["dataset_labels"]["uit-vsmec"]["valence"]
        vv = silver.merge(key, on="item_id"); vv["gv"] = vv.gold_emotion.map(vmap)
        report["final"]["valence_agreement"] = {
            "Neg_gold_with_Neg=1_%": round(100 * (vv[vv.gv == "Neg"].Neg == 1).mean(), 1),
            "Pos_gold_with_Pos=1_%": round(100 * (vv[vv.gv == "Pos"].Pos == 1).mean(), 1),
            "Other_gold_with_no_valence_%": round(100 * (vv[vv.gold_emotion == "Other"][["Pos", "Neg"]].sum(axis=1) == 0).mean(), 1)}
        print(report["final"]["valence_agreement"])
    report["n_items"] = len(tpl)
    report["annotator"] = ANNOTATOR_NOTE
    json.dump(report, open(os.path.join(ann, "silver_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(ann, "llm_annotation_codes.txt"), "w", encoding="utf-8") as f:
        f.write(__doc__.split("Code format")[1].strip() + "\n\n# first pass\n" + "\n".join(l for l in lines if l.strip())
                + "\n\n# second pass: Unpleasantness (narrow reading)\n" + "\n".join(l for l in rlines if l.strip()) + "\n")
    # blank sheet with only the 200 test items, for an independent human annotator (no pre-filled labels: avoids anchoring)
    test_ids = key.loc[key.split == "test", "item_id"]
    tpl[tpl.item_id.isin(test_ids)].to_csv(os.path.join(ann, "annotator_template_test200.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
