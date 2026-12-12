"""Agreement between the two TBox experts (N1, N2) on the 39 questions of the TBox review form."""
import sys, json
import numpy as np, pandas as pd

VMAP = {"Đồng ý": "agree", "Cần sửa": "revise", "Không đồng ý": "disagree", "Không chắc": "unsure",
        "agree": "agree", "revise": "revise", "disagree": "disagree", "unsure": "unsure"}
ORD = {"agree": 0, "revise": 1, "disagree": 2}
SEC = {"A": "A. Emotion definitions", "B": "B. Dataset labels", "C": "C. Subsumptions", "D": "D. Disjointness",
       "E": "E. Appraisal concepts", "F": "F. Binarisation rule"}


def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def ac1(a, b):  # Gwet's AC1 (robust to skewed marginals)
    cats = sorted(set(a) | set(b)); n = len(a); q = len(cats)
    po = np.mean([x == y for x, y in zip(a, b)])
    pi = {c: (a.count(c) + b.count(c)) / (2 * n) for c in cats}
    pe = sum(p * (1 - p) for p in pi.values()) / (q - 1) if q > 1 else 0
    return (po - pe) / (1 - pe)


def kalpha(a, b, metric="nominal"):
    vals = sorted(set(a) | set(b))
    if metric == "ordinal":
        vals = sorted(vals, key=lambda v: ORD[v])
    idx = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1; o[idx[y], idx[x]] += 1
    nc = o.sum(1); n = nc.sum()
    def d(i, j):
        if metric == "nominal":
            return float(i != j)
        lo, hi = min(i, j), max(i, j)
        return (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
    Do = sum(o[i, j] * d(i, j) for i in range(len(vals)) for j in range(len(vals)))
    De = sum(nc[i] * nc[j] * d(i, j) for i in range(len(vals)) for j in range(len(vals))) / (n - 1)
    return 1 - Do / De if De > 0 else np.nan


def boot(f, a, b, B=5000, seed=0):
    r = np.random.RandomState(seed); n = len(a); out = []
    for _ in range(B):
        i = r.randint(0, n, n)
        v = f([a[k] for k in i], [b[k] for k in i])
        if not np.isnan(v):
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def main(f1, f2, outdir):
    A = pd.read_csv(f1, encoding="utf-8-sig"); B = pd.read_csv(f2, encoding="utf-8-sig")
    assert (A.item_id == B.item_id).all() and (A.question == B.question).all()
    d = A[["item_id", "question", "axiom_current"]].copy()
    d["sec"] = d.item_id.str[0]
    d["q"] = np.where(d.duplicated("item_id", keep=False), np.where(d.question.str.startswith("Định nghĩa"), "gloss", "mapping"), "item")
    d["N1"] = A.verdict.map(VMAP); d["N2"] = B.verdict.map(VMAP)
    d["N1_prop"] = A.axiom_proposed; d["N2_prop"] = B.axiom_proposed
    d["N1_comment"] = A.comment; d["N2_comment"] = B.comment
    chg = lambda v: "change" if v in ("revise", "disagree") else v
    d["N1_bin"] = d.N1.map(chg); d["N2_bin"] = d.N2.map(chg)
    d["status"] = np.select([(d.N1 == "agree") & (d.N2 == "agree"), (d.N1_bin == "change") & (d.N2_bin == "change")],
                            ["both accept", "both change"], "split")
    rows = []
    for name, g in [("All questions", d)] + [(SEC[s], g) for s, g in d.groupby("sec")]:
        a, b = list(g.N1), list(g.N2); ab, bb = list(g.N1_bin), list(g.N2_bin)
        rows.append({"subset": name, "n": len(g), "exact agreement (%)": round(100 * np.mean([x == y for x, y in zip(a, b)]), 1),
                     "accept/change agreement (%)": round(100 * np.mean([x == y for x, y in zip(ab, bb)]), 1),
                     "both accept": int((g.status == "both accept").sum()), "both change": int((g.status == "both change").sum()),
                     "split": int((g.status == "split").sum())})
    tab = pd.DataFrame(rows)
    a, b = list(d.N1), list(d.N2); ab, bb = list(d.N1_bin), list(d.N2_bin)
    coef = {"cohen_kappa_3cat": kappa(a, b), "cohen_kappa_3cat_ci": list(boot(kappa, a, b)),
            "alpha_nominal_3cat": kalpha(a, b), "alpha_ordinal_3cat": kalpha(a, b, "ordinal"),
            "alpha_ordinal_ci": list(boot(lambda x, y: kalpha(x, y, "ordinal"), a, b)),
            "gwet_ac1_3cat": ac1(a, b),
            "cohen_kappa_bin": kappa(ab, bb), "cohen_kappa_bin_ci": list(boot(kappa, ab, bb)), "gwet_ac1_bin": ac1(ab, bb),
            "confusion": pd.crosstab(d.N1, d.N2).to_dict(),
            "marginals": {"N1": d.N1.value_counts().to_dict(), "N2": d.N2.value_counts().to_dict()}}
    coef = json.loads(json.dumps(coef, default=float))
    d.to_csv(f"{outdir}/tbox_review_merged.csv", index=False, encoding="utf-8-sig")
    tab.to_csv(f"{outdir}/tbox_review_agreement.csv", index=False, encoding="utf-8-sig")
    json.dump(coef, open(f"{outdir}/tbox_review_agreement.json", "w"), indent=1, ensure_ascii=False)
    print(tab.to_string(index=False)); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in coef.items()}, ensure_ascii=False, indent=0))
    print(pd.crosstab(d.N1, d.N2, margins=True))
    print(d[["item_id", "q", "N1", "N2", "status"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
