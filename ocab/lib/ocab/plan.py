"""Experiment plans for every subsection of Section 7 (Tables 11-16, Fig. 6)."""
import glob, itertools, json, os, random

from .common import RESULTS, load_json, run_id

SEEDS10 = [0, 42, 123, 1234, 2025, 7, 99, 314, 2718, 31415]

# row label in the manuscript -> spec fields
MAIN_ROWS = [
    ("PhoBERT-base-v2 (segmented)", dict(system="ft", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("PhoBERT-large (segmented)", dict(system="ft", backbone="phobert-large"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("ViSoBERT", dict(system="ft", backbone="visobert"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("XLM-R-large", dict(system="ft", backbone="xlmr-large"), ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]),
    ("Flat lexicon concatenation", dict(system="lexflat", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("RawGate (segmented input)", dict(system="rawgate", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("Semantic loss", dict(system="semloss", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]),
    ("Fuzzy loss", dict(system="fuzzyloss", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]),
    ("CBM, same concepts", dict(system="cbm", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("CB-LLM-style bottleneck", dict(system="cbllm", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("OCAB (PhoBERT-large)", dict(system="ocab", backbone="VNB"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("OCAB (XLM-R-large)", dict(system="ocab", backbone="xlmr-large"), ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]),
]
TEN_SEED_ROWS = {"PhoBERT-large (segmented)", "OCAB (PhoBERT-large)", "OCAB (XLM-R-large)"}

# "core" budget: the smallest set of runs that fills the paper's main tables in one ~6-hour session on 2 x T4.
# Baselines use PhoBERT-base; FT and OCAB are also run with PhoBERT-large on UIT-VSMEC (the headline comparison).
CORE_MAIN_ROWS = [
    ("PhoBERT-base-v2 (segmented)", dict(system="ft", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("PhoBERT-large (segmented)", dict(system="ft", backbone="phobert-large"), ["uit-vsmec"]),
    ("ViSoBERT", dict(system="ft", backbone="visobert"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("Flat lexicon concatenation (PhoBERT-base)", dict(system="lexflat", backbone="phobert-base"), ["uit-vsmec"]),
    ("RawGate (PhoBERT-base)", dict(system="rawgate", backbone="phobert-base"), ["uit-vsmec"]),
    ("Semantic loss (PhoBERT-base)", dict(system="semloss", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("Fuzzy loss (PhoBERT-base)", dict(system="fuzzyloss", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("CBM, same concepts (PhoBERT-base)", dict(system="cbm", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("CB-LLM-style bottleneck (PhoBERT-base)", dict(system="cbllm", backbone="phobert-base"), ["uit-vsmec"]),
    ("OCAB (PhoBERT-base)", dict(system="ocab", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("OCAB (PhoBERT-large)", dict(system="ocab", backbone="phobert-large"), ["uit-vsmec"]),
]
CORE_CURVE_ROWS = {"PhoBERT", "CBM", "OCAB-Zero", "OCAB"}

# "ext" budget: one ~10-hour session on 2 x T4 (Section 7 in full, base backbones + PhoBERT-large on UIT-VSMEC)
EXT_MAIN_ROWS = [
    ("PhoBERT-base-v2 (segmented)", dict(system="ft", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("PhoBERT-large (segmented)", dict(system="ft", backbone="phobert-large"), ["uit-vsmec"]),
    ("ViSoBERT", dict(system="ft", backbone="visobert"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("Flat lexicon concatenation (PhoBERT-base)", dict(system="lexflat", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("RawGate (PhoBERT-base)", dict(system="rawgate", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("Semantic loss (PhoBERT-base)", dict(system="semloss", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("Fuzzy loss (PhoBERT-base)", dict(system="fuzzyloss", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("CBM, same concepts (PhoBERT-base)", dict(system="cbm", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("CB-LLM-style bottleneck (PhoBERT-base)", dict(system="cbllm", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc"]),
    ("OCAB (PhoBERT-base)", dict(system="ocab", backbone="phobert-base"), ["uit-vsmec", "uit-vsfc", "vigoemotions"]),
    ("OCAB (PhoBERT-large)", dict(system="ocab", backbone="phobert-large"), ["uit-vsmec"]),
    ("XLM-R-base", dict(system="ft", backbone="xlmr-base"), ["goemotions"]),
    ("Semantic loss (XLM-R-base)", dict(system="semloss", backbone="xlmr-base"), ["goemotions"]),
    ("Fuzzy loss (XLM-R-base)", dict(system="fuzzyloss", backbone="xlmr-base"), ["goemotions"]),
    ("CBM, same concepts (XLM-R-base)", dict(system="cbm", backbone="xlmr-base"), ["goemotions"]),
    ("OCAB (XLM-R-base)", dict(system="ocab", backbone="xlmr-base"), ["goemotions"]),
]
EXT_SEEDS = {"uit-vsmec": 10, "uit-vsfc": 5, "vigoemotions": 3, "goemotions": 3}  # UIT-VSMEC: 5 -> 10 seeds (lib 4.1)
LR_GRID = [1e-5, 2e-5, 3e-5]  # encoder learning rate for PhoBERT-large, chosen on UIT-VSMEC dev (job lrcheck)


def main_rows(budget):
    return {"core": CORE_MAIN_ROWS, "ext": EXT_MAIN_ROWS}.get(budget, MAIN_ROWS)


def best_lr():
    """Learning rate for large backbones chosen by the lrcheck job ({} if not run)."""
    for p in [os.path.join(RESULTS, "lrcheck", "best_lr.json")] + glob.glob("/kaggle/input/**/results/lrcheck/best_lr.json", recursive=True):
        if os.path.exists(p):
            return json.load(open(p))
    return {}


MLSEL_FILE = "mlsel2.json"  # lib 4.3: grid extended with the gated multi-label head -> new selection file (mlsel.json of
                            # the finish session, additive head only, is kept for the record but no longer used)


def best_mlsel():
    """Settings for the 28-label datasets chosen by mlcheck ({} if not run)."""
    for p in [os.path.join(RESULTS, "mlcheck", MLSEL_FILE)] + glob.glob(f"/kaggle/input/**/results/mlcheck/{MLSEL_FILE}", recursive=True):
        if os.path.exists(p):
            return json.load(open(p))
    return {}


MULTI = ("vigoemotions", "goemotions")
MLCHECK_GRID = {"ocab": [dict(rho=2.0, beta=2.0), dict(rho=4.0, beta=2.0), dict(rho=8.0, beta=2.0), dict(rho=8.0, beta=1.0),
                         dict(ml_head="gate", beta=2.0), dict(ml_head="gate", beta=1.0)],  # gate: lib 4.3 (models.OCAB)
                "semloss": [dict(lam_con=0.5), dict(lam_con=0.1), dict(lam_con=0.02)],
                "fuzzyloss": [dict(lam_con=0.5), dict(lam_con=0.1), dict(lam_con=0.02)]}


def _apply_mlsel(s, sel):
    """Use the 28-label settings for OCAB / semantic / fuzzy loss on ViGoEmotions and GoEmotions. Keys equal to the
    current value are not added, so a run whose setting does not change keeps its run id."""
    if s["dataset"] not in MULTI or s["system"] not in sel or s["job"] == "mlcheck":
        return s
    s = dict(s)
    for k, v in sel[s["system"]].items():
        cur = s.get(k, {"lam_con": 0.5, "ml_head": "additive"}.get(k))
        if cur != v:
            s[k] = v
    return s


def needs_mlsel(s):
    return s["dataset"] in MULTI and s["system"] in MLCHECK_GRID and s["job"] != "mlcheck"


def skipped_datasets():
    return {d for d in os.environ.get("OCAB_SKIP_DATASETS", "").split(",") if d}

CONTROL_ROWS = [
    ("OCAB", {}),
    ("OCAB-Zero", dict(lam_c=0.0, lam_ax=0.0, lam_s=0.0)),
    ("ABox-shuffled", dict(abox_shuffle=True)),
    ("TBox-shuffled", dict(tbox="shuffled")),
    ("Random axioms", dict(tbox="random")),
    ("– emotion definitions", dict(drop=["definitions"])),
    ("– appraisal–valence subsumptions", dict(drop=["subsumptions"])),
    ("– disjointness", dict(drop=["disjointness"])),
    ("Łukasiewicz semantics", dict(tnorm="lukasiewicz")),
    ("No residual (ρ = 0)", dict(rho=0.0)),
    ("Frozen ABox (λs = 0)", dict(freeze_abox=True, lam_s=0.0)),
]
CURVE_ROWS = [
    ("PhoBERT", dict(system="ft")), ("CBM", dict(system="cbm")), ("Fuzzy loss", dict(system="fuzzyloss")),
    ("OCAB-Zero", dict(system="ocab", lam_c=0.0, lam_ax=0.0, lam_s=0.0)),
    ("TBox-shuffled", dict(system="ocab", tbox="shuffled")), ("OCAB", dict(system="ocab")),
]
FEWSHOT_ROWS = [
    ("XLM-R-large, direct fine-tuning", dict(system="ft")),
    ("XLM-R-large, label-name mapping", dict(system="ft", pretrain="crowd_ft")),
    ("OCAB without English appraisal pre-training", dict(system="ocab")),
    ("OCAB with English appraisal pre-training (crowd-enVENT)", dict(system="ocab", pretrain="crowd_ocab")),
    ("OCAB, Other mapped to Neutral", dict(system="ocab", pretrain="crowd_ocab", other_mode="neutral")),
    ("OCAB, Other as fuzzy complement (Eq. (18))", dict(system="ocab", pretrain="crowd_ocab")),
]

BUDGETS = {
    # seeds_main, seeds_other, VN backbone, backbone for curves/controls/tuning, few-shot backbone
    "paper": dict(s10=10, s5=10, sc=5, VNB="phobert-large", CB="phobert-large", FB="xlmr-large", tune=24, tune_seeds=5, xl="xlmr-large"),
    "standard": dict(s10=10, s5=5, sc=5, VNB="phobert-large", CB="phobert-base", FB="xlmr-large", tune=12, tune_seeds=3, xl="xlmr-large"),
    "lite": dict(s10=3, s5=3, sc=3, VNB="phobert-base", CB="phobert-base", FB="xlmr-base", tune=6, tune_seeds=2, xl="xlmr-base"),
    "core": dict(s10=3, s5=3, sc=2, VNB="phobert-base", CB="phobert-base", FB="xlmr-base", tune=6, tune_seeds=2, xl="xlmr-base"),
    "ext": dict(s10=5, s5=5, sc=3, VNB="phobert-base", CB="phobert-base", FB="xlmr-base", tune=6, tune_seeds=2, xl="xlmr-base"),
}

# rough minutes per epoch on one T4 (base model, fp16); large models ~3x. Only for planning.
# calibrated on the smoke runs of 02/12/2026 (PhoBERT-base, ~7 updates/s, batch 32, length 128) plus dev evaluation
MIN_PER_EPOCH = {"uit-vsmec": 0.5, "uit-vsfc": 0.95, "vigoemotions": 1.4, "goemotions": 3.3, "crowd-envent": 0.8}
TIME_FACTOR = 0.65  # the core session of 02/12/2026 needed ~55% of the estimated time (early stopping); kept a margin


def best_hparams():
    p = os.path.join(RESULTS, "tune", "best_hparams.json")
    if os.path.exists(p):
        return {k: v for k, v in load_json(p).items() if k in ("lam_c", "lam_ax", "rho", "beta", "lam_s", "lam_r")}
    for d in [x for x in __import__("glob").glob("/kaggle/input/**/results/tune/best_hparams.json", recursive=True)]:
        return {k: v for k, v in load_json(d).items() if k in ("lam_c", "lam_ax", "rho", "beta", "lam_s", "lam_r")}
    return {}


def _bb(b, B):
    if b == "VNB":
        return B["VNB"]
    if b == "xlmr-large":
        return B["xl"]
    return b


def plan(job, budget="standard", datasets=None):
    """Return the run specs of one job. Env OCAB_EXTRA (JSON) is merged into every spec, e.g. {"bs": 8, "accum": 4}."""
    if job == "core":
        return plan_core(budget if budget == "core" else "core")
    if job == "ext":
        return plan_ext("ext")
    if job == "final":
        return plan_final("ext")
    if job == "finish":
        return plan_finish("ext")
    if job == "tbox_expert":
        return plan_tbox_expert("ext")
    extra = json.loads(os.environ.get("OCAB_EXTRA", "{}") or "{}")
    specs = [{**s, **extra} for s in _plan(job, budget, datasets)]
    if budget == "ext":  # large backbones use the learning rate chosen by lrcheck
        lr = best_lr().get("phobert-large")
        if lr:
            specs = [dict(s, lr=lr) if s["backbone"] == "phobert-large" and s["job"] != "lrcheck" and "lr" not in s else s for s in specs]
        sel = best_mlsel()
        if sel:
            specs = [_apply_mlsel(s, sel) for s in specs]
    skip = skipped_datasets()
    specs = [s for s in specs if s["dataset"] not in skip]
    for s in specs:
        s["_key"] = spec_key(s)
    # Vietnamese concept supervision (silver = default, not written into the spec so the run ids of other datasets never change)
    vn = os.environ.get("OCAB_VN_CONCEPTS", "silver") or "silver"
    if vn != "silver":
        specs = [{**s, "vn_concepts": vn} if s["dataset"] == "uit-vsmec" else s for s in specs]
    return specs


def spec_key(s):
    """Identity of a planned run that does not depend on the tuned hyper-parameters."""
    return "|".join(str(s.get(k)) for k in ("job", "row", "dataset", "backbone", "seed", "frac", "kshot"))


def plan_core(budget="core"):
    """One priority-ordered queue for the core session: tuning first, then the runs the paper needs most.

    OCAB runs that need the tuned hyper-parameters are marked _needs_hp when tuning has not finished yet; the workers
    run other work meanwhile and pick them up (re-planned with the tuned values) as soon as best_hparams.json exists."""
    have_hp = bool(best_hparams())
    tune = plan("tune", budget)
    main = plan("main", budget)
    ctrl = plan("controls", budget)
    curv = plan("curves", budget)
    def pick(specs, ds=None, systems=None, backbone=None):
        return [s for s in specs if (ds is None or s["dataset"] == ds) and (systems is None or s["system"] in systems)
                and (backbone is None or s["backbone"] == backbone)]
    order = []
    order += tune
    order += pick(main, "uit-vsmec", {"ocab"}, "phobert-large") + pick(main, "uit-vsmec", {"ocab"}, "phobert-base")
    order += pick(main, "uit-vsmec", {"ft"}, "phobert-large") + pick(main, "uit-vsmec", {"ft"}, "phobert-base")
    order += pick(main, "uit-vsmec", {"ft"}, "visobert")
    order += pick(main, "uit-vsmec", {"cbm", "fuzzyloss", "semloss", "cbllm", "lexflat", "rawgate"})
    order += sorted(ctrl, key=lambda s: (s["frac"] != 0.10, s["seed"]))  # 10% runs are cheap, then 100% for CVR/IF
    order += curv
    order += pick(main, "uit-vsfc", {"ocab"}) + pick(main, "uit-vsfc", {"ft", "cbm", "fuzzyloss", "semloss"})
    order += pick(main, "vigoemotions", {"ocab"}) + pick(main, "vigoemotions", {"ft"})
    seen, out = set(), []
    for s in order:
        if s["_key"] in seen:
            continue
        seen.add(s["_key"])
        s = dict(s, _budget=budget)
        if s["system"] == "ocab" and s["job"] != "tune" and not have_hp:
            s["_needs"] = ["hp"]
        out.append(s)
    return out


def plan_ext(budget="ext"):
    """Priority queue for one ~10-hour session. Specs that need a selection made earlier in the same session carry
    _needs (hp: OCAB hyper-parameters from tune; lr: PhoBERT-large learning rate from lrcheck; theta: revised ABox
    exported from the OCAB (PhoBERT-large) UIT-VSMEC runs); the workers resolve them when the selection exists."""
    have_hp, have_lr = bool(best_hparams()), bool(best_lr())
    theta = os.path.join(RESULTS, "abox", "theta_revised_all.npy")
    P = {j: plan(j, budget) for j in ["tune", "lrcheck", "main", "controls", "curves", "fewshot", "abox_transfer"]}

    def pick(specs, ds=None, systems=None, backbone=None):
        return [s for s in specs if (ds is None or s["dataset"] == ds) and (systems is None or s["system"] in systems)
                and (backbone is None or s["backbone"] == backbone)]
    M = P["main"]
    order = P["tune"] + P["lrcheck"]
    order += pick(M, "uit-vsmec", {"ocab"}, "phobert-base") + pick(M, "uit-vsmec", {"ft"}, "phobert-base")
    order += pick(M, "uit-vsmec", {"ocab"}, "phobert-large") + pick(M, "uit-vsmec", {"ft"}, "phobert-large")
    order += pick(M, "uit-vsmec", {"cbm", "fuzzyloss", "semloss", "cbllm", "lexflat", "rawgate"}) + pick(M, "uit-vsmec", {"ft"}, "visobert")
    order += sorted(P["controls"], key=lambda s: (s["seed"], s["frac"]))
    order += pick(M, "uit-vsfc")
    order += pick(M, "vigoemotions")
    order += sorted(P["curves"], key=lambda s: s["seed"])
    order += [{k: v for k, v in s.items() if k != "shard_key"} for s in P["fewshot"]]
    tr = P["abox_transfer"]
    if not os.path.exists(theta):  # placeholders for the revised-ABox rows, resolved once the export exists
        tr = tr + [dict(s, row="Revised ABox (all changes)", theta_path=theta) for s in tr if s["row"] == "Original VEO-A ABox"]
        for s in tr:
            s["_key"] = spec_key(s)
    order += tr
    order += pick(M, "goemotions")
    seen, out = set(), []
    for s in order:
        if s["_key"] in seen:
            continue
        seen.add(s["_key"])
        s = dict(s, _budget=budget)
        needs = []
        if s["system"] == "ocab" and s["job"] != "tune" and not have_hp:
            needs.append("hp")
        if s["backbone"] == "phobert-large" and s["job"] != "lrcheck" and not have_lr:
            needs.append("lr")
        if s.get("theta_path") and not os.path.exists(s["theta_path"]):
            needs.append("theta")
        if needs:
            s["_needs"] = needs
        out.append(s)
    return out


CURVE_SEEDS_EXT = 5  # learning curves (H1): seeds 4-5 added in lib 4.2 as the lowest-priority filler


def plan_finish(budget="ext"):
    """Session after ext + final (lib 4.2). The merged results of both sessions ship inside ocab-resources
    (previous_results/), so nothing has to be attached. Same specs as plan_final, re-ordered: mlcheck -> ViGoEmotions
    reruns -> GoEmotions OCAB / semantic / fuzzy -> ABox transfer (ViGoEmotions columns of Table 15, and the
    curator-approved rows when theta_curated.npy exists) -> anything else left -> learning-curve seeds 4-5."""
    def prio(s):
        if s["job"] == "mlcheck":
            return 0
        if s["job"] == "main" and s["dataset"] == "vigoemotions":
            return 1
        if s["job"] == "main" and s["dataset"] == "goemotions":
            return 2
        if s["job"] == "abox_transfer":
            return 3
        if s["job"] == "curves" and s["seed"] in SEEDS10[3:CURVE_SEEDS_EXT]:
            return 5
        return 4
    out = plan_final(budget)
    return [s for _, _, s in sorted((prio(s), i, s) for i, s in enumerate(out))]


# lib 4.5 – sensitivity of the main results to the expert-revised TBox (Section 7, Table "TBox-R"). Each run copies the
# spec of the matching run of the main or few-shot table and only adds tbox_file, so run_id(spec without tbox_file) is
# the id of its TBox-v1 counterpart (same seed, hyper-parameters, learning rate and concept supervision).
TBOX_VARIANTS = [("TBox-R", "tbox_expert.json"), ("Other undefined only", "tbox_expert_other.json"),
                 ("Sadness change only", "tbox_expert_sadness.json"), ("TBox-R, axioms only", "tbox_expert_axioms.json"),
                 ("TBox-R, Other kept", "tbox_expert_keepother.json")]
TBOX_FEWSHOT_ROWS = ("OCAB with English appraisal pre-training (crowd-enVENT)", "OCAB without English appraisal pre-training")


def tbox_variant(spec):
    f = spec.get("tbox_file")
    return next((n for n, x in TBOX_VARIANTS if x == f), "TBox v1" if not f else f)


def plan_tbox_expert(budget="ext"):
    """Priority (lib 4.5.1): full TBox-R on OCAB (PhoBERT-base) and OCAB (PhoBERT-large) and in the few-shot transfer
    (finished for PhoBERT-large and few-shot on 10/12) -> Other undefined alone (PhoBERT-base) -> TBox-R with the
    residual definition of Other kept (PhoBERT-large, where TBox-R weakened the concept layer) -> Sadness change alone
    and subsumption/disjointness changes alone (PhoBERT-base). Ten seeds each, three for few-shot."""
    main, few = plan("main", budget), plan("fewshot", budget)
    have = {"hp": bool(best_hparams()), "lr": bool(best_lr())}
    pick = lambda bb: [s for s in main if s["dataset"] == "uit-vsmec" and s["system"] == "ocab" and s["backbone"] == bb]
    fs = sorted([s for s in few if s["row"] in TBOX_FEWSHOT_ROWS], key=lambda s: (TBOX_FEWSHOT_ROWS.index(s["row"]), s["kshot"], s["seed"]))

    def mk(specs, variant):
        name, f = next(v for v in TBOX_VARIANTS if v[0] == variant)
        out = []
        for s in specs:
            t = {k: v for k, v in s.items() if k not in ("shard_key", "_key", "_needs", "_budget")}
            t.update(job="tbox_expert", row=f"{s['row']} · {name}", tbox_file=f, _v1_job=s["job"], _v1_row=s["row"])
            t["_key"] = spec_key(t)
            t["_budget"] = budget
            needs = [r for r, ok in (("hp", have["hp"]), ("lr", have["lr"] or t["backbone"] != "phobert-large")) if not ok]
            if needs:
                t["_needs"] = needs
            out.append(t)
        return out
    order = mk(pick("phobert-base"), "TBox-R") + mk(pick("phobert-large"), "TBox-R") + mk(fs, "TBox-R")
    order += mk(pick("phobert-base"), "Other undefined only") + mk(pick("phobert-large"), "TBox-R, Other kept")
    order += mk(pick("phobert-base"), "Sadness change only") + mk(pick("phobert-base"), "TBox-R, axioms only")
    return order


def v1_counterpart_id(spec):
    """run_id of the TBox-v1 run that a tbox_expert run is compared with."""
    return run_id({k: v for k, v in spec.items() if k != "tbox_file"})


def plan_final(budget="ext"):
    """Supplementary session after ext (lib 4.1). Re-uses every finished ext run and adds, in this order:
    the 28-label settings check on ViGoEmotions dev (mlcheck) and the ViGoEmotions reruns that use it; seeds 6-10 on
    UIT-VSMEC (so Wilcoxon over ten seeds can reach p < 0.05); the ABox transfer of Table 15; GoEmotions; a third
    learning-curve seed; then anything left from ext."""
    have = {"hp": bool(best_hparams()), "lr": bool(best_lr()), "mlsel": bool(best_mlsel())}
    theta = os.path.join(RESULTS, "abox", "theta_revised_all.npy")
    P = {j: plan(j, budget) for j in ["mlcheck", "tune", "lrcheck", "main", "controls", "curves", "fewshot", "abox_transfer"]}

    def pick(specs, ds=None, systems=None, backbones=None):
        return [s for s in specs if (ds is None or s["dataset"] == ds) and (systems is None or s["system"] in systems)
                and (backbones is None or s["backbone"] in backbones)]
    M = P["main"]
    order = P["mlcheck"] + pick(M, "vigoemotions", set(MLCHECK_GRID))
    order += sorted(pick(M, "uit-vsmec", None, {"phobert-base", "visobert"}), key=lambda s: (s["seed"] not in SEEDS10[5:], s["system"] != "ocab"))
    order += sorted(pick(M, "uit-vsmec", None, {"phobert-large"}), key=lambda s: s["system"] != "ocab")
    tr = P["abox_transfer"]
    if not os.path.exists(theta):
        tr = tr + [dict(s, row="Revised ABox (all changes)", theta_path=theta) for s in tr if s["row"] == "Original VEO-A ABox"]
        for s in tr:
            s["_key"] = spec_key(s)
    order += tr + pick(M, "goemotions") + P["curves"]
    order += P["tune"] + P["lrcheck"] + M + P["controls"] + [{k: v for k, v in s.items() if k != "shard_key"} for s in P["fewshot"]]
    seen, out = set(), []
    for s in order:
        if s["_key"] in seen:
            continue
        seen.add(s["_key"])
        s = dict(s, _budget=budget)
        needs = []
        if s["system"] == "ocab" and s["job"] != "tune" and not have["hp"]:
            needs.append("hp")
        if s["backbone"] == "phobert-large" and s["job"] != "lrcheck" and not have["lr"]:
            needs.append("lr")
        if needs_mlsel(s) and not have["mlsel"]:
            needs.append("mlsel")
        if s.get("theta_path") and not os.path.exists(s["theta_path"]):
            needs.append("theta")
        if needs:
            s["_needs"] = needs
        out.append(s)
    return out


def _plan(job, budget="standard", datasets=None):
    B = BUDGETS[budget]
    hp = best_hparams()
    specs = []
    if job == "mlcheck":
        for system, grid in MLCHECK_GRID.items():
            for g in grid:
                s = dict(job="mlcheck", row=f"{system} {json.dumps(g, sort_keys=True)}", system=system, dataset="vigoemotions",
                         backbone=B["VNB"], seed=SEEDS10[0])
                if system == "ocab":
                    s.update(hp)
                s.update(g)
                specs.append(s)
        return specs
    if job == "lrcheck":
        for lr in LR_GRID:
            for seed in SEEDS10[:2]:
                specs.append(dict(job="lrcheck", row=f"lr={lr:g}", system="ft", dataset="uit-vsmec", backbone="phobert-large",
                                  seed=seed, lr=lr))
        return specs
    if job == "smoke":
        for sysname in ["ft", "lexflat", "rawgate", "semloss", "fuzzyloss", "cbm", "cbllm", "ocab"]:
            specs.append(dict(job="smoke", row=sysname, system=sysname, dataset="uit-vsmec", backbone="phobert-base", seed=0,
                              frac=0.05, epochs=1, min_steps=4, extras=True, ood=sysname in ("ocab", "ft")))
        specs.append(dict(job="smoke", row="ocab-60steps", system="ocab", dataset="uit-vsmec", backbone="phobert-base", seed=0,
                          frac=0.2, epochs=1, min_steps=60))
        specs.append(dict(job="smoke", row="ft-60steps", system="ft", dataset="uit-vsmec", backbone="phobert-base", seed=0,
                          frac=0.2, epochs=1, min_steps=60))
        specs.append(dict(job="smoke", row="ocab-multi", system="ocab", dataset="uit-vsfc", backbone="xlmr-base", seed=0,
                          frac=0.02, epochs=1, min_steps=4, extras=True))
        specs.append(dict(job="smoke", row="ocab-control", system="ocab", dataset="uit-vsmec", backbone="phobert-base", seed=0,
                          frac=0.05, epochs=1, min_steps=4, tbox="random", abox_shuffle=True, drop=["disjointness"], tnorm="lukasiewicz"))
        specs.append(dict(job="smoke", row="ocab-nodefs-frozen", system="ocab", dataset="uit-vsmec", backbone="phobert-base", seed=0,
                          frac=0.05, epochs=1, min_steps=4, drop=["definitions"], freeze_abox=True, lam_s=0.0, rho=0.0))
        for sysname in ["ocab", "semloss", "fuzzyloss", "ft"]:
            specs.append(dict(job="smoke", row=f"{sysname}-goemotions", system=sysname, dataset="goemotions", backbone="xlmr-base",
                              seed=0, frac=0.005, epochs=1, min_steps=4))
        specs.append(dict(job="smoke", row="ocab-vigo", system="ocab", dataset="vigoemotions", backbone="visobert", seed=0,
                          frac=0.01, epochs=1, min_steps=4))
        for pre in ["crowd_ocab", "crowd_ft"]:
            specs.append(dict(job="smoke", row=f"fewshot-{pre}", system="ocab" if pre == "crowd_ocab" else "ft", dataset="uit-vsmec",
                              backbone="xlmr-base", seed=0, kshot=4, pretrain=pre, pretrain_epochs=1, pretrain_min_steps=4,
                              pretrain_frac=0.02, epochs=1, min_steps=4))
        return specs
    if job == "tune":
        grid = list(itertools.product([0.1, 0.5, 1.0], [0.5, 1.0], [1.0, 2.0], [1.0, 2.0], [0.1, 0.5]))
        random.Random(7).shuffle(grid)
        for i, (lax, lc, rho, beta, ls) in enumerate(grid[: B["tune"]]):
            for seed in SEEDS10[: B["tune_seeds"]]:
                specs.append(dict(job="tune", row=f"cfg{i}", system="ocab", dataset="uit-vsmec", backbone=B["CB"], seed=seed,
                                  lam_ax=lax, lam_c=lc, rho=rho, beta=beta, lam_s=ls))
        return specs
    if job == "main":
        for row, f, dsets in main_rows(budget):
            nseed = B["s10"] if row in TEN_SEED_ROWS else B["s5"]
            if budget == "ext":
                nseed = None  # per dataset, below
            for ds in dsets:
                if datasets and ds not in datasets:
                    continue
                bb = _bb(f["backbone"], B)
                if ds == "goemotions" and bb.startswith("phobert"):
                    bb = B["xl"]
                for seed in SEEDS10[: (EXT_SEEDS[ds] if budget == "ext" else nseed)]:
                    s = dict(job="main", row=row, dataset=ds, seed=seed, system=f["system"], backbone=bb,
                             extras=ds == "uit-vsmec", ood=ds == "uit-vsmec")
                    if f["system"] == "ocab":
                        s.update(hp)
                        if ds == "goemotions":
                            s["pretrain"] = "crowd_ocab"
                    specs.append(s)
        return specs
    if job == "curves":
        for row, f in CURVE_ROWS:
            if budget == "core" and row not in CORE_CURVE_ROWS:
                continue
            for frac in ([0.01, 0.05, 0.10, 0.25, 0.50] if budget in ("core", "ext") else [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]):
                for seed in SEEDS10[: (CURVE_SEEDS_EXT if budget == "ext" else B["sc"])]:  # ext: 5 seeds since lib 4.2
                    s = dict(job="curves", row=row, dataset="uit-vsmec", backbone=B["CB"], seed=seed, frac=frac, **f)
                    if f["system"] == "ocab":
                        s = {**hp, **s}
                    specs.append(s)
        return specs
    if job == "controls":
        for row, f in CONTROL_ROWS:
            for frac in [0.10, 1.0]:
                for seed in SEEDS10[: (1 if budget == "core" and frac == 1.0 else B["sc"])]:
                    s = {**hp, **dict(job="controls", row=row, system="ocab", dataset="uit-vsmec", backbone=B["CB"], seed=seed,
                                      frac=frac, extras=frac == 1.0), **f}
                    specs.append(s)
        return specs
    if job == "abox_transfer":
        theta_dir = os.path.join(RESULTS, "abox")
        variants = [("Original VEO-A ABox", None), ("Revised ABox (all changes)", os.path.join(theta_dir, "theta_revised_all.npy")),
                    ("Revised ABox (curator-approved changes)", os.path.join(theta_dir, "theta_curated.npy"))]
        for row, th in variants:
            if th is not None and not os.path.exists(th):
                continue  # revised / curated ABox not exported yet
            for ds in ["vigoemotions", "uit-vsfc"]:
                for bb in ["visobert", B["xl"]]:
                    for seed in SEEDS10[: B["sc"]]:
                        s = {**hp, **dict(job="abox_transfer", row=row, system="ocab", dataset=ds, backbone=bb, seed=seed,
                                          freeze_abox=True, lam_s=0.0)}
                        if th:
                            s["theta_path"] = th
                        specs.append(s)
        return specs
    if job == "fewshot":
        for seed in SEEDS10[: B["sc"]]:
            for k in [16, 32, 64]:
                for row, f in FEWSHOT_ROWS:
                    s = dict(job="fewshot", row=row, dataset="uit-vsmec", backbone=B["FB"], seed=seed, kshot=k, shard_key=SEEDS10.index(seed), **f)
                    if f["system"] == "ocab":
                        s = {**hp, **s}
                    specs.append(s)
        return specs
    raise KeyError(job)


def estimate_hours(specs):
    from .common import BACKBONES, DATASETS
    tot = 0.0
    for s in specs:
        ep = min(s.get("epochs", DATASETS[s["dataset"]]["max_epochs"]), 8)
        mult = 3.0 if BACKBONES[s["backbone"]]["large"] else 1.0
        frac = s.get("frac") or (s.get("kshot", 0) * 7 / 5548 if s.get("kshot") else 1.0)
        m = MIN_PER_EPOCH[s["dataset"]] * mult * ep * max(frac, 0.05) + 1.0 + (1.5 if s.get("extras") else 0)
        if s.get("pretrain"):
            m += 5 * MIN_PER_EPOCH["crowd-envent"] * mult / 5  # pre-training amortised over the k values / rows
        tot += m
    return TIME_FACTOR * tot / 60


def unique(specs):
    seen, out = set(), []
    for s in specs:
        key = run_id(s) + s["job"]
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out
