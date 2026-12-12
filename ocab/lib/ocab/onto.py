"""Ontology side of OCAB: TBox formulas, layer-wise controls, lexicon matcher, learnable ABox, export."""
import copy, json, os, random, re, time, unicodedata

import numpy as np

from .common import find_resources, load_json

# ----------------------------------------------------------------------------- text normalisation
_PUNCT = re.compile(r"([^\w\s])", re.UNICODE)


def norm_text(s):
    s = unicodedata.normalize("NFC", str(s)).lower().replace("_", " ")
    s = _PUNCT.sub(r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_diacritics(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", "".join(ch for ch in s if unicodedata.category(ch) != "Mn"))


# ----------------------------------------------------------------------------- TBox
class TBox:
    def __init__(self, tbox):
        self.raw = tbox
        self.concepts = list(tbox["concepts"])
        self.cidx = {c: i for i, c in enumerate(self.concepts)}
        self.emotions = list(tbox["emotions"])
        self.defs = copy.deepcopy(tbox["definitions"])
        self.subs = [tuple(x) for x in tbox["subsumptions"]]
        self.disj = [tuple(x) for x in tbox["disjointness"]]
        self.use_defs = True

    # --- layer-wise controls (Section 6.3) ---------------------------------
    def shuffled(self, seed):
        """TBox-shuffled: permute definitions among emotions by a derangement."""
        rnd = random.Random(seed)
        em = list(self.emotions)
        while True:
            perm = em[:]
            rnd.shuffle(perm)
            if all(a != b for a, b in zip(em, perm)):
                break
        t = copy.deepcopy(self)
        t.defs = {e: copy.deepcopy(self.defs[p]) for e, p in zip(em, perm)}
        return t

    def random_axioms(self, seed):
        """Same number and syntactic form of axioms over randomly chosen concepts."""
        rnd = random.Random(seed)
        t = copy.deepcopy(self)

        def relabel(f, used):
            if f[0] == "C":
                choices = [c for c in self.concepts if c not in used]
                c = rnd.choice(choices)
                used.add(c)
                return ["C", c]
            if f[0] == "E":
                return f
            return [f[0]] + [relabel(x, used) for x in f[1:]]
        t.defs = {e: relabel(f, set()) for e, f in self.defs.items()}
        t.subs = [tuple(rnd.sample(self.concepts, 2)) for _ in self.subs]
        t.disj = [tuple(rnd.sample(self.concepts, 2)) for _ in self.disj]
        return t

    def drop(self, groups):
        t = copy.deepcopy(self)
        if "definitions" in groups:
            t.use_defs = False
        if "subsumptions" in groups:
            t.subs = []
        if "disjointness" in groups:
            t.disj = []
        return t


def tbox_path(res, tbox_file=None):
    """lib 4.5: tbox/tbox.json (the TBox of the main experiments) or an alternative TBox in the same folder, e.g. the
    expert-revised tbox_expert.json (spec key "tbox_file")."""
    return os.path.join(res, "tbox", os.path.basename(tbox_file) if tbox_file else "tbox.json")


def build_tbox(res, control="real", seed=0, drop=(), tbox_file=None):
    tb = TBox(load_json(tbox_path(res, tbox_file)))
    if control == "shuffled":
        tb = tb.shuffled(10_000 + seed)
    elif control == "random":
        tb = tb.random_axioms(20_000 + seed)
    if drop:
        tb = tb.drop(set(drop))
    return tb


# ----------------------------------------------------------------------------- ABox matcher
class ABox:
    def __init__(self, res, shuffle_seed=None, diacritic_free=True):
        a = load_json(os.path.join(res, "abox", "abox_compiled.json"))
        self.raw = a
        self.concepts = a["concepts"]
        self.K = len(self.concepts)
        self.entries = a["entries"]
        self.evocs = a["evocations"]
        self.cues = a["cues"]
        self.evidence_types = sorted(set(e["evidence"] for e in self.evocs))
        self.A = np.array([e["a"] for e in self.evocs], dtype=np.float32)          # (J, K)
        self.kappa = np.array([e["kappa"] for e in self.evocs], dtype=np.float32)  # (J,)
        self.etype = np.array([self.evidence_types.index(e["evidence"]) for e in self.evocs])
        if shuffle_seed is not None:
            self._shuffle_links(shuffle_seed)
        amb = set(a.get("ambiguous_terms", []))
        self.lex = {}
        by_entry = {}
        for j, ev in enumerate(self.evocs):
            by_entry.setdefault(ev["entry"], []).append(j)
        for ei, js in by_entry.items():
            form = norm_text(self.entries[ei]["form"])
            if not form or form in amb or len(form) < 2:
                continue
            self.lex.setdefault(form, []).extend(js)
            curated = any(self.evocs[j]["evidence"] != "VnEmoLex_Background" for j in js)
            if diacritic_free and (" " in form or curated):
                nd = strip_diacritics(form)
                if nd != form and nd not in amb:
                    self.lex.setdefault(nd, []).extend(js)
        self.cue_lex = {}
        for qi, q in enumerate(self.cues):
            f = norm_text(q["form"])
            self.cue_lex[f] = qi
        self.max_len = max(len(k.split()) for k in list(self.lex) + list(self.cue_lex))
        self.pos_i, self.neg_i = self.concepts.index("Pos"), self.concepts.index("Neg")
        self.app_mask = np.array([1.0 if i < 9 else 0.0 for i in range(self.K)], dtype=np.float32)

    def _shuffle_links(self, seed):
        """ABox-shuffled control: permute evocation->stimulus links within each evidence type."""
        rnd = np.random.RandomState(30_000 + seed)
        A = self.A.copy()
        for t in np.unique(self.etype):
            idx = np.where(self.etype == t)[0]
            A[idx] = self.A[rnd.permutation(idx)]
        self.A = A

    def match(self, text):
        """Longest-match lookup. Returns (tokens, matches) with matches = [(evoc_j, negated, cue_q, start, end)]."""
        toks = norm_text(text).split()
        out, i, neg_until, neg_cue = [], 0, -1, -1
        n = len(toks)
        while i < n:
            hit = None
            for L in range(min(self.max_len, n - i), 0, -1):
                ph = " ".join(toks[i:i + L])
                if ph in self.cue_lex:
                    hit = ("cue", self.cue_lex[ph], L)
                    break
                if ph in self.lex:
                    hit = ("lex", self.lex[ph], L)
                    break
            if hit is None:
                i += 1
                continue
            kind, val, L = hit
            if kind == "cue":
                neg_cue = val
                neg_until = i + L + int(self.cues[val]["scope"])
            else:
                negated = i < neg_until
                for j in val:
                    out.append((j, bool(negated), neg_cue if negated else -1, i, i + L))
            i += L
        return toks, out

    def kappa_weak_labels(self, matches):
        """Weak concept labels with the curated confidences (numpy; used by CBM and the probe)."""
        c = np.zeros(self.K, dtype=np.float32)
        if not matches:
            return c, np.zeros(self.K, dtype=np.float32)
        logq = np.zeros(self.K)
        for j, negated, q, s, e in matches:
            a = self.A[j].copy()
            if negated:
                a[self.pos_i], a[self.neg_i] = a[self.neg_i], a[self.pos_i]
                a = a * (1 - 0.5 * self.app_mask)
            logq += np.log(np.clip(1 - self.kappa[j] * a, 1e-6, 1))
        c = 1 - np.exp(logq)
        mask = (c > 0).astype(np.float32)
        return c.astype(np.float32), mask

    def flat_vector(self, matches):
        """7-dim flat emotion vector (Flat lexicon concatenation baseline)."""
        em = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"]
        v = np.zeros(len(em), dtype=np.float32)
        for j, negated, q, s, e in matches:
            emo = self.evocs[j]["emotion"]
            if emo in em:
                v[em.index(emo)] += self.kappa[j] * (0.5 if negated else 1.0)
        return np.tanh(v)


# ----------------------------------------------------------------------------- torch parts
def torch_parts():
    import torch
    import torch.nn as nn

    class Fuzzy:
        def __init__(self, kind="product"):
            self.kind = kind

        def AND(self, xs):
            if self.kind == "product":
                out = xs[0]
                for x in xs[1:]:
                    out = out * x
                return out
            out = xs[0]
            for x in xs[1:]:
                out = torch.clamp(out + x - 1, min=0)
            return out

        def OR(self, xs):
            if self.kind == "product":
                out = 1 - xs[0]
                for x in xs[1:]:
                    out = out * (1 - x)
                return 1 - out
            out = xs[0]
            for x in xs[1:]:
                out = torch.clamp(out + x, max=1)
            return out

        def IMP(self, a, b):  # truth of a -> b
            if self.kind == "product":
                return 1 - a * (1 - b)       # Reichenbach
            return torch.clamp(1 - a + b, max=1)  # Lukasiewicz

        def DISJ(self, a, b):  # truth of not(a and b)
            return 1 - self.AND([a, b])

    def evaluate(f, c, cidx, fz, E=None):
        k = f[0]
        if k == "C":
            return c[:, cidx[f[1]]]
        if k == "top":  # lib 4.5: a label without TBox definition (always true)
            return torch.ones(c.shape[0], dtype=c.dtype, device=c.device)
        if k == "E":
            return E[f[1]]
        if k == "not":
            return 1 - evaluate(f[1], c, cidx, fz, E)
        xs = [evaluate(x, c, cidx, fz, E) for x in f[1:]]
        return fz.AND(xs) if k == "and" else fz.OR(xs)

    class LearnableABox(nn.Module):
        """theta_j = sigmoid(psi_j) with Gaussian prior on psi by evidence type; omega_q for negation cues."""

        def __init__(self, abox, tau=(1.0, 0.5, 0.25), freeze=False, theta_init=None):
            super().__init__()
            k = np.clip(abox.kappa if theta_init is None else theta_init, 1e-3, 1 - 1e-3)
            mu = np.log(np.clip(abox.kappa, 1e-3, 1 - 1e-3) / (1 - np.clip(abox.kappa, 1e-3, 1 - 1e-3)))
            self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
            self.psi = nn.Parameter(torch.tensor(np.log(k / (1 - k)), dtype=torch.float32), requires_grad=not freeze)
            self.xi = nn.Parameter(torch.zeros(len(abox.cues)), requires_grad=not freeze)
            tmap = {"VnEmoLex_Background": tau[0], "Social_Lexicon_Import": tau[1], "Legacy_Curated": tau[1], "Manual_Review": tau[2]}
            self.register_buffer("tau", torch.tensor([tmap.get(abox.evidence_types[t], tau[1]) for t in abox.etype], dtype=torch.float32))
            self.register_buffer("A", torch.tensor(abox.A))
            self.register_buffer("appmask", torch.tensor(abox.app_mask))
            self.pos_i, self.neg_i = abox.pos_i, abox.neg_i

        def theta(self):
            return torch.sigmoid(self.psi)

        def weak_labels(self, mj, mneg, mq, mvalid):
            """mj,mneg,mq,mvalid: (B,M) tensors of matched evocations. Returns c_hat (B,K) and mask (B,K)."""
            th = self.theta()[mj]                      # (B,M)
            a = self.A[mj]                             # (B,M,K)
            neg = mneg.float().unsqueeze(-1)
            swapped = a.clone()
            swapped[..., self.pos_i] = a[..., self.neg_i]
            swapped[..., self.neg_i] = a[..., self.pos_i]
            a = neg * swapped + (1 - neg) * a
            om = torch.sigmoid(self.xi)[mq.clamp(min=0)] * (mq >= 0).float()   # (B,M)
            nu = 1 - om.unsqueeze(-1) * self.appmask    # attenuate appraisals in scope
            p = (th.unsqueeze(-1) * nu * a) * mvalid.float().unsqueeze(-1)
            logq = torch.log(torch.clamp(1 - p, min=1e-6)).sum(1)
            chat = 1 - torch.exp(logq)
            mask = ((a * mvalid.float().unsqueeze(-1)).sum(1) > 0).float()
            return chat, mask

        def prior_loss(self):
            return (((self.psi - self.mu) ** 2) / (2 * self.tau ** 2)).sum()

    return Fuzzy, evaluate, LearnableABox


# ----------------------------------------------------------------------------- export (Section 5.7)
def export_revised_abox(res, theta, out_dir, run_tag, dataset, tol=0.05, theta_std=None, match_counts=None, omega=None):
    """Write revised evocations with PROV-O provenance (N-Triples) and a ranked CSV for curators."""
    import pandas as pd
    a = load_json(os.path.join(res, "abox", "abox_compiled.json"))
    base = "https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification/veo-a#"
    X = "http://www.w3.org/2001/XMLSchema#"
    P = "http://www.w3.org/ns/prov#"
    R = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    act = f"<{base}activity_{run_tag}>"
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    lines = [f"{act} <{R}> <{P}Activity> .",
             f'{act} <{P}endedAtTime> "{now}"^^<{X}dateTime> .',
             f'{act} <http://www.w3.org/2000/01/rdf-schema#comment> "OCAB training on {dataset}; run tag {run_tag}" .',
             f"{act} <{P}used> <{base}dataset_{dataset}> ."]
    rows = []
    for j, ev in enumerate(a["evocations"]):
        d = float(theta[j] - ev["kappa"])
        rows.append({"evocation": ev["id"], "lexical_entry": a["entries"][ev["entry"]]["form"], "stimulus": ev["stimulus"],
                     "emotion": ev["emotion"] or "(valence only)", "evidence_type": ev["evidence"], "kappa": ev["kappa"],
                     "theta": round(float(theta[j]), 4), "theta_std": None if theta_std is None else round(float(theta_std[j]), 4),
                     "abs_change": round(abs(d), 4), "train_matches": None if match_counts is None else int(match_counts[j]),
                     "curator_decision": ""})
        if abs(d) < tol:
            continue
        new = f"<{base}{ev['id']}_rev_{run_tag}>"
        old = f"<{base}{ev['id']}>"
        lines += [f"{new} <{R}> <{base}Evocation> .",
                  f"{new} <{base}fromLexiconEntry> <{base}{a['entries'][ev['entry']]['id']}> .",
                  f"{new} <{base}toStimulus> <{base}{ev['stimulus']}> .",
                  f'{new} <{base}confidenceScore> "{float(theta[j]):.4f}"^^<{X}double> .',
                  f'{new} <{base}evidenceType> "{ev["evidence"]}" .',
                  f"{new} <{P}wasDerivedFrom> {old} .",
                  f"{new} <{P}wasGeneratedBy> {act} .",
                  f'{new} <{P}generatedAtTime> "{now}"^^<{X}dateTime> .']
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"revised_abox_{run_tag}.nt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    df = pd.DataFrame(rows)  # lib 4.3.3: ties in |change| broken by the evocation id, so Table 14 has one fixed order
    df = df.assign(_r=df["abs_change"].round(6)).sort_values(["_r", "evocation"], ascending=[False, True]).drop(columns="_r")
    df.to_csv(os.path.join(out_dir, f"abox_revisions_ranked_{run_tag}.csv"), index=False, encoding="utf-8-sig")
    if omega is not None:
        pd.DataFrame({"cue": [q["form"] for q in a["cues"]], "scope": [q["scope"] for q in a["cues"]],
                      "omega_learned": np.round(omega, 4)}).to_csv(os.path.join(out_dir, f"negation_strength_{run_tag}.csv"), index=False, encoding="utf-8-sig")
    return df
