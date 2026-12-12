"""Systems compared in Section 7: fine-tuned encoders, lexicon fusion, constraint baselines, CBMs and OCAB."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .onto import torch_parts

Fuzzy, fz_eval, LearnableABox = torch_parts()
EPS = 1e-4


class Encoder(nn.Module):
    def __init__(self, hf_id, dropout=0.1):
        super().__init__()
        self.model = AutoModel.from_pretrained(hf_id)
        self.drop = nn.Dropout(dropout)
        self.dim = self.model.config.hidden_size

    def forward(self, ids, mask, drop=True):
        h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.drop(h) if drop else h


def valence_vector(ctx):
    """Per dataset label: 'Pos' | 'Neg' | 'none' | None (no constraint)."""
    return [ctx["valence"].get(l) for l in ctx["labels"]]


class System(nn.Module):
    has_concepts = False

    def __init__(self, enc, ctx, spec):
        super().__init__()
        self.enc, self.ctx, self.spec = enc, ctx, spec
        self.L, self.multi = len(ctx["labels"]), ctx["task"] == "multi"
        self.d = enc.dim
        cw = ctx.get("class_weights")
        self.register_buffer("cw", torch.tensor(cw, dtype=torch.float32) if cw is not None else torch.ones(self.L))

    def task_loss(self, logits, b):
        if self.multi:
            return F.binary_cross_entropy_with_logits(logits.float(), b["y"].float())
        if not (b["y"] != -100).any():
            return logits.float().sum() * 0.0
        return F.cross_entropy(logits.float(), b["y"], weight=self.cw, ignore_index=-100)

    def probs(self, logits):
        return torch.sigmoid(logits.float()) if self.multi else torch.softmax(logits.float(), -1)

    def losses(self, out, b, warm):
        return {"task": self.task_loss(out["logits"], b)}


class FT(System):
    def __init__(self, enc, ctx, spec):
        super().__init__(enc, ctx, spec)
        self.head = nn.Linear(self.d, self.L)

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"])
        return {"logits": self.head(h.float()), "h": h}


class LexFlat(System):
    def __init__(self, enc, ctx, spec):
        super().__init__(enc, ctx, spec)
        self.head = nn.Linear(self.d + 7, self.L)

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"]).float()
        return {"logits": self.head(torch.cat([h, b["flat"]], -1)), "h": h}


class RawGate(System):
    def __init__(self, enc, ctx, spec):
        super().__init__(enc, ctx, spec)
        self.gate = nn.Linear(self.d, 24)
        self.head = nn.Linear(self.d + 24, self.L)

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"]).float()
        g = torch.sigmoid(self.gate(h))
        return {"logits": self.head(torch.cat([h, g * b["legacy"]], -1)), "h": h, "gate": g}


class ConstraintBaseline(System):
    """Label-level axioms (emotion -> valence, valence disjointness) with an auxiliary valence head.
    mode='semantic' (exact semantic loss, Xu et al. 2018) or 'fuzzy' (Flugel et al. 2024)."""

    def __init__(self, enc, ctx, spec, mode):
        super().__init__(enc, ctx, spec)
        self.mode = mode
        self.head = nn.Linear(self.d, self.L)
        self.val = nn.Linear(self.d, 2)
        v = valence_vector(ctx)
        self.register_buffer("isPos", torch.tensor([x == "Pos" for x in v], dtype=torch.float32))
        self.register_buffer("isNeg", torch.tensor([x == "Neg" for x in v], dtype=torch.float32))
        self.register_buffer("isNone", torch.tensor([x == "none" for x in v], dtype=torch.float32))
        self.register_buffer("isFree", torch.tensor([x is None for x in v], dtype=torch.float32))

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"]).float()
        return {"logits": self.head(h), "vlogits": self.val(h), "h": h}

    def constraint(self, p, q):
        qp, qn = q[:, 0], q[:, 1]
        if self.mode == "semantic":
            w10, w01, w00 = qp * (1 - qn), (1 - qp) * qn, (1 - qp) * (1 - qn)
            if self.multi:
                lp = lambda bad: torch.exp((torch.log(torch.clamp(1 - p, min=1e-6)) * bad).sum(-1))
                sat = w10 * lp(self.isNeg + self.isNone) + w01 * lp(self.isPos + self.isNone) + w00 * lp(self.isPos + self.isNeg)
            else:
                sat = w10 * (p * (self.isPos + self.isFree)).sum(-1) + w01 * (p * (self.isNeg + self.isFree)).sum(-1) \
                    + w00 * (p * (self.isNone + self.isFree)).sum(-1)
            return -torch.log(torch.clamp(sat, min=1e-6)).mean()
        viol = p * (self.isPos * (1 - qp)[:, None] + self.isNeg * (1 - qn)[:, None] + self.isNone * (qp + qn - qp * qn)[:, None])
        viol = viol.mean(-1) if self.multi else viol.sum(-1)
        return (viol + qp * qn).mean()

    def losses(self, out, b, warm):
        p, q = self.probs(out["logits"]), torch.sigmoid(out["vlogits"].float())
        L = {"task": self.task_loss(out["logits"], b)}
        vt, vm = b["vt"], b["vm"]
        L["valence"] = (F.binary_cross_entropy_with_logits(out["vlogits"].float(), vt, reduction="none") * vm).sum() / vm.sum().clamp(min=1)
        L["constraint"] = self.spec.get("lam_con", 0.5) * warm * self.constraint(p, q)
        return L


def concept_bce(c, target, mask):
    c, target, mask = c.float(), target.float(), mask.float()
    l = F.binary_cross_entropy(c.clamp(1e-6, 1 - 1e-6), target.clamp(0, 1), reduction="none") * mask
    return l.sum() / mask.sum().clamp(min=1)


class CBM(System):
    """Joint concept bottleneck. The label head reads the concept logits (default, cbm_input="logit") or the
    probabilities (cbm_input="prob"). With probabilities in [0, 1] and a 14-unit bottleneck the label logits stay
    almost equal for many updates, and the run collapsed to one class on small data (core run, 02/12/2026)."""
    has_concepts = True

    def __init__(self, enc, ctx, spec):
        super().__init__(enc, ctx, spec)
        K = ctx["K"]
        self.chead = nn.Linear(self.d, K)
        self.lhead = nn.Linear(K, self.L)
        self.use_logit = spec.get("cbm_input", "logit") == "logit"

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"]).float()
        z = self.chead(h)
        c = torch.sigmoid(z)
        return {"logits": self.lhead(z if self.use_logit else c), "c": c, "h": h}

    def head_from_c(self, c, out):
        if self.use_logit:
            c = c.float().clamp(1e-3, 1 - 1e-3)
            return self.lhead(torch.log(c) - torch.log1p(-c))
        return self.lhead(c)

    def losses(self, out, b, warm):
        L = {"task": self.task_loss(out["logits"], b)}
        lc = self.spec.get("lam_c", 1.0)
        L["concept_weak"] = lc * self.spec.get("w_weak", 0.3) * concept_bce(out["c"], b["cw"], b["cwm"])
        L["concept_gold"] = lc * self.spec.get("w_gold", 1.0) * concept_bce(out["c"], b["cg"], b["cgm"])
        return L


class CBLLM(System):
    def __init__(self, enc, ctx, spec):
        super().__init__(enc, ctx, spec)
        self.Kc = ctx["Kc"]
        self.chead = nn.Linear(self.d, self.Kc)
        self.lhead = nn.Linear(self.Kc, self.L)

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"]).float()
        c = self.chead(h)
        return {"logits": self.lhead(F.relu(c)), "cacs": c, "h": h}

    def losses(self, out, b, warm):
        L = {"task": self.task_loss(out["logits"], b)}
        L["acs"] = self.spec.get("lam_acs", 1.0) * F.mse_loss(out["cacs"].float(), b["acs"].float())
        L["l1"] = self.spec.get("lam_l1", 1e-4) * self.lhead.weight.abs().sum()
        return L


class OCAB(System):
    """Ontology-Constrained Appraisal Bottleneck (Section 5)."""
    has_concepts = True

    def __init__(self, enc, ctx, spec, tbox, abox):
        super().__init__(enc, ctx, spec)
        self.tb, self.K = tbox, ctx["K"]
        self.cidx = tbox.cidx
        self.fz = Fuzzy(spec.get("tnorm", "product"))
        self.fz_eval = Fuzzy("product")
        self.beta, self.rho = spec.get("beta", 1.0), spec.get("rho", 1.0)
        self.chead = nn.Linear(self.d, self.K)
        self.bias = nn.Parameter(torch.zeros(self.L))
        self.res = nn.Linear(self.d, self.L) if self.rho > 0 else None
        if not tbox.use_defs:
            self.lin = nn.Linear(self.K, self.L)
        self.abox = LearnableABox(abox, tau=spec.get("tau", (1.0, 0.5, 0.25)), freeze=spec.get("freeze_abox", False),
                                  theta_init=ctx.get("theta_init")) if abox is not None else None
        self.formulas = ctx.get("formulas")
        self.ekman = ctx.get("ekman_index")  # multi-label: list of emotion names per label
        # lib 4.3 – multi-label head. "additive" (lib <= 4.2): z_l = beta*logit(s_e(l)) + b_l + rho*tanh(r_l); every
        # fine label of a defined emotion e shares s_e, so all of them fire together (diagnosed on ViGoEmotions and
        # GoEmotions: same Ekman-level F1 as fine-tuning, much lower fine-label F1). "gate": the TBox defines only the
        # basic emotions; a fine label l is a subclass of its emotion e(l) (l ⊑ e(l)), encoded as an upper bound:
        #   p_l = g_e(l) * q_l,  g_e = sigmoid(beta*logit(s_e) + b_e),  q_l = sigmoid(w_l.h + b_l)
        # so p_l <= g_e(l) always holds, and labels inside a group are separated by the encoder (unbounded q head).
        self.gate = bool(self.multi and tbox.use_defs and spec.get("ml_head", "additive") == "gate")
        if self.gate:
            self.groups = list(dict.fromkeys(self.ekman))
            self.register_buffer("gidx", torch.tensor([self.groups.index(e) for e in self.ekman], dtype=torch.long))
            self.gbias = nn.Parameter(torch.zeros(len(self.groups)))
            self.res = nn.Linear(self.d, self.L)
        if tbox.use_defs and spec.get("bias_init", True):
            self._init_bias(ctx)

    @torch.no_grad()
    def _init_bias(self, ctx):
        """Centre the definitional head at initialisation (c ~ 0.5): without this, structurally short definitions
        (e.g. Surprise, which has no valence conjunct) dominate and complements (Other) start near zero."""
        s0 = self.label_scores(torch.full((1, self.K), 0.5), self.fz)[0]
        if self.gate:
            pr = torch.tensor(ctx.get("label_prior") or [0.1] * self.L, dtype=torch.float32).clamp(1e-3, 1 - 1e-3)
            G = len(self.groups)
            pg = 1 - torch.ones(G).scatter_reduce(0, self.gidx, 1 - pr, reduce="prod")  # P(any label of the group)
            pg = pg.clamp(1e-3, 1 - 1e-3)
            sg = self.group_scores(torch.full((1, self.K), 0.5), self.fz)[0].clamp(EPS, 1 - EPS)
            self.gbias.copy_(torch.log(pg / (1 - pg)) - self.beta * (torch.log(sg) - torch.log(1 - sg)))
            q = (pr / pg[self.gidx]).clamp(1e-3, 1 - 1e-3)
            self.bias.copy_(torch.log(q / (1 - q)))
        elif self.multi:
            pr = torch.tensor(ctx.get("label_prior") or [0.1] * self.L, dtype=torch.float32).clamp(1e-3, 1 - 1e-3)
            s0 = s0.clamp(EPS, 1 - EPS)
            self.bias.copy_(torch.log(pr / (1 - pr)) - self.beta * (torch.log(s0) - torch.log(1 - s0)))
        else:  # uniform initial prediction (the task loss is class-weighted)
            self.bias.copy_(-self.beta * torch.log(EPS + s0))

    # --- definitional scores ---------------------------------------------
    def emotion_scores(self, c, fz):
        return {e: fz_eval(f, c, self.cidx, fz) for e, f in self.tb.defs.items()}

    def label_scores(self, c, fz):
        E = self.emotion_scores(c, fz)
        if self.multi:
            return torch.stack([E[e] for e in self.ekman], -1)
        return torch.stack([fz_eval(self.formulas[l], c, self.cidx, fz, E) for l in self.ctx["labels"]], -1)

    def group_scores(self, c, fz):
        E = self.emotion_scores(c, fz)
        return torch.stack([E[e] for e in self.groups], -1)

    def group_logits(self, c, bias=True):
        s = self.group_scores(c, self.fz).clamp(EPS, 1 - EPS)
        z = self.beta * (torch.log(s) - torch.log(1 - s))
        return z + self.gbias if bias else z

    def logits_from(self, c, r):
        if self.gate:
            a = self.group_logits(c)[:, self.gidx]
            if r is None:  # no within-group head: the label is bounded by its group
                return a
            lp = F.logsigmoid(a) + F.logsigmoid(r + self.bias)  # log p_l = log g_e(l) + log q_l
            lp = lp.clamp(max=-1e-6)
            return lp - torch.log(-torch.expm1(lp))  # logit(p_l), so BCE-with-logits and thresholds stay unchanged
        if not self.tb.use_defs:
            z = self.lin(c)
        else:
            s = self.label_scores(c, self.fz)
            if self.multi:
                s = s.clamp(EPS, 1 - EPS)
                z = self.beta * (torch.log(s) - torch.log(1 - s))
            else:
                z = self.beta * torch.log(EPS + s)
        z = z + self.bias
        return z + r if r is not None else z

    def forward(self, b):
        h = self.enc(b["ids"], b["mask"])
        with torch.autocast(device_type="cuda", enabled=False):
            h = h.float()
            c = torch.sigmoid(self.chead(h))
            if self.gate:
                r = self.res(h)
            else:
                r = self.rho * torch.tanh(self.res(h)) if self.res is not None else None
            z = self.logits_from(c, r)
        return {"logits": z, "c": c, "r": r, "h": h}

    def head_from_c(self, c, out):
        return self.logits_from(c, out["r"])

    # --- losses -------------------------------------------------------------
    def axiom_violation(self, p, c, fz, tb=None):
        """Mean violation degree over axioms; also returns per-example min truth (for CVR)."""
        tb = tb or self.tb
        truths = []
        if tb.use_defs:
            s = self.label_scores(c, fz)
            truths.append(fz.IMP(p, s))
        for a, bb in tb.subs:
            truths.append(fz.IMP(c[:, self.cidx[a]], c[:, self.cidx[bb]]).unsqueeze(-1))
        for a, bb in tb.disj:
            truths.append(fz.DISJ(c[:, self.cidx[a]], c[:, self.cidx[bb]]).unsqueeze(-1))
        T = torch.cat(truths, -1) if truths else torch.ones(c.shape[0], 1, device=c.device)
        return (1 - T).mean(), T.min(-1).values

    def losses(self, out, b, warm):
        sp = self.spec
        lam_c, lam_ax, lam_r, lam_s = sp.get("lam_c", 1.0), sp.get("lam_ax", 0.5), sp.get("lam_r", 0.01), sp.get("lam_s", 0.5)
        c = out["c"]
        L = {"task": self.task_loss(out["logits"], b)}
        if lam_c > 0:
            L["concept_gold"] = lam_c * sp.get("w_gold", 1.0) * concept_bce(c, b["cg"], b["cgm"])
            if self.abox is not None and b["mj"].shape[1] > 0:
                chat, cm = self.abox.weak_labels(b["mj"], b["mneg"], b["mq"], b["mvalid"])
                L["concept_weak"] = lam_c * sp.get("w_weak", 0.3) * concept_bce(c, chat.detach(), cm)
        if lam_ax > 0:
            p = self.probs(out["logits"])
            L["axiom"] = lam_ax * warm * self.axiom_violation(p, c, self.fz)[0]
        if self.gate:  # the gate is the Ekman-level prediction: supervise it with the group labels
            yg = torch.zeros(b["y"].shape[0], len(self.groups), device=c.device).scatter_reduce(
                1, self.gidx.expand(b["y"].shape[0], -1), b["y"].float(), reduce="amax")
            L["group"] = sp.get("lam_g", 1.0) * F.binary_cross_entropy_with_logits(self.group_logits(c), yg)
        elif out["r"] is not None and lam_r > 0:
            L["residual"] = lam_r * (out["r"] ** 2).sum(-1).mean()
        if lam_s > 0 and self.abox is not None and self.abox.psi.requires_grad and self.tb.use_defs:
            has = b["mvalid"].any(1)
            if has.any():
                chat, _ = self.abox.weak_labels(b["mj"][has], b["mneg"][has], b["mq"][has], b["mvalid"][has])
                if self.gate:  # symbolic path at the level the TBox defines: basic emotions (group labels)
                    yh = b["y"][has].float()
                    yg = torch.zeros(yh.shape[0], len(self.groups), device=c.device).scatter_reduce(
                        1, self.gidx.expand(yh.shape[0], -1), yh, reduce="amax")
                    L["abox_sym"] = lam_s * warm * F.binary_cross_entropy_with_logits(self.group_logits(chat, False), yg)
                else:
                    zs = self.logits_from(chat, None) - self.bias  # Eq. (13): no bias on the symbolic path
                    bb = {"y": b["y"][has]}
                    L["abox_sym"] = lam_s * warm * self.task_loss(zs, bb)
            L["abox_prior"] = lam_s * warm * self.abox.prior_loss() / max(1, self.ctx["n_train"])
        return L


def build(system, enc, ctx, spec, tbox=None, abox=None):
    if system == "ft":
        return FT(enc, ctx, spec)
    if system == "lexflat":
        return LexFlat(enc, ctx, spec)
    if system == "rawgate":
        return RawGate(enc, ctx, spec)
    if system == "semloss":
        return ConstraintBaseline(enc, ctx, spec, "semantic")
    if system == "fuzzyloss":
        return ConstraintBaseline(enc, ctx, spec, "fuzzy")
    if system == "cbm":
        return CBM(enc, ctx, spec)
    if system == "cbllm":
        return CBLLM(enc, ctx, spec)
    if system == "ocab":
        return OCAB(enc, ctx, spec, tbox, abox)
    raise KeyError(system)
