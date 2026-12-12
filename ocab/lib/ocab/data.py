"""Dataset loading, segmentation, sampling and batching."""
import glob, hashlib, json, os, re, subprocess, zipfile

import numpy as np
import pandas as pd

from .common import CACHE, TMP, BACKBONES, DATASETS, find_resources, load_json, log, save_json


# ----------------------------------------------------------------------------- loaders
def _local_find(patterns):
    hits = []
    for p in patterns:
        hits += glob.glob(p, recursive=True)
    return sorted(set(hits))


def load_uit(res, name):
    d = os.path.join(res, "data", name)
    return {sp: pd.read_csv(os.path.join(d, f"{sp}.csv")).astype({"text": str, "label": str}) for sp in ["train", "dev", "test"]}


def load_goemotions():
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names
    out = {}
    for sp, hf in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        d = ds[hf]
        out[sp] = pd.DataFrame({"text": d["text"], "labels": [[names[i] for i in l] for l in d["labels"]]})
    return out, names


# ViGoEmotions label ids (dataset card on Hugging Face, uitnlp/vigoemotions) – NOT the alphabetical GoEmotions order
VIGO_ID2LABEL = ["amusement", "excitement", "joy", "love", "desire", "optimism", "caring", "pride", "admiration", "gratitude",
                 "relief", "approval", "realization", "surprise", "curiosity", "confusion", "fear", "nervousness", "remorse",
                 "embarrassment", "disappointment", "sadness", "grief", "disgust", "anger", "annoyance", "disapproval", "neutral"]


def _detect_multilabel_frame(df, label_names, id2label=None):
    id2label = id2label or label_names
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = next((cols[c] for c in ["text", "sentence", "comment", "content", "texts"] if c in cols), None)
    if tcol is None:
        raise ValueError(f"Không tìm thấy cột văn bản trong {list(df.columns)}")
    lab_lower = [l.lower() for l in label_names]
    onehot = [cols[l] for l in lab_lower if l in cols]
    if len(onehot) >= len(label_names) - 1:
        labs = [[l for l in label_names if l.lower() in cols and int(r[cols[l.lower()]]) == 1] for _, r in df.iterrows()]
    else:
        lcol = next((cols[c] for c in ["labels", "label", "emotions", "emotion"] if c in cols), None)
        if lcol is None:
            raise ValueError(f"Không nhận ra định dạng nhãn: {list(df.columns)}")
        def parse(v):
            if isinstance(v, (list, tuple, np.ndarray)):
                items = list(v)
            else:
                items = re.findall(r"[A-Za-z]+|\d+", str(v))
            out = []
            for x in items:
                x = str(x).strip().lower()
                if x.isdigit() and int(x) < len(id2label):
                    _warn_numeric[0] = True
                    out.append(id2label[int(x)])
                elif x in lab_lower:
                    out.append(label_names[lab_lower.index(x)])
            return out
        labs = [parse(v) for v in df[lcol]]
        if _warn_numeric[0] and not _warn_numeric[1]:
            _warn_numeric[1] = True
            log("Nhãn dạng số được ánh xạ theo bảng id→nhãn:", ", ".join(f"{i}={l}" for i, l in enumerate(id2label[:6])), "…")
    return pd.DataFrame({"text": df[tcol].astype(str), "labels": labs})


_warn_numeric = [False, False]


def load_vigoemotions(label_names):
    """ViGoEmotions (gated on Hugging Face: uitnlp/vigoemotions). Not redistributed in ocab-resources."""
    local = _local_find(["/kaggle/input/**/vigoemotions/**/*.csv", "/kaggle/input/**/ViGoEmotions/**/*.csv"])
    frames = {}
    if local:
        for sp, keys in [("train", ["train"]), ("dev", ["dev", "valid", "val"]), ("test", ["test"])]:
            f = next((p for p in local if any(k in os.path.basename(p).lower() for k in keys)), None)
            if f:
                frames[sp] = pd.read_csv(f)
    if len(frames) < 3:
        from datasets import load_dataset
        tok = os.environ.get("HF_TOKEN")
        ds = load_dataset("uitnlp/vigoemotions", token=tok)
        log("ViGoEmotions splits:", {k: len(v) for k, v in ds.items()}, "columns:", ds[list(ds.keys())[0]].column_names)
        m = {"train": "train", "dev": next((k for k in ds if k in ("validation", "dev", "valid")), None), "test": "test"}
        for sp, k in m.items():
            if k is not None:
                df = ds[k].to_pandas()
                for col, feat in ds[k].features.items():  # ClassLabel ids -> names when the hub provides them
                    names = getattr(getattr(feat, "feature", None), "names", None)
                    if names:
                        df[col] = [[names[int(i)] for i in v] for v in df[col]]
                        log(f"ViGoEmotions: dùng tên nhãn từ Hugging Face cho cột {col}: {names[:5]}...")
                frames[sp] = df
        if "dev" not in frames:
            tr = frames["train"].sample(frac=1.0, random_state=13)
            n = int(0.1 * len(tr))
            frames["dev"], frames["train"] = tr.iloc[:n], tr.iloc[n:]
    out = {sp: _detect_multilabel_frame(df, label_names, VIGO_ID2LABEL) for sp, df in frames.items()}
    mean_l = float(np.mean([len(x) for x in out["train"]["labels"]]))
    log("ViGoEmotions:", {k: len(v) for k, v in out.items()}, "mean labels/comment:", round(mean_l, 2))
    if mean_l < 0.5:
        raise ValueError("ViGoEmotions: phần lớn bình luận không ánh xạ được nhãn (tên nhãn khác GoEmotions?). "
                         "Sửa tbox.json → goemotions_labels hoặc chuyển đổi file trước khi chạy.")
    return out


CROWD_URL = "https://www.romanklinger.de/data-sets/crowd-enVent2023.zip"


def load_crowd(tbox_raw):
    """crowd-enVENT (Troiano et al., 2023). Upload the zip as a Kaggle dataset or allow Internet."""
    files = _local_find(["/kaggle/input/**/*crowd*enVent*/**/*.tsv", "/kaggle/input/**/*crowd*envent*/**/*.tsv",
                         "/kaggle/input/**/crowd-enVent*.tsv", "/kaggle/input/**/*crowd*/**/*.csv"])
    if not files:
        dst = os.path.join(TMP, "crowd")
        os.makedirs(dst, exist_ok=True)
        zp = os.path.join(dst, "crowd.zip")
        if not os.path.exists(zp):
            subprocess.run(["wget", "-q", "-O", zp, CROWD_URL], check=True)
        zipfile.ZipFile(zp).extractall(dst)
        files = _local_find([os.path.join(dst, "**", "*.tsv"), os.path.join(dst, "**", "*.csv")])
    gen_files = [f for f in files if "generation" in os.path.basename(f).lower()]
    if gen_files:  # the official zip also ships model-output TSVs; use only the corpus files
        files = gen_files + [f for f in files if "validation" in os.path.basename(f).lower()]
    log("crowd-enVENT files:", [os.path.basename(f) for f in files])
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, sep="\t" if f.endswith(".tsv") else ",")
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        if "emotion" in cols and any(c in cols for c in ["generated_text", "hidden_emo_text", "text"]):
            df["__file"] = os.path.basename(f).lower()
            frames.append(df)
    if not frames:
        raise ValueError("Không đọc được crowd-enVENT; kiểm tra file .tsv")
    cmap = tbox_raw["dataset_labels"]["crowd-envent"]
    gen = [d for d in frames if "valid" not in d["__file"].iloc[0]]
    val = [d for d in frames if "valid" in d["__file"].iloc[0]]
    base = pd.concat(gen or frames, ignore_index=True)
    cols = {c.lower(): c for c in base.columns}
    tcol = next(cols[c] for c in ["generated_text", "text", "hidden_emo_text"] if c in cols)
    ecol = cols["emotion"]
    app = {}
    fix = {("Unfairness", "social_norms"): 1, ("Loss", "accept_conseq"): -1}  # item wording: Troiano et al. (2023)
    amap = {c: [[n, fix.get((c, n), s)] for n, s in parts] for c, parts in cmap["appraisal_map"].items()}
    if amap != cmap["appraisal_map"]:
        log("Đã sửa chiều ánh xạ crowd-enVENT (social_norms = vi phạm chuẩn mực → +1; accept_conseq → đảo) so với tbox.json cũ.")
    for concept, parts in amap.items():
        found = []
        for name, sign in parts:
            c = next((cols[k] for k in cols if k.replace(" ", "_") == name or name in k.replace(" ", "_")), None)
            if c is not None:
                found.append((c, sign))
        app[concept] = found
    log("crowd-enVENT text column:", tcol, "| appraisal mapping:", {k: [c for c, _ in v] for k, v in app.items()})

    def frame(df):
        out = pd.DataFrame({"text": df[tcol].astype(str), "label_raw": df[ecol].astype(str).str.lower().str.strip()})
        out["label"] = out["label_raw"].map(lambda x: cmap["emotion_map"].get(x, "UNMAPPED"))
        for concept, found in app.items():
            if not found:
                out["gold_" + concept] = np.nan
                continue
            vals = []
            for c, s in found:
                v = pd.to_numeric(df[c], errors="coerce")
                vals.append(v if s > 0 else 6 - v)
            out["gold_" + concept] = np.nanmean(np.vstack([v.values for v in vals]), axis=0)
        return out
    data = frame(base)
    data = data.drop_duplicates("text").reset_index(drop=True)
    if val:
        vt = set(pd.concat(val)[next(c for c in val[0].columns if c.lower() in ("generated_text", "text"))].astype(str)) if any(
            c.lower() in ("generated_text", "text") for c in val[0].columns) else set()
        test = data[data["text"].isin(vt)]
        rest = data[~data["text"].isin(vt)]
    else:
        test, rest = None, data
    rest = rest.sample(frac=1.0, random_state=13).reset_index(drop=True)
    if test is None or len(test) == 0:
        n = len(rest)
        test, rest = rest.iloc[: int(0.18 * n)], rest.iloc[int(0.18 * n):]
    nd = int(0.1 * len(rest))
    out = {"train": rest.iloc[nd:].reset_index(drop=True), "dev": rest.iloc[:nd].reset_index(drop=True), "test": test.reset_index(drop=True)}
    log("crowd-enVENT splits:", {k: len(v) for k, v in out.items()}, "| label dist:", out["train"]["label"].value_counts().to_dict())
    return out


def gold_concepts_from_crowd(df, concepts):
    """Binarise 1..5 ratings: >=4 -> 1, <=2 -> 0, otherwise masked."""
    y = np.zeros((len(df), len(concepts)), dtype=np.float32)
    m = np.zeros_like(y)
    for k, c in enumerate(concepts):
        col = "gold_" + c
        if col not in df:
            continue
        v = df[col].values.astype(float)
        y[:, k] = (v >= 4).astype(np.float32)
        m[:, k] = ((v >= 4) | (v <= 2)).astype(np.float32)
    return y, m


VN_CONCEPT_SOURCES = ("silver", "gold", "none")
DEFAULT_VN_CONCEPTS = "silver"


GOLD_NAMES = ("vsmec_gold_appraisal_human.csv", "vsmec_gold_appraisal_adjudicated.csv")


def human_reference_info(res):
    """lib 4.3.2: which human annotation is the reference for the 200 UIT-VSMEC test items (annotation/human_reference.json)."""
    p = os.path.join(res, "annotation", "human_reference.json")
    return load_json(p) if os.path.exists(p) else {}


def _find_gold_file(res):
    """Human appraisal labels used as the test reference. Order (lib 4.3.2): OCAB_GOLD (explicit path) -> the file named in
    ocab-resources/annotation/human_reference.json -> the human file shipped in ocab-resources -> an uploaded file in
    another input dataset. The shipped reference wins over stray uploads, so an old annotator's file attached by mistake
    cannot silently change Tables 10 and 16."""
    env = os.environ.get("OCAB_GOLD")
    if env and os.path.exists(env):
        return env
    info = human_reference_info(res)
    shipped = [os.path.join(res, "annotation", info["gold_file"])] if info.get("gold_file") else []
    shipped += [os.path.join(res, "annotation", n) for n in GOLD_NAMES]
    for p in shipped:
        if os.path.exists(p):
            return p
    cands = _local_find([f"/kaggle/input/**/{n}" for n in GOLD_NAMES])
    cands = [p for p in cands if "section7_tables" not in p]  # only an explicitly uploaded file counts as gold
    return cands[0] if cands else None


def _find_silver_file(res):
    cands = _local_find(["/kaggle/input/**/vsmec_appraisal_silver.csv"])
    cands = [c for c in cands if not c.startswith(res)] or [os.path.join(res, "annotation", "vsmec_appraisal_silver.csv")]
    return cands[0] if os.path.exists(cands[0]) else None


def load_vn_concepts(res, source=DEFAULT_VN_CONCEPTS):
    """Vietnamese appraisal concept labels for the 800-item UIT-VSMEC subset (Section 6.1).

    source = "gold":   human annotation (annotation/human_reference.json -> vsmec_gold_appraisal_human.csv; error if missing)
             "silver": LLM annotation (vsmec_appraisal_silver.csv, Claude, text only; see annotation/silver_report.json)
             "none":   no Vietnamese concept supervision
    Returns (DataFrame with item_id, split, row_index and concept columns, provenance dict) or (None, provenance)."""
    if source not in VN_CONCEPT_SOURCES:
        raise ValueError(f"vn_concepts must be one of {VN_CONCEPT_SOURCES}, got {source!r}")
    prov = {"source": source, "file": None}
    if source == "none":
        return None, prov
    path = _find_gold_file(res) if source == "gold" else _find_silver_file(res)
    if path is None:
        raise FileNotFoundError(f"vn_concepts={source!r} nhưng không tìm thấy file nhãn khái niệm tiếng Việt tương ứng")
    g = pd.read_csv(path, encoding="utf-8-sig")  # lib 4.4: files saved by the web tools start with a BOM
    if "xong" in g.columns and (pd.to_numeric(g["xong"], errors="coerce") != 1).any():
        log(f"CẢNH BÁO: {int((pd.to_numeric(g['xong'], errors='coerce') != 1).sum())} câu trong {os.path.basename(path)} "
            "chưa phân xử xong (xong != 1); các ô chưa quyết định được coi là 'Không rõ'.")
    key = pd.read_csv(os.path.join(res, "annotation", "sample_key.csv"))
    g = g.merge(key[["item_id", "split", "row_index"]], on="item_id")
    prov.update(file=path, n_items=int(len(g)), n_train=int((g.split == "train").sum()), n_test=int((g.split == "test").sum()))
    log(f"Vietnamese appraisal concepts ({source}):", len(g), "items from", path)
    return g, prov


def load_vn_gold(res, concepts=None):
    """Backward-compatible alias: human gold only (None if absent)."""
    try:
        return load_vn_concepts(res, "gold")[0]
    except FileNotFoundError:
        return None


def load(name, res, tbox_raw):
    if name in ("uit-vsmec", "uit-vsfc"):
        sp = load_uit(res, name)
        labels = tbox_raw["dataset_labels"][name]["labels"]
        return sp, labels
    if name == "goemotions":
        sp, names = load_goemotions()
        return sp, names
    if name == "vigoemotions":
        names = tbox_raw["goemotions_labels"]
        return load_vigoemotions(names), names
    if name == "crowd-envent":
        return load_crowd(tbox_raw), list(tbox_raw["emotions"])
    raise KeyError(name)


# ----------------------------------------------------------------------------- segmentation
class Segmenter:
    """Word segmentation for PhoBERT: VnCoreNLP RDRSegmenter (needs Java), fallback PyVi."""

    def __init__(self):
        self.backend, self.model = None, None
        self.cache_path = os.path.join(CACHE, "segment_cache.json")
        self.cache = load_json(self.cache_path) if os.path.exists(self.cache_path) else {}

    def _init(self):
        if self.backend:
            return
        try:
            import py_vncorenlp
            d = os.path.join(TMP, "vncorenlp")
            os.makedirs(d, exist_ok=True)
            if not os.path.exists(os.path.join(d, "VnCoreNLP-1.2.jar")):
                py_vncorenlp.download_model(save_dir=d)
            cwd = os.getcwd()
            self.model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=d)
            os.chdir(cwd)
            self.backend = "vncorenlp"
        except Exception as e:  # pragma: no cover
            log("VnCoreNLP không dùng được (", repr(e)[:120], ") -> dùng PyVi. Ghi chú điều này trong bài báo.")
            from pyvi import ViTokenizer
            self.model = ViTokenizer
            self.backend = "pyvi"

    def __call__(self, texts):
        todo = [t for t in set(texts) if t not in self.cache]
        if todo:
            self._init()
            for t in todo:
                if self.backend == "vncorenlp":
                    s = " ".join(self.model.word_segment(t)) if t.strip() else t
                else:
                    s = self.model.tokenize(t)
                self.cache[t] = s
            save_json(self.cache, self.cache_path)
        return [self.cache[t] for t in texts]


# ----------------------------------------------------------------------------- sampling
def subsample(df, frac=None, kshot=None, seed=0, label_col="label"):
    if frac is None and kshot is None:
        return df
    rnd = np.random.RandomState(seed)
    if label_col not in df:  # multi-label: plain random fraction
        n = max(1, int(round(len(df) * (frac or 1.0))))
        return df.iloc[rnd.permutation(len(df))[:n]].reset_index(drop=True)
    parts = []
    for lab, g in df.groupby(label_col):
        idx = rnd.permutation(len(g))
        k = kshot if kshot is not None else max(1, int(round(len(g) * frac)))
        parts.append(g.iloc[idx[: min(k, len(g))]])
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def legacy_vectors(res, texts, dataset):
    """24-dim vectors from the original OntologyEngine (RawGate baseline); cached."""
    key = hashlib.sha1(("|".join(texts) + dataset).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f"legacy_{dataset}_{key}.npy")
    if os.path.exists(path):
        return np.load(path)
    import sys
    sys.path.insert(0, os.path.join(res, "legacy"))
    from src.ontology_engine import OntologyEngine, VSFCOntologyEngine
    if dataset == "uit-vsfc":
        eng = VSFCOntologyEngine(os.path.join(res, "ontology", "ekman_appraisal_ontology.rdf"), verbose=False)
    else:
        eng = OntologyEngine(os.path.join(res, "ontology", "ekman_appraisal_ontology_v1.rdf"), verbose=False)
    V = np.stack([eng.getvector(t) for t in texts]).astype(np.float32)
    np.save(path, V)
    return V
