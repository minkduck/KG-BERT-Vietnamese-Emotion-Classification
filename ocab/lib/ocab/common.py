"""Shared paths, registries and small utilities for the OCAB Section-7 experiments."""
import glob, hashlib, json, os, random, time

import numpy as np

WORK = os.environ.get("OCAB_WORK", "/kaggle/working")
TMP = os.environ.get("OCAB_TMP", "/tmp/ocab")
RESULTS = os.path.join(WORK, "results")
CACHE = os.path.join(WORK, "cache")
TABLES = os.path.join(WORK, "section7_tables")
for _d in (RESULTS, CACHE, TMP, TABLES):
    os.makedirs(_d, exist_ok=True)


RES_EXTRACT = "/tmp/ocab-resources"  # lib 4.3.1: where a zipped ocab-resources dataset is unpacked


def extract_zipped_resources():
    """Kaggle sometimes keeps an uploaded .zip as a file instead of unpacking it into the dataset. If no tbox/tbox.json
    is mounted, unpack the first archive under /kaggle/input that contains one into RES_EXTRACT (once)."""
    if glob.glob(os.path.join(RES_EXTRACT, "**/tbox/tbox.json"), recursive=True):
        return RES_EXTRACT
    import zipfile
    for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):
        try:
            with zipfile.ZipFile(z) as zf:
                if any(n.replace("\\", "/").endswith("tbox/tbox.json") for n in zf.namelist()):
                    zf.extractall(RES_EXTRACT)
                    print("Dataset chứa file .zip chưa được Kaggle giải nén → đã giải nén", z, "vào", RES_EXTRACT)
                    return RES_EXTRACT
        except Exception as e:
            print("Bỏ qua", z, repr(e)[:200])
    return None


def find_resources():
    """Locate the uploaded 'ocab-resources' Kaggle dataset (any folder containing tbox/tbox.json)."""
    env = os.environ.get("OCAB_RES")
    if env and os.path.exists(os.path.join(env, "tbox", "tbox.json")):
        return env
    hits = sorted(glob.glob("/kaggle/input/**/tbox/tbox.json", recursive=True))
    hits += sorted(glob.glob(os.path.join(os.getcwd(), "**/tbox/tbox.json"), recursive=True))
    if not hits and extract_zipped_resources():
        hits = sorted(glob.glob(os.path.join(RES_EXTRACT, "**/tbox/tbox.json"), recursive=True))
    if not hits:
        seen = sorted(glob.glob("/kaggle/input/*/*")) + sorted(glob.glob("/kaggle/input/*/*/*/*"))
        print("Các mục đang có trong /kaggle/input:", *seen[:30], sep="\n  ")
        raise FileNotFoundError("Không tìm thấy dataset tài nguyên (thư mục chứa tbox/tbox.json, kể cả trong file .zip). "
                                "Hãy Add Input dataset 'ocab-resources' và chờ trang dataset xử lý xong (hết chữ Processing).")
    roots = [os.path.dirname(os.path.dirname(h)) for h in hits]

    def ver(r):
        try:
            v = json.load(open(os.path.join(r, "VERSION.json"), encoding="utf-8")).get("lib_version", "0")
            return tuple(int(x) for x in str(v).split("."))
        except Exception:
            return (0,)
    best = max(roots, key=ver)  # several resource datasets attached -> the newest one wins
    if len(set(roots)) > 1 and not getattr(find_resources, "_warned", False):
        print("Cảnh báo: có", len(set(roots)), "dataset tài nguyên được gắn; dùng bản mới nhất:", best, "– nên gỡ các bản cũ.")
        find_resources._warned = True
    return best


BACKBONES = {
    "phobert-base": dict(hf="vinai/phobert-base-v2", segment=True, large=False, lang="vi"),
    "phobert-large": dict(hf="vinai/phobert-large", segment=True, large=True, lang="vi"),
    "visobert": dict(hf="uitnlp/visobert", segment=False, large=False, lang="vi"),
    "xlmr-base": dict(hf="FacebookAI/xlm-roberta-base", segment=False, large=False, lang="multi"),
    "xlmr-large": dict(hf="FacebookAI/xlm-roberta-large", segment=False, large=True, lang="multi"),
    "roberta-base": dict(hf="FacebookAI/roberta-base", segment=False, large=False, lang="en"),
}

DATASETS = {
    "uit-vsmec": dict(task="single", lang="vi", max_epochs=15),
    "uit-vsfc": dict(task="single", lang="vi", max_epochs=8),
    "vigoemotions": dict(task="multi", lang="vi", max_epochs=6),
    "goemotions": dict(task="multi", lang="en", max_epochs=4),
    "crowd-envent": dict(task="single", lang="en", max_epochs=8),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


CODE_VERSION = "5"  # bump when a fix changes results, so cached runs are not reused
LIB_VERSION = "4.5.1"  # bump on every code change; the notebook uses the newest of (embedded code, code inside ocab-resources)


def resources_version(res=None):
    try:
        return load_json(os.path.join(res or find_resources(), "VERSION.json"))
    except Exception:
        return {"resources_version": "≤2 (không có VERSION.json)"}


def run_id(spec):
    keys = {k: v for k, v in sorted(spec.items()) if k not in ("job", "note", "row", "shard_key") and not k.startswith("_")}
    keys["_code"] = CODE_VERSION
    h = hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]
    name = f"{spec.get('system')}_{spec.get('dataset')}_{spec.get('backbone')}_s{spec.get('seed')}"
    return f"{name}_{h}"


import functools


@functools.lru_cache(maxsize=1)
def _input_result_dirs():
    return tuple(sorted(set(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/results/*/*.json", recursive=True))))


def result_dirs():
    return [RESULTS] + [d for d in _input_result_dirs() if os.path.abspath(d) != os.path.abspath(RESULTS)]


def find_result(rid, job):
    for d in result_dirs():
        p = os.path.join(d, job, rid + ".json")
        if os.path.exists(p):
            return p
    return None


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
