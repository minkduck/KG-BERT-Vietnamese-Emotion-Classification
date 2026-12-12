"""Assemble OCAB_Section7_Kaggle.ipynb from the library sources."""
import json, os

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "ocab")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "OCAB_Section7_Kaggle.ipynb")
MODULES = ["__init__", "common", "onto", "data", "models", "metrics", "train", "plan", "worker", "llm", "stats", "jobs"]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md("""
# OCAB – Thực nghiệm cho toàn bộ Mục 7 (bài KBS_Duc.docx)

Notebook này chạy mọi thực nghiệm còn để **[TBD]** trong Mục 7 và tự tổng hợp thành Bảng 11–16 và Hình 6:

| JOB | Mục / bảng trong bài | Ghi chú |
|---|---|---|
| `tbox_expert` (phiên TBox-R, lần 2) | Mục 7.5, Bảng 21: phân tích độ nhạy theo TBox đã được hai chuyên gia ngôn ngữ sửa (TBox-R) | **Phiên hiện tại (lib 4.5.1, ocab-resources 4.9): GPU T4 x2 + Internet + HF_TOKEN, ~2,5–3 giờ. TRƯỚC KHI CHẠY: đăng nhập huggingface.co bằng tài khoản của HF_TOKEN, mở https://huggingface.co/vinai/phobert-base-v2 và chấp nhận điều kiện truy cập (phiên 10/12 bị lỗi 403 "gated repo" ở cả 30 run PhoBERT-base).** 50 run còn lại: OCAB (PhoBERT-base) + TBox-R × 10 seed → PhoBERT-base, chỉ bỏ định nghĩa Other × 10 → PhoBERT-large, TBox-R nhưng giữ định nghĩa Other × 10 → PhoBERT-base, chỉ đổi Sadness × 10 → PhoBERT-base, chỉ đổi bao hàm/loại trừ × 10. 28 run của phiên 10/12 (PhoBERT-large + few-shot) đã có trong `previous_results`, không chạy lại. Notebook kiểm tra quyền truy cập từng backbone trước khi chạy và bỏ qua (có cảnh báo) các run có backbone không truy cập được. |
| `annotation_alpha` | Bảng 10 (α H1–H2, H1–LLM, H2–LLM, Adj.–LLM), cột CVR (annot.) của Bảng 16, F1 khái niệm, Bảng 17 (độ bền theo tham chiếu), Bảng 18 | **Đã chạy 08/12 (lib 4.4.2, ocab-resources 4.6).** Tham chiếu người = **nhãn đã phân xử** (B và D, chuyên gia E1 phân xử 503 điểm bất đồng; `annotation/vsmec_gold_appraisal_adjudicated.csv`). Nhãn người tham chiếu H1 = **người B**, người gán nhãn độc lập thứ hai H2 = **người D** (`annotation/human_reference.json`); nhãn của người A không được dùng. Chỉ tính lại từ kết quả đã có sẵn trong `ocab-resources` 4.4 (1060 file của các phiên finish + gate) – **không cần GPU, không cần HF_TOKEN, không cần Add Input output cũ**; Accelerator = None, ~5 phút. |
| `finish` (phiên ABox đã duyệt) | Bảng 19, dòng "Revised ABox (curator-approved changes)"; cột Curator decision của Bảng 15 | **Đã chạy 09/12 (lib 4.4.3, ocab-resources 4.7), 12/12 run.** Quyết định của chuyên gia ngôn ngữ E2 (`abox/abox_revisions_curated.csv`: 133 chấp nhận, 30 giữ gốc, 24 không chắc) có sẵn trong dataset; notebook tạo `theta_curated.npy` rồi chỉ chạy 12 run chuyển giao còn thiếu (ViGoEmotions và UIT-VSFC × ViSoBERT và XLM-R-base × 3 seed). Mọi run khác đã có trong `previous_results`. |
| `finish` | phần còn lại của Mục 7 | **Phiên cuối (lib 4.2), ~4–5 giờ trên T4 x2.** Kết quả đã gộp của phiên ext + final có sẵn trong `ocab-resources` 4.2 – KHÔNG cần Add Input output cũ. Cần HF_TOKEN (dừng ngay nếu không tải được ViGoEmotions). Chạy: chọn thiết lập 28 nhãn trên dev ViGoEmotions → chạy lại OCAB/Semantic/Fuzzy trên ViGoEmotions → OCAB/Semantic/Fuzzy trên GoEmotions → cột ViGoEmotions của Bảng 15 (và dòng curator-approved nếu có file chuyên gia) → Llama-3.1-8B (nếu có quyền) → seed 4–5 cho Hình 6. |
| `final` | bổ sung cho `ext` | **Dùng sau phiên `ext`** (Add Input output của phiên ext): chọn thiết lập cho bộ 28 nhãn trên dev ViGoEmotions rồi chạy lại OCAB/Semantic/Fuzzy loss trên ViGoEmotions; thêm seed 6–10 cho UIT-VSMEC; Bảng 15; GoEmotions; seed thứ 3 cho Hình 6; chạy lại LLM với cách chấm điểm đã sửa. ~12 GPU-giờ ≈ 6–7 giờ trên T4 x2. |
| `ext` | toàn Mục 7 (Bảng 10–16, Hình 6, 7.7) | Một phiên ~10 giờ trên T4 x2, hàng đợi ưu tiên: tune + chọn learning rate PhoBERT-large → UIT-VSMEC (5 seed) → Bảng 12 (3 seed) → UIT-VSFC (5 seed) → ViGoEmotions → Hình 6 → few-shot → chuyển giao ABox → GoEmotions; rồi Qwen/Llama, xuất ABox, tổng hợp. Phần chưa xong tự chạy tiếp ở phiên sau. |
| `core` | 7.1–7.4 (Bảng 11–14, Hình 6) | Bản rút gọn ~6 giờ (3 seed). Một phiên ~6 giờ trên T4 x2: tinh chỉnh nhanh rồi chạy các run quan trọng nhất theo thứ tự ưu tiên (UIT-VSMEC trước), thêm Qwen2.5-7B và xuất ABox. Phần chưa xong tự chạy tiếp ở phiên sau. |
| `smoke` | – | Chạy thử toàn bộ đường ống với dữ liệu rất nhỏ (~20–40 phút). Chỉ cần khi sửa mã. |
| `check_ontology` | 5.2 | HermiT (tính nhất quán, lớp không thoả mãn) + SHACL cho VEO-A |
| `tune` | Bảng 10 | Chọn λ_c, λ_ax, ρ, β, λ_s trên tập dev UIT-VSMEC → `best_hparams.json` |
| `main` | 7.1 (Bảng 11), 7.4 (Bảng 13) | Có thể chia nhỏ bằng `DATASETS_MAIN` |
| `curves` | 7.2 (Hình 6) | 1%–100% dữ liệu |
| `controls` | 7.3 (Bảng 12) | TBox-shuffled, ABox-shuffled, random axioms, axiom dropout… |
| `abox_export` | 7.5 (Bảng 14) | Xuất ABox đã sửa (RDF + PROV-O) và danh sách cho chuyên gia duyệt |
| `abox_transfer` | 7.5 (Bảng 15) | Chạy sau `abox_export` (và sau khi chuyên gia duyệt nếu có) |
| `fewshot` | 7.6 (Bảng 16) | Tiền huấn luyện appraisal trên crowd-enVENT rồi few-shot tiếng Việt |
| `llm` | 7.1, 7.7 | Qwen2.5-7B / Llama-3.1-8B (4-bit) và tuỳ chọn LLM thương mại |
| `annotation_alpha` | 6.1 | Krippendorff α cho tập vàng appraisal tiếng Việt |
| `aggregate` | toàn Mục 7 | Chỉ tổng hợp bảng/hình từ các kết quả đã có |

**Cách dùng ngắn gọn:** (1) Add Input dataset `ocab-resources`; (2) bật GPU **T4 x2** và **Internet**; (3) đặt `JOB` và `BUDGET` ở ô cấu hình; (4) *Save Version → Save & Run All*. Mỗi phiên tối đa ~11 giờ; các run đã xong được bỏ qua ở phiên sau nếu bạn Add Input output của phiên trước. Hướng dẫn chi tiết: file `HUONG_DAN_KAGGLE.md`.
"""),
code("""
# ======================= CẤU HÌNH =======================
JOB = "tbox_expert"    # tbox_expert (lib 4.5.1: 50 run còn lại với TBox-R và các thành phần, GPU T4 x2 ~2,5–3 giờ) | finish (lib 4.4.3: đã chạy 09/12) | annotation_alpha (lib 4.4.2: nhãn đã phân xử, α B–D–Adj–LLM, bảng độ bền, α người B–LLM + mọi bảng theo nhãn người B, CPU ~5 phút) | finish (lib 4.2, ~4–5 giờ) | final | ext (~10 giờ) | core (~6 giờ) | smoke | check_ontology | tune | main | curves | controls | abox_export | abox_transfer | fewshot | llm | annotation_alpha | aggregate
BUDGET = "ext"         # finish, final và ext dùng "ext"; core dùng "core" | standard | paper | lite – các job lẻ (tune, main, …) dùng budget này
DATASETS_MAIN = None   # ví dụ ["uit-vsmec"] hoặc ["uit-vsfc"] để chia job main thành nhiều phiên
N_GPUS = None          # None = tự nhận (T4 x2 -> 2 worker song song)
HOURS = 4.0            # thời gian nhận run mới trên GPU; run nào không kịp xong trước mốc này để dành cho phiên sau (tối đa ~10.5)
                       # finish: ~3 giờ cho phần bắt buộc + ~1 giờ seed 4–5 của Hình 6 (+ ~0,5 giờ Llama) → 5.0 là đủ
REQUIRE_VIGO = True    # finish: DỪNG NGAY (trước khi dùng GPU) nếu không tải được ViGoEmotions, thay vì bỏ qua như phiên final
CORE_LLM = True        # JOB="ext"/"core": sau phần GPU, chạy Qwen2.5-7B 0-shot và 2-shot (và Llama-3.1-8B nếu có quyền) trên UIT-VSMEC
BACKUP_REPO = ""  # tuỳ chọn, rất nên dùng: "ten-tai-khoan-hf/ocab-results" – sao lưu kết quả lên dataset HF riêng tư mỗi 30 phút
                       # (HF_TOKEN phải có quyền WRITE). Phiên sau tự khôi phục từ đây, kể cả khi output Kaggle bị mất.

LLM_MODELS_TO_RUN = ["qwen2.5-7b", "llama3.1-8b"]   # Llama cần HF_TOKEN đã được cấp quyền
LLM_DATASETS = ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions"]
LLM_SHOTS = [0, 2]                                   # 0-shot và 2 ví dụ/lớp (few-shot)
LLM_MAX_TEST_MULTI = 1000                            # lấy mẫu tập test cho ViGoEmotions/GoEmotions (ghi rõ trong bài)
RUN_COMMERCIAL_LLM = False                           # cần LLM_API_KEY, LLM_MODEL (và LLM_BASE_URL) trong Kaggle Secrets
SMOKE_LLM = True                                     # trong JOB smoke: thử nhanh Qwen trên 20 câu (không đưa vào bảng)

EXTRA_SPEC = {}        # ghi đè cho MỌI run, ví dụ {"bs": 8, "accum": 4} nếu hết bộ nhớ GPU. Giữ nguyên giữa các phiên!

# Nhãn khái niệm appraisal tiếng Việt (800 câu UIT-VSMEC, Mục 6.1) dùng để GIÁM SÁT tầng khái niệm khi huấn luyện:
#   "silver" = nhãn do LLM (Claude) gán, có sẵn trong ocab-resources (mặc định)
#   "gold"   = nhãn người đã phân xử (cần dataset chứa vsmec_gold_appraisal_adjudicated.csv)
#   "none"   = không giám sát khái niệm tiếng Việt
# Chỉ ảnh hưởng các run UIT-VSMEC. QUYẾT ĐỊNH TRƯỚC KHI CHẠY tune/main và giữ nguyên đến hết (đổi giữa chừng = chạy lại UIT-VSMEC).
# F1 khái niệm trên 200 câu test luôn được tính lại lúc tổng hợp, theo nhãn người nếu có, không cần huấn luyện lại.
VN_CONCEPTS = "silver"
import os, json
os.environ["OCAB_EXTRA"] = json.dumps(EXTRA_SPEC)
os.environ["OCAB_VN_CONCEPTS"] = VN_CONCEPTS
os.environ["OCAB_JOB"] = JOB
os.environ["OCAB_BACKUP_REPO"] = BACKUP_REPO
"""),
code("""
# Cài thư viện (cần bật Internet). torch, transformers, datasets, sklearn đã có sẵn trên Kaggle.
!pip -q install py_vncorenlp pyvi rdflib unidecode sentence-transformers bitsandbytes accelerate owlready2 pyshacl 2>&1 | tail -n 2
# Java cho VnCoreNLP (tách từ PhoBERT) và HermiT
!which java > /dev/null || (apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless > /dev/null); java -version 2>&1 | head -n 1
"""),
code("""
# Đọc Kaggle Secrets (Add-ons -> Secrets): HF_TOKEN (bắt buộc cho ViGoEmotions và Llama), LLM_API_KEY / LLM_BASE_URL / LLM_MODEL (tuỳ chọn)
import os
try:
    from kaggle_secrets import UserSecretsClient
    _sc = UserSecretsClient()
    for k in ["HF_TOKEN", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
        try:
            v = _sc.get_secret(k)
            if v:
                os.environ[k] = v
        except Exception:
            pass
except ImportError:
    pass
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]
print({k: ("đã đặt" if os.environ.get(k) else "chưa đặt") for k in ["HF_TOKEN", "LLM_API_KEY", "LLM_MODEL"]})
"""),
md("## Mã nguồn thư viện `ocab` (ghi ra /kaggle/working/ocab_lib)\nCác ô dưới đây chỉ ghi file; không cần sửa trừ khi muốn thay đổi phương pháp.")]

for m in MODULES:
    src = open(os.path.join(LIB, m + ".py"), encoding="utf-8").read() if m != "__init__" else '"""OCAB library for the Section 7 experiments."""\n'
    cells.append(code(f"%%writefile /kaggle/working/ocab_lib/ocab/{m}.py\n" + src))

cells[-len(MODULES)] = code("import os\nos.makedirs('/kaggle/working/ocab_lib/ocab', exist_ok=True)\n" +
                            "open('/kaggle/working/ocab_lib/ocab/__init__.py', 'w').write('\"\"\"OCAB library for the Section 7 experiments.\"\"\"\\n')")

cells += [
md("## Khởi tạo"),
code("""
import sys, glob, json, importlib, shutil, re

def _libver(p):
    m = re.search(r'LIB_VERSION = "([0-9.]+)"', open(p, encoding="utf-8").read()) if os.path.exists(p) else None
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)

# Nếu dataset ocab-resources chứa mã mới hơn mã nhúng trong notebook thì dùng mã của dataset
# (từ nay bản sửa lỗi chỉ cần tải New Version của dataset, không cần import lại notebook).
_EMB = "/kaggle/working/ocab_lib/ocab"
# Kaggle có lúc giữ nguyên file .zip khi tải lên dataset: nếu không thấy tbox/tbox.json thì giải nén ra /tmp/ocab-resources
sys.path.insert(0, "/kaggle/working/ocab_lib")
from ocab import common as _c0
if not glob.glob("/kaggle/input/**/tbox/tbox.json", recursive=True):
    _c0.extract_zipped_resources()
_cands = sorted(glob.glob("/kaggle/input/**/lib/ocab/common.py", recursive=True)
                + glob.glob("/tmp/ocab-resources/**/lib/ocab/common.py", recursive=True), key=_libver)
if _cands and _libver(_cands[-1]) > _libver(_EMB + "/common.py"):
    for f in glob.glob(os.path.join(os.path.dirname(_cands[-1]), "*.py")):
        shutil.copy(f, _EMB)
    print("Dùng mã mới hơn trong dataset:", os.path.dirname(_cands[-1]))
# Xoá mã cũ còn trong bộ nhớ (khi chạy lại trong cùng phiên tương tác) để chắc chắn dùng đúng mã vừa ghi
for _m in [m for m in list(sys.modules) if m == "ocab" or m.startswith("ocab.")]:
    del sys.modules[_m]
importlib.invalidate_caches()
if "/kaggle/working/ocab_lib" not in sys.path:
    sys.path.insert(0, "/kaggle/working/ocab_lib")
import torch
from ocab import common, plan as PL, jobs as JB, stats as ST
print("GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "KHÔNG CÓ GPU")
RES = common.find_resources(); print("Tài nguyên:", RES)
_rv = common.resources_version(RES)
print(f"\\n===== OCAB lib {common.LIB_VERSION} (code {common.CODE_VERSION}) · ocab-resources {_rv.get('resources_version')} =====\\n")
if VN_CONCEPTS == "silver" and not os.path.exists(os.path.join(RES, "annotation", "vsmec_appraisal_silver.csv")):
    raise RuntimeError("Dataset ocab-resources đang dùng là bản CŨ (chưa có nhãn silver). Hãy tải ocab-resources.zip mới "
                       "thành New Version của dataset, rồi ở thanh bên phải bấm vào dataset → chọn phiên bản mới nhất (Latest).")
JB.sync_previous_results()
JB.hf_restore()   # chỉ khi BACKUP_REPO được đặt
if not BACKUP_REPO:
    print("LƯU Ý: chạy bằng Save Version → Save & Run All (Commit) để output được Kaggle lưu lại kể cả khi bạn không ở máy; "
          "đặt BACKUP_REPO để có thêm bản sao trên Hugging Face.")
for job in (["tbox_expert", "finish", "final", "ext"] if BUDGET == "ext" else ["core"]) + ["tune", "main", "curves", "controls", "abox_transfer", "fewshot"]:
    s = PL.unique(PL.plan(job, BUDGET, DATASETS_MAIN if job == "main" else None))
    left = [x for x in s if x.get("_needs") or not common.find_result(common.run_id(x), x["job"])]
    print(f"{job:14s} {len(s):4d} run, còn {len(left):4d}  ~{PL.estimate_hours(left):6.1f} GPU-giờ (ước lượng, T4)")
"""),
md("## Chạy job đã chọn"),
code("""
if JOB == "smoke":
    JB.check_data()
    JB.launch(PL.unique(PL.plan("smoke", BUDGET)), "smoke", N_GPUS, HOURS, poll=60)
    import numpy as np
    ok = [json.load(open(p)) for p in glob.glob("/kaggle/working/results/smoke/*.json")]
    ok = [r for r in ok if r["rid"] == common.run_id(r["spec"])]  # only runs of the current code version
    for r in sorted(ok, key=lambda r: r["spec"]["row"]):
        z = np.load(f"/kaggle/working/results/smoke/{r['rid']}.npz")
        P = z["P"].astype(float)
        ncls = len(np.unique(P.argmax(1))) if P.ndim == 2 and z["y"].ndim == 1 else "-"
        ex = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in (r.get("extras") or {}).items()}
        print(f"OK  {r['spec']['row']:20s} {r['spec']['dataset']:13s} F1={r['test']['macro_f1']:5.1f} lớp_dự_đoán={ncls} {ex}")
    done_rids = {r["rid"] for r in ok}
    for p in glob.glob("/kaggle/working/results/errors/smoke_*.json"):
        e = json.load(open(p))
        if common.run_id(e["spec"]) in done_rids:
            continue  # lỗi cũ, đã chạy lại thành công
        print("LỖI", e["spec"]["row"], e["spec"]["dataset"]); print(e["error"][-1500:])
    print(f"{len(ok)} run smoke thành công. Lưu ý: run ViGoEmotions/GoEmotions/crowd-enVENT lỗi nếu thiếu HF_TOKEN hoặc dữ liệu.")
    for p in glob.glob("/kaggle/working/results/pretrain/*.json"):
        print("pretrain:", {k: v for k, v in json.load(open(p)).items() if k not in ("spec",)})
    JB.check_ontology()
    if SMOKE_LLM:
        from ocab import llm as LL
        for ds, n in [("uit-vsmec", 20), ("goemotions", 8)]:
            try:
                r = LL.run_local("qwen2.5-7b", ds, shots=2, max_test=n, consistency_n=5 if ds == "uit-vsmec" else 0, subdir="smoke_llm")
                print("LLM smoke", ds, r["test"], r["timing"], r.get("label_level_cvr"))
            except Exception as e:
                print("LLM smoke LỖI", ds, repr(e)[:400])
elif JOB in ("core", "ext", "final", "finish"):
    import time as _time
    _t0 = _time.time()
    BUDGET = "core" if JOB == "core" else "ext"
    if JOB == "finish" and tuple(int(x) for x in str(_rv.get("resources_version", "0")).split(".")) < (4, 2):
        raise RuntimeError("JOB='finish' cần ocab-resources 4.2 (có sẵn kết quả đã gộp của phiên ext + final). Hãy tải "
                           "ocab-resources.zip mới thành New Version của dataset và chọn phiên bản mới nhất ở thanh bên phải.")
    print("Kiểm tra quyền truy cập Hugging Face:")
    _acc = JB.access_check(require_vigo=(JOB == "finish" and REQUIRE_VIGO))
    if JOB == "finish":
        # Bảng 15, dòng curator-approved: nếu chuyên gia đã duyệt (abox_revisions_curated.csv được Add Input) thì tạo
        # theta_curated.npy TRƯỚC khi lập hàng đợi để các run này được xếp lịch ngay trong phiên này
        if glob.glob("/kaggle/input/**/abox_revisions_curated.csv", recursive=True) and \
                not os.path.exists("/kaggle/working/results/abox/theta_curated.npy"):
            try:
                ST.abox_export(BUDGET)
            except Exception as e:
                print("Tạo theta_curated.npy lỗi:", repr(e)[:300])
    _q = PL.plan(JOB, BUDGET)
    _left = [s for s in _q if s.get("_needs") or not common.find_result(common.run_id(s), s['job'])]
    if JOB == "final" and len(_q) - len(_left) < 200:
        print("CẢNH BÁO: chỉ thấy", len(_q) - len(_left), "run đã xong. Bạn đã Add Input → Your Work → output của phiên ext chưa? "
              "Nếu chưa, phiên này sẽ chạy lại từ đầu và không đủ thời gian.")
    if JOB == "finish" and len(_q) - len(_left) < 400:
        raise RuntimeError(f"Chỉ thấy {len(_q) - len(_left)} run đã xong (cần ~410 từ phiên ext + final). Kiểm tra dataset "
                           "ocab-resources 4.2 có thư mục previous_results/results không.")
    print(f"Hàng đợi {JOB}: {len(_q)} run, {len(_left)} còn lại, ~{PL.estimate_hours(_left):.1f} GPU-giờ (2 GPU song song ≈ một nửa thời gian).")
    _llama_ok = str(_acc.get("llama3.1-8b", "")).startswith("OK")
    _llama_todo = _llama_ok and not os.path.exists("/kaggle/working/results/llm/llama3.1-8b_uit-vsmec_2shot_p2.json")
    if JOB == "finish" and not _llama_ok:
        print("Llama-3.1-8B: không có quyền → bỏ qua (dòng Llama của Bảng 11 sẽ được bỏ khỏi bài).")
    JB.launch(_q, JOB, N_GPUS, HOURS - (0.5 if (JOB == "finish" and _llama_todo) else 0.0))
    if not PL.best_hparams():
        print(f"CẢNH BÁO: chưa chọn được siêu tham số (tune chưa xong) – chạy lại JOB='{JOB}' ở phiên sau.")
    try:  # Bảng 14 (worker thường đã xuất; chạy lại để cập nhật bằng mọi run OCAB-large đã xong)
        out = ST.abox_export(BUDGET)
        if out is not None:
            print(out[0].head(20).to_string())
            JB.check_ontology(extra_nt=glob.glob("/kaggle/working/results/abox/revised_abox_*.nt"))
    except Exception as e:
        print("Xuất ABox bỏ qua:", repr(e)[:300])
    if CORE_LLM and _time.time() - _t0 < 10.8 * 3600:
        from ocab import llm as LL
        _llms = [("qwen2.5-7b", 0), ("qwen2.5-7b", 2)] + ([("llama3.1-8b", 2)] if str(_acc.get("llama3.1-8b", "")).startswith("OK") else [])
        for _m, _k in _llms:
            if _time.time() - _t0 > 11.0 * 3600:
                break
            try:
                _r = LL.run_local(_m, "uit-vsmec", shots=_k, max_test=None, consistency_n=0)
                print(_m, _k, "shot:", (_r or {}).get("test"))
            except Exception as e:
                print("LLM LỖI", _m, _k, repr(e)[:300])
    JB.hf_backup()
elif JOB == "tbox_expert":
    # lib 4.5: độ nhạy theo TBox đã được hai chuyên gia ngôn ngữ sửa (tbox/tbox_expert.json, phiếu N1 và N2 trong annotation/)
    if not os.path.exists(os.path.join(RES, "tbox", "tbox_expert.json")):
        raise RuntimeError("JOB='tbox_expert' cần ocab-resources 4.8 (có tbox/tbox_expert.json). Hãy tải ocab-resources.zip mới thành "
                           "New Version của dataset và chọn phiên bản mới nhất ở thanh bên phải.")
    if not PL.best_hparams() or not PL.best_lr():
        raise RuntimeError("Không thấy best_hparams.json / best_lr.json trong previous_results của ocab-resources: run TBox-R phải "
                           "dùng đúng thiết lập của các run TBox v1. Kiểm tra dataset ocab-resources 4.8.")
    print("Kiểm tra quyền truy cập Hugging Face (ViGoEmotions chỉ dùng cho cột CVR ngoài miền; thiếu thì cột này bỏ trống):")
    JB.access_check(require_vigo=False)
    _q = PL.plan("tbox_expert", "ext")
    _miss = [s for s in _q if not common.find_result(PL.v1_counterpart_id(s), s["_v1_job"])]
    print(f"TBox-R: {len(_q)} run; {len(_q) - len(_miss)} có run TBox v1 tương ứng trong previous_results"
          + (f"; THIẾU {len(_miss)} – các run này vẫn chạy nhưng không vào được bảng so sánh" if _miss else ""))
    _left = [s for s in _q if s.get("_needs") or not common.find_result(common.run_id(s), s["job"])]
    # lib 4.5.1: kiểm tra quyền đọc từng backbone trước (phiên 10/12: vinai/phobert-base-v2 trả 403 "gated repo", 30 run lỗi)
    _acc = JB.backbone_access({s["backbone"] for s in _left})
    for _bb, _st in _acc.items():
        print(f"  backbone {_bb}: {_st}")
    _bad = {bb for bb, st in _acc.items() if st != "OK"}
    if _bad:
        print("CẢNH BÁO: bỏ qua", sum(s["backbone"] in _bad for s in _left), "run vì không đọc được backbone", sorted(_bad),
              "– đăng nhập huggingface.co bằng tài khoản của HF_TOKEN, mở trang mô hình (ví dụ https://huggingface.co/vinai/phobert-base-v2), "
              "chấp nhận điều kiện truy cập, kiểm tra Secrets → HF_TOKEN đã bật cho notebook, rồi chạy lại phiên này.")
        _q = [s for s in _q if s["backbone"] not in _bad]
        _left = [s for s in _left if s["backbone"] not in _bad]
    print(f"Hàng đợi tbox_expert: {len(_q)} run, {len(_left)} còn lại, ~{PL.estimate_hours(_left):.1f} GPU-giờ (2 GPU song song ≈ một nửa).")
    JB.launch(_q, "tbox_expert", N_GPUS, HOURS)
    for _f in (ST.table_tbox_sensitivity, ST.table_tbox_fewshot):
        try:
            _t = _f("ext")
            print(_t.to_string(index=False) if _t is not None else f"{_f.__name__}: chưa có run")
        except Exception as e:
            print(_f.__name__, "lỗi:", repr(e)[:300])
    JB.hf_backup()
elif JOB == "check_ontology":
    JB.check_ontology()
elif JOB in ("tune", "main", "curves", "controls", "abox_transfer", "fewshot"):
    if JOB != "tune":
        _hp = PL.best_hparams()
        if not _hp:
            raise RuntimeError("Chưa có results/tune/best_hparams.json. Chạy JOB='tune' trước, rồi Add Input → Your Work → "
                               "output của phiên tune (các job sau dùng siêu tham số này và run_id phụ thuộc vào nó).")
        print("Siêu tham số OCAB từ tune:", _hp)
    if JOB == "main":
        JB.check_data()
    JB.launch(PL.unique(PL.plan(JOB, BUDGET, DATASETS_MAIN if JOB == "main" else None)), JOB, N_GPUS, HOURS)
    if JOB == "tune":
        _t = ST.table_tune(BUDGET)
        print(_t.head(12) if _t is not None else "Chưa có kết quả tune.")
        print("best_hparams:", PL.best_hparams() or "CHƯA CÓ")
elif JOB == "abox_export":
    out = ST.abox_export(BUDGET)
    if out is not None:
        print(out[0].to_string()); print(out[1].to_string())
        JB.check_ontology(extra_nt=glob.glob("/kaggle/working/results/abox/revised_abox_*.nt"))
elif JOB == "llm":
    from ocab import llm as LL
    for m in LLM_MODELS_TO_RUN:
        for ds in LLM_DATASETS:
            for k in LLM_SHOTS:
                try:
                    LL.run_local(m, ds, shots=k, max_test=LLM_MAX_TEST_MULTI if ds in ("vigoemotions", "goemotions") else None,
                                 consistency_n=300 if (ds == "uit-vsmec" and k > 0) else 0)
                except Exception as e:
                    print("LỖI", m, ds, k, repr(e)[:300])
    if RUN_COMMERCIAL_LLM:
        for ds in ["uit-vsmec", "uit-vsfc"]:
            for k in LLM_SHOTS:
                LL.run_api(ds, shots=k)
elif JOB == "annotation_alpha":
    if tuple(int(x) for x in str(_rv.get("resources_version", "0")).split(".")) < (4, 6):
        raise RuntimeError("JOB='annotation_alpha' với nhãn đã phân xử cần ocab-resources 4.6. Hãy tải ocab-resources.zip mới thành "
                           "New Version của dataset và chọn phiên bản mới nhất ở thanh bên phải.")
    _hr = json.load(open(os.path.join(common.find_resources(), "annotation", "human_reference.json")))
    print("Nhãn người tham chiếu:", _hr.get("annotators"), "→", _hr.get("gold_file"))
    _ta = JB.annotation_alpha()
    if _ta is not None:
        print("α trung bình theo cặp:", _ta.groupby("pair")["alpha"].mean().round(3).to_dict())
elif JOB == "aggregate":
    pass
else:
    raise ValueError(JOB)
"""),
md("## Tổng hợp Bảng 11–16 và Hình 6 (chạy sau mọi job)"),
code("""
md = ST.aggregate(BUDGET)
from IPython.display import Markdown, display, Image
display(Markdown(md))
if os.path.exists("/kaggle/working/section7_tables/fig6_learning_curves.png"):
    display(Image("/kaggle/working/section7_tables/fig6_learning_curves.png"))
JB.package_outputs()   # tải /kaggle/working/section7_outputs.zip (tab Output) và gửi lại để kiểm tra
"""),
md("""
### Sau khi chạy
* Tải `section7_outputs.zip` (tab **Output**) hoặc mở `section7_tables/section7_tables.md` để chép số liệu vào bài.
* Ở phiên tiếp theo: **Add Input → Your Work → output của chính notebook này** rồi đổi `JOB`; các run đã xong sẽ được bỏ qua và kết quả được gộp lại.
* Run lỗi được ghi trong `results/errors/`; log từng GPU ở `logs/`.
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                                              "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", OUT, len(cells), "cells")
