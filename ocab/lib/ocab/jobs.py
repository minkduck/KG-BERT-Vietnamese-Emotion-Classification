"""Non-training jobs: ontology checks (HermiT + SHACL), annotation agreement, launching GPU workers."""
import glob, json, os, shutil, subprocess, sys, time

import numpy as np
import pandas as pd

from .common import BACKBONES, CACHE, RESULTS, TABLES, TMP, WORK, find_resources, find_result, load_json, log, run_id, save_json


def _copy_tree_missing(src, dst_root):
    n = 0
    for dp, _, files in os.walk(src):
        rel = os.path.relpath(dp, src)
        for fn in files:
            d = os.path.join(dst_root, rel, fn)
            if not os.path.exists(d):
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(os.path.join(dp, fn), d)
                n += 1
    return n


def sync_previous_results():
    """Copy results/ and cache/ of earlier sessions without overwriting files that already exist.

    lib 4.2: the merged results of the ext and final sessions ship inside ocab-resources (previous_results/results, or
    previous_results.zip if Kaggle kept the archive). They are copied FIRST, so that a notebook output attached by
    mistake cannot replace a run of the merged set with an older copy of the same run (GPU runs are not bit-identical
    across sessions). Other attached notebook outputs are added afterwards (new runs only)."""
    n0 = 0
    try:
        res = find_resources()
    except Exception:
        res = None
    if res:
        pr = os.path.join(res, "previous_results")
        if not os.path.isdir(os.path.join(pr, "results")):
            for arc in glob.glob(os.path.join(res, "previous_results*.zip")):
                import zipfile
                tmp = os.path.join(TMP, "previous_results")
                os.makedirs(tmp, exist_ok=True)
                with zipfile.ZipFile(arc) as z:
                    z.extractall(tmp)
                pr = tmp if os.path.isdir(os.path.join(tmp, "results")) else os.path.join(tmp, "previous_results")
        if os.path.isdir(os.path.join(pr, "results")):
            n0 = _copy_tree_missing(os.path.join(pr, "results"), RESULTS)
            log(f"Đã nạp {n0} file kết quả đã gộp của các phiên trước có sẵn trong ocab-resources.")
    n = 0
    for src_root in glob.glob("/kaggle/input/*"):
        for sub, dst_root in (("results", RESULTS), ("cache", CACHE)):
            for src in glob.glob(os.path.join(src_root, "**", sub), recursive=True):
                if not os.path.isdir(src) or os.path.abspath(src).startswith(WORK):
                    continue
                if res and os.path.abspath(src).startswith(os.path.abspath(os.path.join(res, "previous_results"))):
                    continue
                n += _copy_tree_missing(src, dst_root)
    log(f"Đã sao chép thêm {n} file kết quả/cache từ các output khác được Add Input.")
    return n0 + n


def backbone_access(backbones):
    """lib 4.5.1: {backbone: "OK" | error} – is the Hugging Face repo of each backbone readable with HF_TOKEN? On 10/12/2026
    vinai/phobert-base-v2 answered 403 (gated repo) and 30 runs failed one after another."""
    out = {}
    for bb in sorted(set(backbones)):
        repo = BACKBONES[bb]["hf"]
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained(repo, token=os.environ.get("HF_TOKEN"))
            out[bb] = "OK"
        except Exception as e:
            out[bb] = f"KHÔNG TRUY CẬP ĐƯỢC {repo}: " + repr(e)[:200]
    return out


def access_check(require_vigo=False):
    """Check, before any GPU work, that the gated Hugging Face resources are reachable with HF_TOKEN.

    ViGoEmotions is skipped for this session (OCAB_SKIP_DATASETS) when it cannot be loaded, instead of failing
    9-18 runs one after another as in the core session of 02/12/2026."""
    out = {"HF_TOKEN": bool(os.environ.get("HF_TOKEN"))}
    try:
        from .train import load_split_frames
        tb_raw = load_json(os.path.join(find_resources(), "tbox", "tbox.json"))
        sp, _ = load_split_frames("vigoemotions", find_resources(), tb_raw)
        out["vigoemotions"] = f"OK ({len(sp['train'])} train)"
    except Exception as e:
        out["vigoemotions"] = "KHÔNG TRUY CẬP ĐƯỢC: " + repr(e)[:160]
        skip = {d for d in os.environ.get("OCAB_SKIP_DATASETS", "").split(",") if d} | {"vigoemotions"}
        os.environ["OCAB_SKIP_DATASETS"] = ",".join(sorted(skip))
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", token=os.environ.get("HF_TOKEN"))
        out["llama3.1-8b"] = "OK"
    except Exception as e:
        out["llama3.1-8b"] = "không truy cập được (bỏ qua Llama): " + repr(e)[:120]
    for k, v in out.items():
        print(f"  {k}: {v}")
    if require_vigo and not str(out["vigoemotions"]).startswith("OK"):
        raise RuntimeError(
            "DỪNG: không tải được ViGoEmotions nên phần chính của phiên này không chạy được (các run quan trọng còn lại đều cần ViGoEmotions "
            "hoặc lựa chọn chọn trên dev ViGoEmotions). Cách sửa: (1) Add-ons → Secrets → thêm HF_TOKEN (token đọc của "
            "Hugging Face) và BẬT công tắc cho notebook này; (2) đăng nhập huggingface.co bằng đúng tài khoản của token, mở "
            "trang bộ dữ liệu ViGoEmotions và bấm đồng ý điều khoản; (3) bật Internet trong Settings; rồi Save & Run All lại. "
            "Chi tiết lỗi: " + str(out["vigoemotions"]))
    if not out["HF_TOKEN"] or not str(out["vigoemotions"]).startswith("OK"):
        print("  → ViGoEmotions sẽ bị BỎ QUA trong phiên này. Để chạy: Add-ons → Secrets → bật HF_TOKEN cho notebook, và trên "
              "huggingface.co/datasets/uitnlp/vigoemotions bấm đồng ý điều khoản bằng đúng tài khoản của token.")
    return out


_BACKUP_PATTERNS = ["results/*", "section7_tables/*", "logs/*"]


def hf_backup(repo=None):
    """Upload results (JSON, .npz, ABox files), tables and logs to a private Hugging Face dataset repo (needs a
    write token). Protects the work when a Kaggle session ends without saving its output."""
    repo = repo or os.environ.get("OCAB_BACKUP_REPO")
    if not repo:
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=WORK, path_in_repo="working",
                          allow_patterns=_BACKUP_PATTERNS, ignore_patterns=["results/plans/*", "*.lock"],
                          commit_message=f"OCAB backup {time.strftime('%Y-%m-%d %H:%M')}")
        log("Đã sao lưu kết quả lên HF:", repo)
        return True
    except Exception as e:
        log("Sao lưu HF lỗi (bỏ qua):", repr(e)[:300])
        return False


def hf_restore(repo=None):
    """Copy results from the backup repo into results/ (files already present are kept)."""
    repo = repo or os.environ.get("OCAB_BACKUP_REPO")
    if not repo:
        return 0
    try:
        from huggingface_hub import snapshot_download
        d = snapshot_download(repo_id=repo, repo_type="dataset", token=os.environ.get("HF_TOKEN"),
                              local_dir=os.path.join(TMP, "hf_restore"), allow_patterns=["working/results/*"])
    except Exception as e:
        log("Khôi phục từ HF bỏ qua:", repr(e)[:200])
        return 0
    src, n = os.path.join(d, "working", "results"), 0
    for dp, _, files in os.walk(src):
        for fn in files:
            dst = os.path.join(RESULTS, os.path.relpath(dp, src), fn)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(dp, fn), dst)
                n += 1
    log(f"Đã khôi phục {n} file kết quả từ HF ({repo}).")
    return n


def selftest_gate(timeout=1200):
    """lib 4.3: one tiny OCAB run with the gated multi-label head (ViGoEmotions, 2% of train, 4 steps, XLM-R-base: no
    word segmentation needed) in a separate process before the GPU workers start, so that a bug in the new head stops
    the session within minutes instead of failing every run."""
    code = ("from ocab.train import train_model\n"
            "r = train_model(dict(job='smoke', row='selftest-gate', system='ocab', dataset='vigoemotions', backbone='xlmr-base', "
            "seed=0, frac=0.02, epochs=1, min_steps=4, ml_head='gate', lam_ax=1.0, lam_c=1.0, rho=2.0, beta=2.0, lam_s=0.1), save=False)\n"
            "print('SELFTEST_OK macro_f1 =', r['test']['macro_f1'])\n")
    lib = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=lib + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log("Kiểm tra nhanh đầu ra đa nhãn kiểu gate (1–3 phút)…")
    try:
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = str(e), -1
    if rc != 0 or "SELFTEST_OK" not in out:
        print(out[-5000:])
        raise RuntimeError("DỪNG: kiểm tra nhanh OCAB gate (lib 4.3) bị lỗi, chưa dùng GPU cho các run chính. "
                           "Chụp/gửi đoạn log ngay phía trên cho Claude.")
    log("Kiểm tra nhanh OCAB gate: OK –", [l for l in out.splitlines() if "SELFTEST_OK" in l][-1])
    return True


def launch(specs, job, n_gpus=None, hours=11.0, poll=120):
    import torch
    from .plan import estimate_hours, best_hparams
    if job in ("main", "curves", "controls", "fewshot", "abox_transfer") and not best_hparams():
        raise RuntimeError("Chưa có results/tune/best_hparams.json: chạy JOB='tune' trước, rồi Add Input → Your Work → output của phiên tune.")
    # specs still waiting for a selection (_needs) keep their place: their run id is only known once they are resolved
    todo = [s for s in specs if s.get("_needs") or not find_result(run_id(s), s["job"])]
    log(f"{job}: {len(specs)} run trong kế hoạch, {len(todo)} còn lại, ước tính ~{estimate_hours(todo):.1f} GPU-giờ "
        f"(ước lượng thô; thời gian thật được ghi trong từng file kết quả)")
    if not todo:
        return
    presegment({s["dataset"] for s in todo if BACKBONES[s["backbone"]]["segment"]}
               | ({"vigoemotions"} if any(s.get("ood") for s in todo) else set()))
    path = os.path.join(RESULTS, "plans", f"{job}.json")
    save_json(todo, path)
    n = n_gpus or max(1, torch.cuda.device_count())
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    lib = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    deadline = time.time() + hours * 3600
    # lib 4.2.1: after "Cancel Run"/restart in an interactive session, workers of the interrupted run may still be alive
    # (holding GPU memory) or have died leaving claim files behind; a stale claim blocks its run and every selection
    # (mlsel, hp, lr) that depends on it for the rest of the session. Start from a clean state.
    try:
        if subprocess.run(["pkill", "-f", "ocab.worker"], check=False).returncode == 0:
            log("Đã dừng các worker còn sót từ lần chạy bị huỷ trước đó.")
            time.sleep(5)
            subprocess.run(["pkill", "-9", "-f", "ocab.worker"], check=False)
    except FileNotFoundError:
        pass
    shutil.rmtree(os.path.join(TMP, "claims"), ignore_errors=True)
    if any(s.get("ml_head") == "gate" for s in todo):
        selftest_gate()
    procs = []
    for i in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONPATH=lib + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   OCAB_DEADLINE=str(deadline), TOKENIZERS_PARALLELISM="false")
        lf = open(os.path.join(WORK, "logs", f"{job}_gpu{i}.log"), "a")
        procs.append((subprocess.Popen([sys.executable, "-m", "ocab.worker", path, str(i), str(n)], env=env,
                                       stdout=lf, stderr=subprocess.STDOUT), lf, i))
    last_backup = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(poll)
        if os.environ.get("OCAB_BACKUP_REPO") and time.time() - last_backup > 1800:
            hf_backup(); last_backup = time.time()
        for p, lf, i in procs:
            lf.flush()
            try:
                tail = open(lf.name, encoding="utf-8", errors="ignore").read().splitlines()[-3:]
            except Exception:
                tail = []
            print(f"[GPU{i}] " + " || ".join(tail)[-400:], flush=True)
    for p, lf, i in procs:
        lf.close()
        log(f"GPU{i} kết thúc với mã {p.returncode}")
    if os.environ.get("OCAB_BACKUP_REPO"):
        hf_backup()
    errs = glob.glob(os.path.join(RESULTS, "errors", f"{job}_*.json"))
    if errs:
        log(f"CẢNH BÁO: {len(errs)} run lỗi. Xem results/errors/ (in ra lỗi đầu tiên):")
        print(load_json(errs[0])["error"][-2000:])


def presegment(datasets):
    """Word-segment all texts once in the main process (avoids two workers initialising VnCoreNLP at once)."""
    if not datasets:
        return
    from .train import load_split_frames, _cached
    from .data import Segmenter
    res = find_resources()
    tb_raw = load_json(os.path.join(res, "tbox", "tbox.json"))
    seg = Segmenter()
    for ds in sorted(datasets):
        try:
            sp, _ = load_split_frames(ds, res, tb_raw)
            texts = [t for df in sp.values() for t in df["text"].astype(str)]
            seg(texts)
            log(f"Đã tách từ {len(texts)} câu của {ds} (backend: {seg.backend or 'cache'})")
        except Exception as e:
            log(f"Bỏ qua tách từ trước cho {ds}: {e!r}"[:200])


def check_ontology(extra_nt=None):
    """HermiT consistency/unsatisfiable classes on the TBox, SHACL validation of the full ontology (Section 5.2)."""
    import rdflib
    res = find_resources()
    out = {}
    g = rdflib.Graph()
    g.parse(os.path.join(res, "ontology", "veo_a_tbox.nt"), format="nt")
    owl_path = os.path.join(TMP, "veo_a_tbox.owl")
    g.serialize(owl_path, format="xml")
    out["tbox_triples"] = len(g)
    try:
        import owlready2
        owlready2.JAVA_EXE = shutil.which("java") or "java"
        world = owlready2.World()
        onto = world.get_ontology("file://" + owl_path).load()
        with onto:
            owlready2.sync_reasoner_hermit(world, infer_property_values=False, debug=0)
        unsat = [c.name for c in world.inconsistent_classes()]
        out["hermit_consistent"] = True
        out["unsatisfiable_classes"] = unsat
    except Exception as e:
        out["hermit_consistent"] = "INCONSISTENT" if "Inconsistent" in type(e).__name__ else f"error: {e!r}"[:300]
    try:
        import pyshacl
        data = rdflib.Graph()
        data.parse(os.path.join(res, "ontology", "veo_a_full.nt"), format="nt")
        if extra_nt:
            for p in extra_nt:
                data.parse(p, format="nt")
        shapes = rdflib.Graph().parse(os.path.join(res, "ontology", "shapes.ttl"), format="turtle")
        conforms, _, text = pyshacl.validate(data, shacl_graph=shapes, inference="rdfs", advanced=False, allow_warnings=True)
        out["shacl_conforms"] = bool(conforms)
        out["shacl_report_head"] = text[:3000]
        out["full_triples"] = len(data)
    except Exception as e:
        out["shacl_conforms"] = f"error: {e!r}"[:300]
    save_json(out, os.path.join(RESULTS, "ontology_check.json"))
    print(json.dumps({k: v for k, v in out.items() if k != "shacl_report_head"}, ensure_ascii=False, indent=1))
    return out


def annotation_alpha():
    """Krippendorff's alpha per concept for every pair of annotator files, plus an adjudication sheet (Section 6.1).

    Files: annotator_<name>.csv in any input dataset (item_id + 14 concept columns, 1/0/blank). A file whose name contains
    "claude" is the LLM annotator shipped in ocab-resources; human files may cover only part of the items (e.g. the 200
    test items) - alpha is computed on the items both files contain."""
    from .metrics import krippendorff_alpha_nominal
    res = find_resources()
    concepts = load_json(os.path.join(res, "tbox", "tbox.json"))["concepts"]
    files = {}
    for f in sorted(glob.glob("/kaggle/input/**/annotator_*.csv", recursive=True)):
        if "template" not in f:
            files.setdefault(os.path.basename(f)[len("annotator_"):-4], f)
    # lib 4.3.2: the human annotators of the paper are listed in annotation/human_reference.json (now only "B");
    # other annotator files found in the inputs are ignored (OCAB_ANNOTATORS="A,B" overrides the list)
    from .data import human_reference_info
    info = human_reference_info(res)
    keep = [x.strip() for x in os.environ.get("OCAB_ANNOTATORS", ",".join(info.get("annotators", []))).split(",") if x.strip()]
    for f in sorted(glob.glob(os.path.join(res, "annotation", "annotator_*.csv"))):
        n = os.path.basename(f)[len("annotator_"):-4]
        if "template" not in f:
            files[n] = f  # the copy shipped in ocab-resources wins over an uploaded file of the same name
    if keep:
        drop = [n for n in files if "claude" not in n.lower() and n not in keep]
        if drop:
            log("Bỏ qua file gán nhãn không thuộc tham chiếu người (human_reference.json):", {n: files[n] for n in drop})
        files = {n: f for n, f in files.items() if n not in drop}
    if len(files) < 2:
        log("Cần ít nhất 2 file annotator_*.csv (người gán nhãn tham chiếu + annotator_C_claude.csv có sẵn).")
        return None
    A = {n: pd.read_csv(f, encoding="utf-8-sig").set_index("item_id") for n, f in files.items()}
    # lib 4.4.2: an adjudicated reference (human_reference.json "gold_file" that is not an annotator's own file) enters as
    # "ADJ": its agreement with the LLM is comparable to the others, its agreement with the annotators is not independent
    gf = info.get("gold_file")
    gp = os.path.join(res, "annotation", gf) if gf else None
    if gp and os.path.exists(gp) and not any(os.path.basename(f) == gf for f in files.values()):
        A["ADJ"] = pd.read_csv(gp, encoding="utf-8-sig").set_index("item_id")
        files["ADJ"] = gp
    log("Các file gán nhãn:", {n: (files[n], len(A[n])) for n in A})
    humans = [n for n in A if "claude" not in n.lower() and n != "ADJ"]
    llms = [n for n in A if "claude" in n.lower()]
    names = humans + (["ADJ"] if "ADJ" in A else []) + llms
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x, y = A[names[i]], A[names[j]]
            ids = x.index.intersection(y.index)
            for c in concepts:
                a = pd.to_numeric(x.loc[ids, c], errors="coerce").values
                b = pd.to_numeric(y.loc[ids, c], errors="coerce").values
                both = ~np.isnan(a) & ~np.isnan(b)
                rows.append({"pair": f"{names[i]} vs {names[j]}", "concept": c,
                             "alpha": krippendorff_alpha_nominal(np.vstack([a, b])), "n_items": int(len(ids)),
                             "n_both": int(both.sum()), "agreement_%": 100 * float(np.mean(a[both] == b[both])) if both.any() else np.nan,
                             f"positives_{names[i]}": int(np.nansum(a == 1)), f"positives_{names[j]}": int(np.nansum(b == 1))})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(TABLES, "annotation_alpha.csv"), index=False)
    print(tab.groupby("pair")[["alpha", "agreement_%"]].mean().round(3).to_string())
    print(tab.round(3).to_string(index=False))
    if len(humans) < 2:  # lib 4.3.2: one human reference, nothing to adjudicate
        log("Một người gán nhãn tham chiếu (" + ", ".join(humans) + "): không tạo bảng phân xử.")
        return tab
    # adjudication sheet: the first two human annotators (lib 4.4: columns carry the annotator codes, plus the text)
    pa, pb = humans[0], humans[1]
    ids = A[pa].index.intersection(A[pb].index)
    adj = pd.DataFrame(index=ids)
    if "text" in A[pa].columns:
        adj["text"] = A[pa].loc[ids, "text"]
    nd = np.zeros(len(ids), dtype=int)
    for c in concepts:
        a = pd.to_numeric(A[pa].loc[ids, c], errors="coerce").values
        b = pd.to_numeric(A[pb].loc[ids, c], errors="coerce").values
        adj[c] = np.where(a == b, a, np.nan)
        adj[f"{c}__{pa}"], adj[f"{c}__{pb}"] = a, b
        nd += ~(a == b)
    adj.insert(1 if "text" in adj.columns else 0, "n_to_decide", nd)
    adj.index.name = "item_id"
    adj.reset_index().to_csv(os.path.join(TABLES, "vsmec_gold_appraisal_to_adjudicate.csv"), index=False, encoding="utf-8-sig")
    adj[concepts].reset_index().to_csv(os.path.join(TABLES, "vsmec_gold_appraisal_agreement_only.csv"), index=False, encoding="utf-8-sig")
    save_json({"first": pa, "second": pb, "cells_to_decide": int(nd.sum()), "items_with_disagreement": int((nd > 0).sum()),
               "files": files}, os.path.join(TABLES, "adjudication_pair.json"))
    log(f"Phân xử giữa {pa} và {pb}: {int(nd.sum())} ô ở {int((nd > 0).sum())} câu cần quyết định. Điền các ô trống trong "
        f"vsmec_gold_appraisal_to_adjudicate.csv, xoá cột __{pa}/__{pb}, lưu thành vsmec_gold_appraisal_adjudicated.csv trong "
        "annotation/ và đặt \"gold_file\" trong human_reference.json (file *_agreement_only.csv chỉ để tham khảo).")
    return tab


def check_data():
    """Report which datasets can be loaded in this session."""
    from .train import load_split_frames
    res = find_resources()
    tb_raw = load_json(os.path.join(res, "tbox", "tbox.json"))
    rep = {}
    for ds in ["uit-vsmec", "uit-vsfc", "vigoemotions", "goemotions", "crowd-envent"]:
        try:
            sp, labels = load_split_frames(ds, res, tb_raw)
            rep[ds] = {k: len(v) for k, v in sp.items()}
        except Exception as e:
            rep[ds] = f"KHÔNG TẢI ĐƯỢC: {e!r}"[:200]
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    save_json(rep, os.path.join(RESULTS, "data_check.json"))
    return rep


def package_outputs():
    """section7_outputs.zip = tables + figures + every result JSON and prediction file (.npz/.npy), error traceback,
    log and ontology check: a complete copy of the results that can be stored locally or re-uploaded as a dataset."""
    import zipfile, datetime
    from .common import CODE_VERSION, LIB_VERSION, resources_version
    info = {"created_utc": f"{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S}", "lib_version": LIB_VERSION, "code_version": CODE_VERSION,
            "resources": resources_version(), "OCAB_EXTRA": os.environ.get("OCAB_EXTRA"),
            "OCAB_VN_CONCEPTS": os.environ.get("OCAB_VN_CONCEPTS", "silver"), "job": os.environ.get("OCAB_JOB")}
    try:
        import torch
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    save_json(info, os.path.join(TABLES, "run_info.json"))
    z = os.path.join(WORK, "section7_outputs.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root in (TABLES, RESULTS, os.path.join(WORK, "logs")):
            for dp, _, files in os.walk(root):
                if os.sep + "plans" in dp:
                    continue
                for fn in files:
                    if fn.endswith((".json", ".log", ".csv", ".md", ".png", ".nt", ".txt", ".npz", ".npy")):
                        p = os.path.join(dp, fn)
                        zf.write(p, os.path.relpath(p, WORK))
    log("Bảng, hình, kết quả JSON, lỗi và log:", z, f"({os.path.getsize(z) / 1e6:.1f} MB)")
    return z
