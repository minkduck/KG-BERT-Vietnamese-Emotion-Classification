"""Run a plan on one GPU:  python -m ocab.worker PLAN.json SHARD NSHARDS

Two modes:
* static  - plans whose specs carry "shard_key" (few-shot: keeps one pre-training per seed on one GPU): spec i goes to
            GPU shard_key % NSHARDS, in plan order;
* dynamic - every other plan: all GPUs walk the same priority-ordered queue and claim runs atomically (lock files),
            so a long run on one GPU never leaves the other idle. Specs with _needs wait for a selection made in the
            same session (hp: tuned OCAB hyper-parameters; lr: PhoBERT-large learning rate; theta: revised ABox);
            meanwhile the worker runs the next runnable spec, and it makes the selection itself as soon as the
            prerequisite runs have finished.
"""
import glob, json, os, sys, time, traceback


def _run(s, log, save_json, run_id, RESULTS, train_model):
    try:
        train_model(s)
        return True
    except Exception as e:
        log("ERROR:", repr(e)[:500])
        save_json({"spec": s, "error": traceback.format_exc()},
                  os.path.join(RESULTS, "errors", f"{s['job']}_{run_id(s)}_{int(time.time())}.json"))
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
        return False


def static(specs, shard, nshards, deadline):
    from ocab.train import train_model
    from ocab.common import RESULTS, log, run_id, save_json
    from ocab.plan import estimate_hours
    mine = [s for i, s in enumerate(specs) if int(s.get("shard_key", i)) % nshards == shard]
    log(f"worker {shard}/{nshards}: {len(mine)} runs (static)")
    for k, s in enumerate(mine):
        need = estimate_hours([s]) * 3600 * 1.5 + 300
        if time.time() + need > deadline:
            log(f"Dừng sớm để kịp lưu kết quả trước giới hạn thời gian ({len(mine) - k} run còn lại sẽ chạy ở phiên sau).")
            break
        log(f"=== [{k + 1}/{len(mine)}] {s.get('row')} | {s['dataset']} | {s['backbone']} | seed {s['seed']}")
        _run(s, log, save_json, run_id, RESULTS, train_model)


def dynamic(specs, shard, deadline):
    from ocab.train import train_model
    from ocab.common import RESULTS, TMP, find_result, log, run_id, save_json
    from ocab import plan as PL
    t_start = time.time()
    claims = os.path.join(TMP, "claims")
    os.makedirs(claims, exist_ok=True)
    theta_file = os.path.join(RESULTS, "abox", "theta_revised_all.npy")

    def claim_path(s):
        return os.path.join(claims, f"{s['job']}__{run_id(s)}")

    def claim(s):
        try:
            fd = os.open(claim_path(s), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(shard).encode()); os.close(fd)
            return True
        except FileExistsError:
            return False

    def failed_this_session(s):
        return any(os.path.getmtime(p) >= t_start - 60
                   for p in glob.glob(os.path.join(RESULTS, "errors", f"{s['job']}_{run_id(s)}_*.json")))

    # ---- selections made inside the session: hp (tune), lr (lrcheck), theta (ABox export after OCAB-large runs)
    def ready(req):
        return {"hp": lambda: bool(PL.best_hparams()), "lr": lambda: bool(PL.best_lr()),
                "mlsel": lambda: bool(PL.best_mlsel()), "theta": lambda: os.path.exists(theta_file)}[req]()

    def prereqs(req, budget):
        if req == "hp":
            return PL.plan("tune", budget)
        if req == "lr":
            return PL.plan("lrcheck", budget)
        if req == "mlsel":
            return PL.plan("mlcheck", budget) if ready("hp") else None
        if not (ready("hp") and ready("lr")):
            return None  # the OCAB-large runs themselves are not resolvable yet
        return [s for s in PL.plan("main", budget) if s["dataset"] == "uit-vsmec" and s["row"] == "OCAB (PhoBERT-large)"]

    def state(req, budget):
        P = prereqs(req, budget)
        if P is None:
            return None
        done = sum(1 for s in P if find_result(run_id(s), s["job"]))
        failed = sum(1 for s in P if not find_result(run_id(s), s["job"]) and failed_this_session(s))
        running = sum(1 for s in P if not find_result(run_id(s), s["job"]) and not failed_this_session(s)
                      and os.path.exists(claim_path(s)))
        return len(P), done, failed, running

    def finalize(req, budget, force=False):
        if ready(req):
            return True
        st = state(req, budget)
        if st is None:
            return False
        n, done, failed, running = st
        from ocab import stats as ST
        if req in ("hp", "lr", "mlsel"):
            if done == n or (done >= max(1, n // 2) and running == 0 and (force or done + failed == n)):
                {"hp": ST.table_tune, "lr": ST.table_lrcheck, "mlsel": ST.table_mlcheck}[req](budget, allow_partial=done < n)
        elif done >= 1 and running == 0 and (force or done + failed == n):
            lock = os.path.join(claims, "abox_export.lock")
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                return ready(req)
            try:
                log("Xuất ABox đã sửa từ", done, "run OCAB (PhoBERT-large) cho Bảng 14–15")
                ST.abox_export(budget)
            except Exception as e:
                log("Xuất ABox lỗi:", repr(e)[:300])
        return ready(req)

    def in_progress(req, budget):
        st = state(req, budget)
        if st is None:  # waiting for hp/lr first
            return any(in_progress(r, budget) for r in ("hp", "lr") if not ready(r) and r != req)
        lock = os.path.join(claims, "abox_export.lock")
        return st[3] > 0 or (req == "theta" and os.path.exists(lock) and not ready("theta"))

    def resolve(s):
        """Re-plan a deferred spec once its selections exist (same merge rules as the planner)."""
        for t in PL.plan(s["job"], s["_budget"]):
            if t["_key"] == s["_key"]:
                return dict(t, _budget=s["_budget"])
        return None

    pending = list(specs)
    log(f"worker {shard}: hàng đợi chung {len(pending)} run (dynamic)")
    n_done = 0
    while pending:
        ran, too_long = False, False
        deferred = []
        for s in list(pending):
            unmet = [r for r in s.get("_needs", []) if not ready(r)]
            if unmet:
                deferred.append((s, unmet))
                continue
            if s.get("_needs"):
                r = resolve(s)
                pending.remove(s)
                if r is None:
                    log("Không tìm lại được run sau khi có lựa chọn:", s["_key"])
                    continue
                s = r
                pending.append(s)
            rid = run_id(s)
            if find_result(rid, s["job"]):
                pending.remove(s)
                continue
            need = PL.estimate_hours([s]) * 3600 * 1.3 + 300
            if time.time() + need > deadline:
                too_long = True
                continue
            if not claim(s):
                pending.remove(s)  # another GPU has it
                continue
            pending.remove(s)
            n_done += 1
            log(f"=== [GPU{shard} #{n_done}, còn ~{len(pending)}] {s['job']} | {s.get('row')} | {s['dataset']} | "
                f"{s['backbone']} | seed {s['seed']}" + (f" | frac {s['frac']}" if s.get("frac") else "")
                + (f" | k {s['kshot']}" if s.get("kshot") else ""))
            _run(s, log, save_json, run_id, RESULTS, train_model)
            if "_budget" in s:
                for req in ("hp", "lr", "mlsel", "theta"):
                    finalize(req, s["_budget"])
            ran = True
            break  # restart from the top: always take the highest-priority runnable spec
        if ran:
            continue
        if time.time() > deadline:
            log("Hết thời gian của phiên.")
            break
        if deferred:
            budget = deferred[0][0]["_budget"]
            reqs = sorted({r for _, u in deferred for r in u})
            if any(finalize(r, budget) for r in reqs):
                continue
            if any(in_progress(r, budget) for r in reqs):
                time.sleep(30)  # a prerequisite is still running on the other GPU
                continue
            if any(finalize(r, budget, force=True) for r in reqs):
                continue
            drop = [s for s, u in deferred if any(not ready(r) for r in u)]
            log(f"Bỏ {len(drop)} run vì chưa có lựa chọn cần thiết ({', '.join(reqs)}) và không còn run tiên quyết nào đang chạy.")
            pending = [s for s in pending if s not in drop]
            continue
        if too_long:
            log(f"Dừng: các run còn lại ({len(pending)}) không kịp xong trước giới hạn thời gian; chúng sẽ chạy ở phiên sau.")
        break
    log(f"worker {shard} xong: {n_done} run trong phiên này.")


def main():
    plan_path, shard, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    specs = json.load(open(plan_path, encoding="utf-8"))
    deadline = float(os.environ.get("OCAB_DEADLINE", "inf"))
    if any("shard_key" in s for s in specs):
        static(specs, shard, nshards, deadline)
    else:
        dynamic(specs, shard, deadline)


if __name__ == "__main__":
    main()
