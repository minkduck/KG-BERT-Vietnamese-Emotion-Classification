"""Zero-/few-shot LLM baselines (Section 7.1 and 7.7)."""
import gc, json, os, re, time

import numpy as np

from . import metrics as MT
from .common import RESULTS, find_resources, load_json, log, save_json
from .train import load_split_frames

LLM_MODELS = {"qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct", "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct"}
LETTERS = "ABCDEFGHIJ"
DESC = {"uit-vsmec": {"Anger": "Anger (tức giận)", "Disgust": "Disgust (ghê tởm, khinh bỉ)", "Enjoyment": "Enjoyment (vui thích)",
                      "Fear": "Fear (sợ hãi, lo lắng)", "Other": "Other (không thuộc các cảm xúc trên)", "Sadness": "Sadness (buồn)",
                      "Surprise": "Surprise (ngạc nhiên)"},
        "uit-vsfc": {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}}
VAL = {"Anger": "negative", "Disgust": "negative", "Fear": "negative", "Sadness": "negative", "Enjoyment": "positive"}


def _prompt_single(ds, labels, text, demos):
    opts = "\n".join(f"{LETTERS[i]}. {DESC[ds][l]}" for i, l in enumerate(labels))
    task = "the emotion expressed by the writer of this Vietnamese social-media comment" if ds == "uit-vsmec" \
        else "the sentiment of this Vietnamese student feedback sentence"
    ex = "".join(f"Text: {t}\nAnswer: {LETTERS[labels.index(l)]}\n\n" for t, l in demos)
    return (f"Classify {task}. Options:\n{opts}\n\n" + (f"Examples:\n{ex}" if ex else "") +
            f"Text: {text}\nAnswer with a single letter.")


def _prompt_multi(labels, text, demos):
    ex = "".join(f"Text: {t}\nAnswer: {', '.join(ls) or 'neutral'}\n\n" for t, ls in demos)
    return ("List every emotion expressed in this comment, choosing only from: " + ", ".join(labels) + ".\n\n" +
            (f"Examples:\n{ex}" if ex else "") + f"Text: {text}\nAnswer with a comma-separated list of labels only.")


def _demos(train, labels, k, seed, multi):
    if k == 0:
        return []
    rnd = np.random.RandomState(seed)
    if multi:
        idx = rnd.permutation(len(train))[: k * 7]
        return [(train["text"].iloc[i], list(train["labels"].iloc[i])) for i in idx]
    out = []
    for l in labels:
        g = train[train["label"] == l]
        for i in rnd.permutation(len(g))[:k]:
            out.append((g["text"].iloc[i], l))
    rnd.shuffle(out)
    return out


def load_llm(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    hf = LLM_MODELS[name]
    tok = AutoTokenizer.from_pretrained(hf, token=os.environ.get("HF_TOKEN"))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(hf, quantization_config=q, device_map="auto", token=os.environ.get("HF_TOKEN"))
    model.eval()
    return tok, model


def _chat(tok, user):
    msgs = [{"role": "system", "content": "You are a careful annotator of emotions and sentiment in Vietnamese and English text."},
            {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _letter_ids(tok, n):
    ids = []
    for L in LETTERS[:n]:
        c = set()
        for v in (L, " " + L):
            t = tok.encode(v, add_special_tokens=False)
            if t:
                c.add(t[0])
        ids.append(sorted(c))
    return ids


def run_local(name, ds, shots=0, max_test=None, bs=4, seed=0, consistency_n=0, subdir="llm"):
    import torch
    res = find_resources()
    tb_raw = load_json(os.path.join(res, "tbox", "tbox.json"))
    frames, labels = load_split_frames(ds, res, tb_raw)
    multi = ds in ("vigoemotions", "goemotions")
    test = frames["test"]
    if max_test and len(test) > max_test:
        test = test.sample(n=max_test, random_state=seed).reset_index(drop=True)
    # p2 (lib 4.1): answer prefix "Answer:" so that the next token is the letter, and position ids that follow the
    # left padding. Without them Llama-3.1-8B scored at chance (Macro-F1 10.4) in the ext session of 03/12/2026.
    tag = f"{name}_{ds}_{shots}shot" + (f"_n{max_test}" if max_test else "") + "_p2"
    out_json = os.path.join(RESULTS, subdir, tag + ".json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    if os.path.exists(out_json):
        log("skip (done):", tag)
        return load_json(out_json)
    tok, model = load_llm(name)
    demos = _demos(frames["train"], labels, shots, seed, multi)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rec = {"model": name, "hf": LLM_MODELS[name], "dataset": ds, "shots": shots, "n_test": len(test), "labels": labels,
           "prompt_version": 2}
    if not multi:
        lid = _letter_ids(tok, len(labels))
        P = np.zeros((len(test), len(labels)), np.float32)
        for s in range(0, len(test), bs):
            prompts = [_chat(tok, _prompt_single(ds, labels, t, demos)) + "Answer:" for t in test["text"].iloc[s:s + bs]]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                logits = model(**enc, position_ids=pos).logits[:, -1, :].float()
            sc = torch.stack([logits[:, ids].max(-1).values for ids in lid], -1)
            P[s:s + bs] = torch.softmax(sc, -1).cpu().numpy()
        y = np.array([labels.index(l) for l in test["label"]])
        rec["test"] = MT.single_metrics(y, P)
        np.savez_compressed(os.path.join(RESULTS, subdir, tag + ".npz"), P=P, y=y)
    else:
        Y = np.zeros((len(test), len(labels)), np.float32)
        Yh = np.zeros_like(Y)
        for s in range(0, len(test), bs):
            chunk = test.iloc[s:s + bs]
            prompts = [_chat(tok, _prompt_multi(labels, t, demos)) for t in chunk["text"]]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, (o, ls) in enumerate(zip(outs, chunk["labels"])):
                for l in ls:
                    Y[s + r, labels.index(l)] = 1
                for l in labels:
                    if re.search(rf"\b{re.escape(l)}\b", o.lower()):
                        Yh[s + r, labels.index(l)] = 1
        rec["test"] = MT.multi_metrics(Y, Yh, 0.5)
    el = time.time() - t0
    rec["timing"] = {"seconds": el, "sec_per_1000": 1000 * el / len(test), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                     "gpu": torch.cuda.get_device_name(0)}
    if consistency_n and ds == "uit-vsmec":
        rec["label_level_cvr"] = consistency(tok, model, test.head(consistency_n), labels)
    save_json(rec, out_json)
    log("LLM", tag, {k: round(v, 2) for k, v in rec["test"].items() if isinstance(v, float)}, rec["timing"])
    del model
    gc.collect(); torch.cuda.empty_cache()
    return rec


def consistency(tok, model, df, labels):
    """Label-level violation rate: predicted emotion contradicts the valence the model states (TBox valence axioms)."""
    import torch
    bad = n = 0
    for t in df["text"]:
        user = ("Return JSON with keys 'emotion' (one of: " + ", ".join(labels) + ") and 'valence' (positive, negative or neutral) "
                f"for this Vietnamese comment.\nText: {t}\nJSON:")
        enc = tok([_chat(tok, user)], return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        o = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", o, re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except Exception:
            j = {}
        e, v = str(j.get("emotion", "")), str(j.get("valence", "")).lower()
        if e in VAL and v in ("positive", "negative", "neutral"):
            n += 1
            bad += int(VAL[e] != v)
    return 100.0 * bad / n if n else None


def run_api(ds, shots=0, max_test=None, seed=0, sleep=0.5):
    """Commercial LLM through an OpenAI-compatible endpoint (secrets LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)."""
    import requests
    key, base, mdl = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"), os.environ.get("LLM_MODEL")
    if not key or not mdl:
        log("Bỏ qua LLM thương mại: chưa đặt LLM_API_KEY / LLM_MODEL trong Kaggle Secrets")
        return None
    res = find_resources()
    tb_raw = load_json(os.path.join(res, "tbox", "tbox.json"))
    frames, labels = load_split_frames(ds, res, tb_raw)
    if ds not in DESC:
        log("LLM API chỉ cài đặt cho UIT-VSMEC và UIT-VSFC")
        return None
    test = frames["test"] if not max_test else frames["test"].sample(n=min(max_test, len(frames["test"])), random_state=seed)
    tag = f"api-{re.sub('[^A-Za-z0-9.-]', '_', mdl)}_{ds}_{shots}shot"
    out_json = os.path.join(RESULTS, "llm", tag + ".json")
    if os.path.exists(out_json):
        return load_json(out_json)
    demos = _demos(frames["train"], labels, shots, seed, False)
    pred, t0 = [], time.time()
    for t in test["text"]:
        body = {"model": mdl, "temperature": 0, "max_tokens": 3,
                "messages": [{"role": "user", "content": _prompt_single(ds, labels, t, demos)}]}
        for attempt in range(5):
            try:
                r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
                r.raise_for_status()
                txt = r.json()["choices"][0]["message"]["content"].strip().upper()
                break
            except Exception as e:
                txt = ""
                time.sleep(2 ** attempt)
        L = next((ch for ch in txt if ch in LETTERS[: len(labels)]), LETTERS[0])
        pred.append(LETTERS.index(L))
        time.sleep(sleep)
    y = np.array([labels.index(l) for l in test["label"]])
    P = np.eye(len(labels))[pred]
    rec = {"model": mdl, "dataset": ds, "shots": shots, "n_test": len(test), "test": MT.single_metrics(y, P),
           "timing": {"seconds": time.time() - t0}, "date": time.strftime("%Y-%m-%d"), "note": "ECE not meaningful (hard labels)"}
    save_json(rec, out_json)
    return rec
