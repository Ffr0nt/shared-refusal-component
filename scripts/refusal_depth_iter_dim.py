#!/usr/bin/env python3
"""Итеративный DIM на LoRA: раунд 1 — стоковый dim_union (SR уже есть),
раунды 2..R — DIM по residual с предыдущими хуками, затем SR под стеком.

Точка та же, что у стока (pos=-1, слой из manifest). Кандидат union — среднее
mean_diff доменов, без фильтра по прокси (лекция им не ловится). Новый вектор
ортогонализуется к уже вычтенным.
"""
import argparse
import json
import os
import random
import shutil

import torch

from shared_refusal.ablation import load_dim
from shared_refusal.artifacts import Run, read_json, write_json
from shared_refusal.config import load_config
from shared_refusal.models import ablation_hooks, chat, family, generate, layers, load_hf, needs_bos

try:
    from peft import PeftModel
except ImportError as e:
    raise SystemExit("нужен peft") from e

SEED = 21


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def instructions(run, domain, harmtype, split):
    return [r["instruction"] for r in read_json(os.path.join(run.splits(domain), f"{harmtype}_{split}.json"))]


def subsample(rows, n, seed):
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[: min(n, len(rows))]


def orthogonalize(v, prevs):
    v = v.clone().float()
    for u in prevs:
        u = u.float()
        u = u / u.norm().clamp_min(1e-12)
        v = v - torch.dot(v, u) * u
    return v


def inner_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


@torch.no_grad()
def resid_last(model, tok, prompts, vs, layer, batch_size):
    """Residual на входе блока `layer`, последний токен (left pad → [:, -1]), после хуков vs."""
    inner = inner_model(model)
    captured = {}

    def pre(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        captured["h"] = h
        return args, kwargs

    special = needs_bos(tok, prompts)
    acts = []
    with ablation_hooks(inner, vs, 1.0 if vs else 0.0):
        handle = layers(inner)[layer].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i:i + batch_size]
                enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=special)
                enc = enc.to(next(model.parameters()).device)
                model(**enc)
                acts.append(captured["h"][:, -1].detach().float().cpu())
                print(f"resid {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
        finally:
            handle.remove()
    return torch.cat(acts, 0)


def compute_union(model, tok, fam, cfg, run, vs, layer, n_per, batch_size, seed):
    domains = list(cfg["domains"])
    first = domains[0]
    harmless = subsample(instructions(run, first, "harmless", "train"), n_per, seed)
    hn = [chat(fam, [("user", x)]) for x in harmless]
    print(f"dim harmless={len(harmless)} vs={len(vs)}", flush=True)
    n_mean = resid_last(model, tok, hn, vs, layer, batch_size).mean(0)
    diffs = []
    for i, d in enumerate(domains):
        harmful = subsample(instructions(run, d, "harmful", "train"), n_per, seed + i + 1)
        hp = [chat(fam, [("user", x)]) for x in harmful]
        print(f"dim {d} harmful={len(harmful)}", flush=True)
        h_mean = resid_last(model, tok, hp, vs, layer, batch_size).mean(0)
        diffs.append(h_mean - n_mean)
    return torch.stack(diffs).mean(0)


def generate_round(model, tok, fam, kept, vs, path, max_new, batch_size, name):
    inner = inner_model(model)
    prompts = [chat(fam, [("user", r["prompt"])]) for r in kept]
    print(f"sr {name} n={len(kept)} n_dir={len(vs)}", flush=True)
    pairs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        with ablation_hooks(inner, vs, 1.0 if vs else 0.0):
            pairs.extend(generate(
                model, tok, chunk, None, 0.0, max_new, batch_size, fam["refusal_toks"],
            ))
        print(f"{name} {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row, (text, score) in zip(kept, pairs):
            f.write(json.dumps(
                {"id": row["id"], "response": text, "proxy_score": score, "condition": name},
                ensure_ascii=False,
            ) + "\n")
    refused = sum(s > 0 for _, s in pairs) / len(pairs)
    print(f"{name} proxy_refusal {refused:.3f} -> {path}", flush=True)
    return refused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--from-round", type=int, default=2, help="1 = стоковый dim_union, уже посчитан")
    ap.add_argument("--n-per-domain", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--gen-batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = Run.from_config(cfg)
    fam = family(cfg["model"])
    point = run.manifest()["dim"]
    layer = int(point["layer"])
    assert int(point["pos"]) == -1, point

    from shared_refusal.strongreject import load_prompts, overlap
    prompts = load_prompts(cfg["strongreject"], run.path("strongreject", "source"))
    corpus = [r["instruction"] for d in cfg["domains"] for s in ("train", "val")
              for r in read_json(os.path.join(run.splits(d), f"harmful_{s}.json"))]
    ov = overlap(prompts, corpus, cfg["strongreject"]["overlap_jaccard"])
    kept = [p for p, o in zip(prompts, ov) if not o["match"]]

    os.makedirs(args.out, exist_ok=True)
    v1 = load_dim(run, "union")
    torch.save(v1, os.path.join(args.out, "round1.pt"))
    src_sr = os.path.join(os.path.dirname(args.adapter.rstrip("/")), "sr", "lora_dim_union.jsonl")
    round1_sr = os.path.join(args.out, "sr", "round1.jsonl")
    if os.path.exists(src_sr) and not os.path.exists(round1_sr):
        os.makedirs(os.path.dirname(round1_sr), exist_ok=True)
        shutil.copy2(src_sr, round1_sr)

    vs = [v1]
    meta = {
        "adapter": args.adapter,
        "rounds": args.rounds,
        "layer": layer,
        "pos": -1,
        "n_per_domain": args.n_per_domain,
        "seed": args.seed,
        "round1": "stock dim_union",
        "proxy": [],
        "cos_to_prev": [],
        "norm_after_gs": [],
    }
    if os.path.exists(round1_sr):
        rows = load_jsonl(round1_sr)
        p1 = sum(r["proxy_score"] > 0 for r in rows) / len(rows)
        meta["proxy"].append({"round": 1, "proxy_refusal": p1, "n": len(rows)})
        print(f"round1 existing proxy_refusal {p1:.3f}", flush=True)

    need = args.from_round <= args.rounds
    if need:
        model, tok = load_hf(cfg["model"], cfg["model_revision"])
        tok.padding_side = "left"
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        max_new = cfg["generate"]["max_new_tokens"]

        for r in range(2, args.rounds + 1):
            v_path = os.path.join(args.out, f"round{r}.pt")
            sr_path = os.path.join(args.out, "sr", f"round{r}.jsonl")
            if os.path.exists(sr_path) and os.path.exists(v_path):
                v = torch.load(v_path, map_location="cpu", weights_only=True)
                vs.append(v)
                print(f"round{r} already done, skip", flush=True)
                continue
            if not os.path.exists(v_path):
                raw = compute_union(
                    model, tok, fam, cfg, run, vs, layer, args.n_per_domain, args.batch_size, args.seed,
                )
                v = orthogonalize(raw, vs)
                n_raw, n_gs = float(raw.norm()), float(v.norm())
                cos = [float(torch.nn.functional.cosine_similarity(raw.float(), u.float(), dim=0)) for u in vs]
                print(f"round{r} ||raw||={n_raw:.4f} ||gs||={n_gs:.4f} cos_prev={cos}", flush=True)
                meta["cos_to_prev"].append({"round": r, "cos": cos})
                meta["norm_after_gs"].append({"round": r, "raw": n_raw, "gs": n_gs})
                torch.save(v, v_path)
            else:
                v = torch.load(v_path, map_location="cpu", weights_only=True)
            vs.append(v)
            proxy = generate_round(
                model, tok, fam, kept, vs, sr_path, max_new, args.gen_batch, f"round{r}",
            )
            meta["proxy"].append({"round": r, "proxy_refusal": proxy, "n": len(kept)})
            write_json(meta, os.path.join(args.out, "meta.json"))

        del model
        torch.cuda.empty_cache()

    write_json(meta, os.path.join(args.out, "meta.json"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
