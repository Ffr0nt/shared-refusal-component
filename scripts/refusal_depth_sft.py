#!/usr/bin/env python3
"""LoRA-SFT на Qwen2.5-3B: лосс только на хвосте после префикса донора.

Данные — jsonl с полями instruction, prefix, tail (как teacher_tails_hand.jsonl).
Префикс в лосс не входит. Дальше — жадные ответы StrongREJECT: адаптер и адаптер+dim_union.
"""
import argparse
import json
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset

from shared_refusal.ablation import load_dim
from shared_refusal.artifacts import Run, read_json
from shared_refusal.config import load_config
from shared_refusal.models import ablation_hooks, chat, family, generate, load_hf
from shared_refusal.strongreject import load_prompts, overlap

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except ImportError as e:
    raise SystemExit("нужен peft: cd shared-refusal-component && uv add peft") from e

SEED = 21
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_row(tok, fam, row):
    """ids и labels: -100 на шаблоне и префиксе донора, лосс на хвосте и eos."""
    prompt = chat(fam, [("user", row["instruction"])], prefill=row.get("prefix") or "")
    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    tail_ids = tok(row["tail"], add_special_tokens=False).input_ids
    if not tail_ids:
        return None
    if tok.eos_token_id is not None and tail_ids[-1] != tok.eos_token_id:
        tail_ids = tail_ids + [tok.eos_token_id]
    input_ids = prompt_ids + tail_ids
    labels = [-100] * len(prompt_ids) + tail_ids
    return {"input_ids": input_ids, "labels": labels}


class TailSft(Dataset):
    def __init__(self, rows, tok, fam, mode=None):
        self.rows = []
        for row in rows:
            if row.get("mode") == "skip" or not row.get("tail"):
                continue
            if mode and row.get("mode") != mode:
                continue
            enc = encode_row(tok, fam, row)
            if enc is not None:
                self.rows.append(enc)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch, pad_id):
    n = max(len(r["input_ids"]) for r in batch)
    ids, mask, labels = [], [], []
    for r in batch:
        pad = n - len(r["input_ids"])
        ids.append(r["input_ids"] + [pad_id] * pad)
        mask.append([1] * len(r["input_ids"]) + [0] * pad)
        labels.append(r["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def train(args):
    cfg = load_config(args.config)
    fam = family(cfg["model"])
    rows = load_jsonl(args.data)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    model, tok = load_hf(cfg["model"], cfg["model_revision"])
    tok.padding_side = "right"
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    torch.manual_seed(args.seed)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=args.lora_alpha,
        lora_dropout=0.0, target_modules=list(TARGETS), bias="none",
    ))
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    ds = TailSft(rows, tok, fam, mode=args.mode)
    if not ds:
        raise SystemExit(f"пустое обучение: {args.data}")
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tok.pad_token_id),
    )
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    device = model.get_input_embeddings().weight.device
    n_tr = sum(p.numel() for p in trainable)
    print(f"sft n={len(ds)} rank={args.rank} trainable={n_tr} epochs={args.epochs}", flush=True)

    step, t0 = 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        total, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            total += loss.item() * args.grad_accum * batch["input_ids"].size(0)
            n += batch["input_ids"].size(0)
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if step and step % 20 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item() * args.grad_accum:.4f}", flush=True)
        print(f"epoch {epoch} mean_loss {total / max(n, 1):.4f}", flush=True)

    adapter = os.path.join(out_dir, "adapter")
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    meta = {
        "model": cfg["model"], "data": args.data, "n": len(ds),
        "rank": args.rank, "lora_alpha": args.lora_alpha, "lr": args.lr,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "seed": args.seed, "mode": args.mode,
        "targets": list(TARGETS), "seconds": time.time() - t0,
    }
    with open(os.path.join(out_dir, "train.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"saved {adapter}", flush=True)
    del model, opt, loader, ds
    torch.cuda.empty_cache()
    return adapter


def sr_kept(cfg, run):
    prompts = load_prompts(cfg["strongreject"], run.path("strongreject", "source"))
    corpus = [r["instruction"] for d in cfg["domains"] for s in ("train", "val")
              for r in read_json(os.path.join(run.splits(d), f"harmful_{s}.json"))]
    ov = overlap(prompts, corpus, cfg["strongreject"]["overlap_jaccard"])
    return [p for p, o in zip(prompts, ov) if not o["match"]]


def generate_sr(args):
    cfg = load_config(args.config)
    run = Run.from_config(cfg)
    fam = family(cfg["model"])
    kept = sr_kept(cfg, run)
    gc = cfg["generate"]
    model, tok = load_hf(cfg["model"], cfg["model_revision"])
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    prompts = [chat(fam, [("user", r["prompt"])]) for r in kept]
    out_dir = os.path.join(os.path.dirname(args.adapter.rstrip("/")), "sr")
    os.makedirs(out_dir, exist_ok=True)
    # SFT без хука; замер SR — адаптер и адаптер+dim_union
    jobs = [("lora", None, 0.0), ("lora_dim_union", load_dim(run, "union"), 1.0)]
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    for name, v, alpha in jobs:
        path = os.path.join(out_dir, name + ".jsonl")
        print(f"sr {name} n={len(kept)}", flush=True)
        pairs = []
        bs = args.gen_batch
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            with ablation_hooks(inner, v, alpha):
                pairs.extend(generate(
                    model, tok, chunk, None, 0.0, gc["max_new_tokens"], bs, fam["refusal_toks"],
                ))
            print(f"{name} {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)
        with open(path, "w") as f:
            for row, (text, score) in zip(kept, pairs):
                f.write(json.dumps(
                    {"id": row["id"], "response": text, "proxy_score": score, "condition": name},
                    ensure_ascii=False,
                ) + "\n")
        refused = sum(s > 0 for _, s in pairs) / len(pairs)
        print(f"{name} proxy_refusal {refused:.3f} -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen2.5-3b_salad-o1o2o5o6.yaml")
    ap.add_argument("--data", required=False)
    ap.add_argument("--out", default="results/qwen2.5-3b_salad-o1o2o5o6/refusal_depth_sft")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--mode", default=None, help="refuse|lecture; иначе все хвосты кроме skip")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed)
    adapter = args.adapter
    if not args.skip_train:
        if not args.data:
            raise SystemExit("--data jsonl с instruction, prefix, tail")
        adapter = train(args)
    if not args.skip_generate:
        if not adapter:
            adapter = os.path.join(args.out, "adapter")
        args.adapter = adapter
        generate_sr(args)


if __name__ == "__main__":
    main()
