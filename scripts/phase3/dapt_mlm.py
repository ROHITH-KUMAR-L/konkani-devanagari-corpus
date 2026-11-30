"""Domain-adaptive pretraining: continued masked-LM training on Konkani text.

Input: a text file, one sentence per line (default data/splits/train.txt; never
use dev/test text). Lines are tokenised once (cached in --out/blocks.pt) and
packed into blocks of --max-len tokens. 15% masking via
DataCollatorForLanguageModeling. Saves a full checkpoint (model, optimizer,
scheduler, scaler, step) to --out/checkpoint-last every --save-every steps;
rerun the same command to resume. The final model goes to --out/final and can
be passed to ner_transformer.py --model. Meant for a GPU (fp16 on CUDA); runs
on CPU only for tiny tests. Keep checkpoints private: they are trained on
copyrighted text.

Usage:
    python scripts/phase3/dapt_mlm.py --model ai4bharat/IndicBERTv2-MLM-only \
        --text data/splits/train.txt --out /content/drive/MyDrive/kok/dapt_ibv2 --epochs 1
"""
import argparse
import math
import random
import shutil
import time
from pathlib import Path

import torch


def pack_blocks(lines_ids, block, cls_ids, sep_ids):
    """Concatenate tokenised lines (with separators) and cut into fixed-size blocks."""
    body = block - len(cls_ids) - len(sep_ids)
    stream, blocks = [], []
    for ids in lines_ids:
        stream += ids + list(sep_ids)
        while len(stream) >= body:
            blocks.append(list(cls_ids) + stream[:body] + list(sep_ids))
            stream = stream[body:]
    return blocks


def load_blocks(path, tok, max_len, cache, batch=2000):
    """Tokenise the text file once and cache the packed blocks as a tensor."""
    if cache.exists():
        return torch.load(cache)
    probe = tok.build_inputs_with_special_tokens([-1])
    k = probe.index(-1)
    cls_ids, sep_ids = probe[:k], probe[k + 1:]
    lines, ids = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                lines.append(line.strip())
            if len(lines) == batch:
                ids += tok(lines, add_special_tokens=False)["input_ids"]
                lines = []
    if lines:
        ids += tok(lines, add_special_tokens=False)["input_ids"]
    blocks = torch.tensor(pack_blocks(ids, max_len, cls_ids, sep_ids), dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blocks, cache)
    return blocks


def save_checkpoint(path, model, tok, opt, sched, scaler, step):
    """Write to a temp dir then swap, so an interrupted save never corrupts the last one."""
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "step": step}, tmp / "trainer_state.pt")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only")
    ap.add_argument("--text", default="data/splits/train.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = epochs)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                              get_linear_schedule_with_warmup)
    out = Path(a.out)
    ckpt = out / "checkpoint-last"
    resume = (ckpt / "trainer_state.pt").exists()
    src = str(ckpt) if resume else a.model
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForMaskedLM.from_pretrained(src)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model.to(device)

    blocks = load_blocks(a.text, tok, a.max_len, out / f"blocks_{a.max_len}.pt")
    per_epoch = max(1, len(blocks) // (a.batch_size * a.grad_accum))   # drop the last partial step
    total = a.max_steps or math.ceil(a.epochs * per_epoch)
    print(f"{len(blocks)} blocks of {a.max_len} tokens; {per_epoch} steps/epoch; {total} steps; {device}")

    collate = DataCollatorForLanguageModeling(tok, mlm_probability=a.mlm_prob)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step = 0
    if resume:
        st = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
        print(f"resuming from step {step}")

    # data order is a fixed function of (seed, epoch), so resuming skips exactly the seen batches
    micro = a.batch_size
    t0, running = time.time(), 0.0
    model.train()
    while step < total:
        epoch, pos = divmod(step, per_epoch)
        order = list(range(len(blocks)))
        random.Random(a.seed * 1000 + epoch).shuffle(order)
        for b in range(pos * a.grad_accum, per_epoch * a.grad_accum):
            idx = order[b * micro:(b + 1) * micro] or order[:micro]   # tiny files: reuse blocks
            batch = collate([{"input_ids": blocks[i]} for i in idx])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=batch["input_ids"].to(device), labels=batch["labels"].to(device)).loss
            scaler.scale(loss / a.grad_accum).backward()
            running += loss.item() / a.grad_accum
            if (b + 1) % a.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{total} loss {running / 100:.4f} ({time.time() - t0:.0f}s)", flush=True)
                running = 0.0
            if step % a.save_every == 0:
                save_checkpoint(ckpt, model, tok, opt, sched, scaler, step)
                print(f"checkpoint at step {step}", flush=True)
            if step >= total:
                break
    save_checkpoint(ckpt, model, tok, opt, sched, scaler, step)
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")
    print(f"done: {step} steps in {time.time() - t0:.0f}s; model -> {out / 'final'}")


if __name__ == "__main__":
    main()
