"""Train the character-level proxy LM. Usage:
python train_charlm.py data/pypi_meta.jsonl out/charlm [epochs]"""
import json, math, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(__file__))
from depbound.charlm import CharTokenizer, build_examples, new_model

def main():
    meta_path, out = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    torch.manual_seed(0); rng = random.Random(0)
    torch.set_num_threads(os.cpu_count())
    meta = [json.loads(l) for l in open(meta_path)]
    meta = [m for m in meta if m.get("summary") and not m.get("missing") and not m.get("error")
            and len(m["summary"]) >= 15]
    rng.shuffle(meta)
    n_test = int(0.15 * len(meta))
    split = {"test_unseen": [m["name"] for m in meta[:n_test]],
             "train": [m["name"] for m in meta[n_test:]]}
    os.makedirs(out, exist_ok=True)
    json.dump(split, open(f"{out}/split.json", "w"))
    train_meta = meta[n_test:]
    tok = CharTokenizer()
    model = new_model(len(tok), n_layer=4, n_embd=192, n_head=8)
    print("params", sum(p.numel() for p in model.parameters()), "train", len(train_meta), "test", n_test, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    bs, maxlen = 32, 256
    names = [m["name"] for m in train_meta]
    steps_per_epoch = math.ceil(len(train_meta) / bs)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=0.05)
    t0 = time.time(); step = 0
    model.train()
    for ep in range(epochs):
        ex = build_examples(train_meta, rng, all_names=names)   # fresh augmentation each epoch
        rng.shuffle(ex)
        tot = 0.0
        for i in range(0, len(ex), bs):
            batch = [tok.encode(e)[:maxlen] for e in ex[i:i + bs]]
            L = max(len(b) for b in batch)
            ids = torch.zeros(len(batch), L, dtype=torch.long)
            att = torch.zeros(len(batch), L, dtype=torch.long)
            for j, b in enumerate(batch):
                ids[j, :len(b)] = torch.tensor(b); att[j, :len(b)] = 1
            labels = ids.clone(); labels[att == 0] = -100
            loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tot += loss.item()
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        print(f"epoch {ep} mean loss {tot/steps_per_epoch:.4f}", flush=True)
        model.save_pretrained(out)
    print("done", time.time() - t0)

if __name__ == "__main__":
    main()
