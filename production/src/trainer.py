#!/usr/bin/env python3
# trainer.py — pctm trainer v0.1
# Trains one shard, saves checkpoint, exits 0. Or exits 0 on SIGUSR1.
import os, sys, json, signal, time, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STOP = False
def on_sig(*_):
    global STOP; STOP = True
signal.signal(signal.SIGUSR1, on_sig)
signal.signal(signal.SIGTERM, on_sig)

E = os.environ.get
PT_MODEL       = E("PT_MODEL")
PT_CKPT_IN     = E("PT_CKPT_IN", "")
PT_CKPT_OUT    = E("PT_CKPT_OUT")
PT_PROGRESS    = E("PT_PROGRESS", "/tmp/pctm_progress.txt")
PT_CHUNK       = E("PT_CHUNK")
PT_STOP_FILE   = E("PT_STOP_FILE", "")
PT_GLOBAL_STEP = int(E("PT_GLOBAL_STEP", "0"))
PT_EPOCH       = int(E("PT_EPOCH", "1"))
PT_THREADS     = int(E("PT_THREADS", "2"))
PT_SEQ_LEN     = int(E("PT_SEQ_LEN", "512"))
PT_ACCUM       = int(E("PT_ACCUM", "32"))
PT_LR          = float(E("PT_LR", "0.0002"))
PT_EOS_W       = float(E("PT_EOS_WEIGHT", "3.0"))
PT_REC_CUR     = int(E("PT_RECORD_CURSOR", "0"))
PT_SEQ_CUR     = int(E("PT_SEQUENCE_CURSOR", "0"))
PT_TOK_PROC    = int(E("PT_TOKENS_PROCESSED", "0"))

if not PT_CKPT_OUT or not PT_CHUNK:
    print("PT_CKPT_OUT and PT_CHUNK required", file=sys.stderr); sys.exit(2)

torch.set_num_threads(PT_THREADS)
torch.manual_seed(42); random.seed(42)

def caps():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return line.split(":",1)[1].strip().split()
    except Exception: pass
    return []
fl = caps()
prec = "bf16" if "avx512_bf16" in fl else "fp32"
print(f"[trainer] cpu: {' '.join(f for f in ['avx512_bf16','avx2','avx','sse4_2'] if f in fl) or 'sse'} precision: {prec}", flush=True)

src = PT_CKPT_IN if PT_CKPT_IN and os.path.isdir(PT_CKPT_IN) else PT_MODEL
if not src or not os.path.isdir(src):
    print(f"[trainer] bad source: {src}", file=sys.stderr); sys.exit(2)

print(f"[trainer] load: {src}", flush=True)
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
mdl = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32, trust_remote_code=True)
mdl.train()
print(f"[trainer] {sum(p.numel() for p in mdl.parameters()):,} params", flush=True)

eos_id = tok.eos_token_id or 0
pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
vocab = mdl.config.vocab_size
w = torch.ones(vocab, dtype=torch.float32)
if 0 <= eos_id < vocab: w[eos_id] = PT_EOS_W
crit = torch.nn.CrossEntropyLoss(weight=w, ignore_index=-100)
opt = torch.optim.AdamW(mdl.parameters(), lr=PT_LR)

gstep = PT_GLOBAL_STEP
tokens_proc = PT_TOK_PROC

if PT_CKPT_IN and os.path.isdir(PT_CKPT_IN):
    op = os.path.join(PT_CKPT_IN, "optimizer.pt")
    if os.path.exists(op): opt.load_state_dict(torch.load(op, map_location="cpu"))
    rp = os.path.join(PT_CKPT_IN, "rng.pt")
    if os.path.exists(rp):
        r = torch.load(rp, map_location="cpu")
        torch.set_rng_state(r.get("torch", torch.get_rng_state()))
        random.setstate(r.get("python", random.getstate()))
    sp = os.path.join(PT_CKPT_IN, "trainer_state.json")
    if os.path.exists(sp):
        s = json.load(open(sp))
        gstep = s.get("global_step", gstep)
        tokens_proc = s.get("tokens_processed", tokens_proc)

print(f"[trainer] resume step={gstep} tokens={tokens_proc}", flush=True)

text = open(PT_CHUNK, "r", errors="replace").read()
recs = [r for r in text.split("\n") if r.strip()]
seqs = []
for rec in recs:
    ids = tok.encode(rec, add_special_tokens=False) + [eos_id]
    for i in range(0, len(ids), PT_SEQ_LEN):
        seqs.append(ids[i:i+PT_SEQ_LEN])
print(f"[trainer] shard {len(text)}B {len(recs)} recs {len(seqs)} seqs", flush=True)

def pack(t):
    n = min(len(t), PT_SEQ_LEN)
    return (t[:n]+[pad_id]*(PT_SEQ_LEN-n),
            [1]*n+[0]*(PT_SEQ_LEN-n),
            t[:n]+[-100]*(PT_SEQ_LEN-n))

def wprog(rc, sc, tp, gs, loss, done):
    with open(PT_PROGRESS, "w") as f:
        f.write(f"record_cursor={rc}\nsequence_cursor={sc}\n")
        f.write(f"tokens_processed={tp}\nglobal_step={gs}\n")
        f.write(f"loss={loss:.6f}\ndone={done}\n")

def stop_req():
    return STOP or (PT_STOP_FILE and os.path.exists(PT_STOP_FILE))

start_idx = 0
t0 = time.time()
acc = 0; acc_loss = 0.0; last_loss = 0.0; tokens_run = 0
opt.zero_grad()
wprog(start_idx, 0, tokens_proc, gstep, 0.0, 0)

for i in range(start_idx, len(seqs)):
    ids, msk, lab = pack(seqs[i])
    inp = torch.tensor([ids], dtype=torch.long)
    am = torch.tensor([msk], dtype=torch.long)
    lb = torch.tensor([lab], dtype=torch.long)
    out = mdl(input_ids=inp, attention_mask=am)
    logits = out.logits[0, :-1, :].contiguous()
    lshift = lb[0, 1:].contiguous()
    loss = crit(logits.view(-1, logits.size(-1)), lshift.view(-1))
    (loss / PT_ACCUM).backward()
    acc += 1
    acc_loss += loss.item()
    tokens_run += len(seqs[i])
    if acc >= PT_ACCUM:
        opt.step(); opt.zero_grad()
        gstep += 1
        tokens_proc += tokens_run
        last_loss = acc_loss / acc
        acc = 0; acc_loss = 0.0; tokens_run = 0
        el = time.time() - t0
        tps = (tokens_proc - PT_TOK_PROC) / el if el > 0 else 0
        print(f"[trainer] step {gstep} loss={last_loss:.4f} tok/s={tps:.1f}", flush=True)
        wprog(i, 0, tokens_proc, gstep, last_loss, 0)
        if stop_req():
            print("[trainer] stop", flush=True); break

if acc > 0:
    opt.step(); opt.zero_grad()
    gstep += 1
    tokens_proc += tokens_run
    last_loss = acc_loss / acc

print(f"[trainer] save -> {PT_CKPT_OUT}", flush=True)
os.makedirs(PT_CKPT_OUT, exist_ok=True)
mdl.save_pretrained(PT_CKPT_OUT, safe_serialization=True)
tok.save_pretrained(PT_CKPT_OUT)
torch.save(opt.state_dict(), os.path.join(PT_CKPT_OUT, "optimizer.pt"))
torch.save({"torch": torch.get_rng_state(), "python": random.getstate()},
           os.path.join(PT_CKPT_OUT, "rng.pt"))
json.dump({"global_step": gstep, "epoch": PT_EPOCH,
           "tokens_processed": tokens_proc, "precision": prec},
          open(os.path.join(PT_CKPT_OUT, "trainer_state.json"), "w"))
wprog(len(seqs)-1, 0, tokens_proc, gstep, last_loss, 1)
el = time.time() - t0
print(f"[trainer] done {gstep} steps {tokens_proc} tokens {el:.0f}s", flush=True)
sys.exit(0)
