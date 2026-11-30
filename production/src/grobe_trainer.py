#!/usr/bin/env python3
"""grobe_trainer.py — PyTorch CPU trainer for Grobe.
Matches sage-train.c exactly:
- Same byte-level BPE tokenizer (b2u mapping from vocab.json)
- Same architecture (H=576, NL=30, QH=9, KH=3, HD=64, FFN=1536, VOC=49152)
- Same LoRA format (MXLORA\x01 binary, q_proj + v_proj, rank 32)
Produces byte-identical grobe.lora that namek-chat already reads.
"""
import os, sys, json, struct, time, math, signal
from pathlib import Path
import torch
import torch.nn as nn
try:
    import ctypes
    _libc = ctypes.CDLL("libc.so.6")
    _libc.prctl(15, b"namek-train", 0, 0, 0)  # PR_SET_NAME=15, so pgrep -x namek-train works
except Exception:
    pass
import torch.nn.functional as F
from safetensors.torch import load_file

# ============ CONSTANTS (from sage-train.c) ============
H = 576
NL = 30
QH = 9
KH = 3
HD = 64
FFN = 1536
VOC = 49152
LORA_R = 32
SCALE = 2.0
EPS = 1e-5
SEQ = 32

# ============ ENV ============
D = Path(os.environ.get("PCTM_HOME", Path.home() / ".local/share/pc-truth-training"))
MODEL_PATH = os.environ.get("PT_MODEL", str(Path.home() / "models/smollm2-135m"))
SHARD_DIR = os.environ.get("PT_SHARDS", str(D / "shards/gold"))
CKPT_PATH = os.environ.get("PT_CKPT_OUT", str(D / "train.ckpt"))
LORA_PATH = os.environ.get("PT_LORA_OUT", str(D / "grobe.lora"))
CONST_PATH = str(D / "config/constitution.train.txt")
VOCAB_PATH = os.environ.get("PT_VOCAB", str(Path.home() / "Downloads/vocab.json"))
PER_SHARD = int(os.environ.get("PT_PER_SHARD", "100"))
BATCH = int(os.environ.get("PT_BATCH", "4"))
LR = float(os.environ.get("PT_LR", "0.0001"))
THREADS = int(os.environ.get("PT_THREADS", "2"))

# ============ TOKENIZER (matches b2u_init + vocab_load + byte_encode) ============
def b2u_init():
    mapping = {}
    n = 0
    for b in range(256):
        is_pr = (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255)
        if is_pr:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping

B2U = b2u_init()

def vocab_load(path):
    with open(path) as f:
        return json.load(f)

def byte_encode(text, vocab):
    out = []
    for byte in text.encode("utf-8", errors="replace"):
        ch = B2U[byte]
        out.append(vocab.get(ch, 0))
    return out

# ============ MODEL ============
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + EPS) * self.weight

def precompute_rope(seq_len, dim, base=10000.0):
    half = dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class LoRALinear(nn.Module):
    def __init__(self, W, in_f, out_f, r=LORA_R):
        super().__init__()
        self.register_buffer("W", W.clone())
        self.A = nn.Parameter(torch.empty(r, in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r))
        with torch.no_grad():
            self.A.uniform_(-0.5, 0.5).mul_(0.02)
    def forward(self, x):
        return F.linear(x, self.W) + F.linear(F.linear(x, self.A), self.B) * SCALE

class GrobeMLP(nn.Module):
    def __init__(self, gw, uw, dw):
        super().__init__()
        self.register_buffer("gw", gw)
        self.register_buffer("uw", uw)
        self.register_buffer("dw", dw)
    def forward(self, x):
        return F.linear(F.silu(F.linear(x, self.gw)) * F.linear(x, self.uw), self.dw)

class GrobeLayer(nn.Module):
    def __init__(self, i, state):
        super().__init__()
        p = f"model.layers.{i}."
        self.ln1 = RMSNorm(H); self.ln1.weight.data.copy_(state[p+"input_layernorm.weight"].float())
        self.ln2 = RMSNorm(H); self.ln2.weight.data.copy_(state[p+"post_attention_layernorm.weight"].float())
        self.q = LoRALinear(state[p+"self_attn.q_proj.weight"].float(), H, QH*HD)
        self.k = nn.Linear(H, KH*HD, bias=False); self.k.weight.data.copy_(state[p+"self_attn.k_proj.weight"].float())
        self.v = LoRALinear(state[p+"self_attn.v_proj.weight"].float(), H, KH*HD)
        self.o = nn.Linear(QH*HD, H, bias=False); self.o.weight.data.copy_(state[p+"self_attn.o_proj.weight"].float())
        self.mlp = GrobeMLP(
            state[p+"mlp.gate_proj.weight"].float(),
            state[p+"mlp.up_proj.weight"].float(),
            state[p+"mlp.down_proj.weight"].float(),
        )

class GrobeModel(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.embed = nn.Embedding(VOC, H)
        self.embed.weight.data.copy_(state["model.embed_tokens.weight"].float())
        self.final_norm = RMSNorm(H)
        self.final_norm.weight.data.copy_(state["model.norm.weight"].float())
        self.layers = nn.ModuleList([GrobeLayer(i, state) for i in range(NL)])
        cos, sin = precompute_rope(SEQ, HD)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
    def forward(self, ids):
        B, T = ids.shape
        x = self.embed(ids)
        for layer in self.layers:
            r = x
            h = layer.ln1(x)
            q = layer.q(h).view(B, T, QH, HD).transpose(1, 2)
            k = layer.k(h).view(B, T, KH, HD).transpose(1, 2)
            v = layer.v(h).view(B, T, KH, HD).transpose(1, 2)
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])
            rep = QH // KH
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(B, T, QH*HD)
            x = r + layer.o(attn)
            r = x
            x = r + layer.mlp(layer.ln2(x))
        x = self.final_norm(x)
        return x @ self.embed.weight.T

# ============ MXLORA I/O ============
def save_mxlora(model, path):
    with open(path, "wb") as f:
        f.write(b"MXLORA\x01")
        f.write(struct.pack("<i", NL))
        f.write(struct.pack("<i", LORA_R))
        for layer in model.layers:
            f.write(layer.q.A.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(layer.q.B.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(layer.v.A.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(layer.v.B.detach().cpu().numpy().astype("<f4").tobytes())

def load_mxlora(model, path):
    if not os.path.exists(path): return False
    with open(path, "rb") as f:
        if f.read(7) != b"MXLORA\x01": return False
        nl, r = struct.unpack("<ii", f.read(8))
        if nl != NL or r != LORA_R: return False
        for layer in model.layers:
            aq = torch.frombuffer(bytearray(f.read(LORA_R*H*4)), dtype=torch.float32).reshape(LORA_R, H)
            bq = torch.frombuffer(bytearray(f.read(QH*HD*LORA_R*4)), dtype=torch.float32).reshape(QH*HD, LORA_R)
            av = torch.frombuffer(bytearray(f.read(LORA_R*H*4)), dtype=torch.float32).reshape(LORA_R, H)
            bv = torch.frombuffer(bytearray(f.read(KH*HD*LORA_R*4)), dtype=torch.float32).reshape(KH*HD, LORA_R)
            with torch.no_grad():
                layer.q.A.data.copy_(aq); layer.q.B.data.copy_(bq)
                layer.v.A.data.copy_(av); layer.v.B.data.copy_(bv)
    return True

def ckpt_save(path, shard, off, step):
    with open(path, "w") as f:
        f.write(f"shard={shard}\noff={off}\nstep={step}\n")

def ckpt_load(path):
    if not os.path.exists(path): return 0, 0, 0
    s = o = st = 0
    for line in open(path):
        if line.startswith("shard="): s = int(line.split("=",1)[1])
        elif line.startswith("off="): o = int(line.split("=",1)[1])
        elif line.startswith("step="): st = int(line.split("=",1)[1])
    return s, o, st

STOP = False
def _stop(*_):
    global STOP
    STOP = True
signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)

# ============ MAIN ============
def main():
    torch.set_num_threads(THREADS)
    torch.manual_seed(42)

    print(f"[grobe] arch H={H} NL={NL} QH={QH} KH={KH} HD={HD} FFN={FFN} VOC={VOC}", flush=True)
    print(f"[grobe] LORA_R={LORA_R} SCALE={SCALE} SEQ={SEQ} BATCH={BATCH}", flush=True)

    vocab = vocab_load(VOCAB_PATH)
    print(f"[grobe] vocab {len(vocab)} tokens", flush=True)

    print(f"[grobe] loading {MODEL_PATH}/model.safetensors", flush=True)
    t0 = time.time()
    state = load_file(os.path.join(MODEL_PATH, "model.safetensors"))
    model = GrobeModel(state)
    model.train()
    print(f"[grobe] model loaded in {time.time()-t0:.1f}s ({sum(p.numel() for p in model.parameters()):,} params)", flush=True)

    if load_mxlora(model, LORA_PATH):
        print(f"[grobe] LoRA loaded from {LORA_PATH}", flush=True)
    else:
        print(f"[grobe] fresh LoRA", flush=True)

    const = ""
    if os.path.exists(CONST_PATH):
        const = open(CONST_PATH).read(200)
        print(f"[grobe] constitution {len(const)} chars", flush=True)

    shard_idx, off, gstep = ckpt_load(CKPT_PATH)
    print(f"[grobe] resume shard {shard_idx} step {gstep}", flush=True)

    shards = sorted([s for s in os.listdir(SHARD_DIR) if s.endswith(".txt")])
    print(f"[grobe] {len(shards)} shards in {SHARD_DIR}", flush=True)
    if shard_idx >= len(shards):
        print(f"[grobe] all done", flush=True); return

    lora_params = []
    for L in model.layers:
        lora_params += [L.q.A, L.q.B, L.v.A, L.v.B]
    opt = torch.optim.AdamW(lora_params, lr=LR, betas=(0.9, 0.999), eps=1e-8)

    for si in range(shard_idx, len(shards)):
        if STOP: break
        path = os.path.join(SHARD_DIR, shards[si])
        text = open(path, "r", errors="replace").read()
        if si == shard_idx and off > 0:
            text = text[off:]

        # Build token stream
        # Prepending constitution ONCE per shard instead of every line
        # (was wasting 50 of 64 tokens/step on the same primer)
        stream = []
        need = PER_SHARD * BATCH * SEQ + SEQ + 1
        stream.extend(byte_encode(const + "\n", vocab))  # once at start
        for line in text.split("\n"):
            if not line.strip(): continue
            stream.extend(byte_encode(line + "\n", vocab))
            if len(stream) >= need: break
        if len(stream) < SEQ * 2:
            print(f"[grobe] shard {si} too short ({len(stream)} toks)", flush=True)
            continue

        # Chunk
        n_seq = (len(stream) - SEQ) // SEQ
        n_batches = min(PER_SHARD, n_seq // BATCH)
        if n_batches == 0: continue

        X = []; Y = []
        for i in range(n_batches * BATCH):
            p = i * SEQ
            X.append(stream[p : p+SEQ])
            Y.append(stream[p+1 : p+SEQ+1])
        X = torch.tensor(X, dtype=torch.long)
        Y = torch.tensor(Y, dtype=torch.long)

        for bi in range(n_batches):
            if STOP:
                save_mxlora(model, LORA_PATH)
                ckpt_save(CKPT_PATH, si, 0, gstep)
                print(f"[grobe] stop at step {gstep}", flush=True)
                return
            xb = X[bi*BATCH : (bi+1)*BATCH]
            yb = Y[bi*BATCH : (bi+1)*BATCH]
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, VOC), yb.view(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            gstep += 1
            if True:
                print(f"[grobe] step {gstep} shard {si} loss {loss.item():.4f}", flush=True)
            save_mxlora(model, LORA_PATH)
            ckpt_save(CKPT_PATH, si, 0, gstep)

        ckpt_save(CKPT_PATH, si+1, 0, gstep)
        print(f"[grobe] done shard {si}, step {gstep}", flush=True)

    save_mxlora(model, LORA_PATH)
    ckpt_save(CKPT_PATH, si+1 if 'si' in dir() else 0, 0, gstep)
    print(f"[grobe] final step {gstep}", flush=True)

if __name__ == "__main__":
    main()
