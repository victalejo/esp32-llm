# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "sentencepiece", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Train a tiny Llama-style model on Spanish TinyStories for esp32-llm.

Meant to run on a remote GPU (Hugging Face Jobs or Colab), not on the Mac.

  bench   time data prep and training for each config, check the export
  train   prepare the data, train one config and export it (resumable)

The model and the export follow llama2.c (model.py, export.py legacy format,
tokenizer.py), so the firmware and tools/pack_model.py read the result as is.
"""
import argparse
import math
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

DATASET = "igorshilov/tinystories_spanish"
TRAIN_SHARDS = [f"data/train-0000{i}-of-00008.parquet" for i in range(8)]
VALID_SHARD = "data/validation-00000-of-00001.parquet"
TOTAL_TRAIN_STORIES = 2_119_719

CONFIGS = {
    # ~1.1M params; KV cache at 128 tokens fits the firmware's current RAM budget
    "small": dict(dim=128, n_layers=5, n_heads=8, n_kv_heads=2, hidden_dim=344),
    # ~2.6M params; needs a smaller (int8) KV cache on the board
    "large": dict(dim=192, n_layers=6, n_heads=8, n_kv_heads=2, hidden_dim=448),
}
VOCAB_SIZE = 2048
SEQ_LEN = 256


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


# ----------------------------------------------------------------------------
# Model (llama2.c model.py, without dropout)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def precompute_freqs(head_dim, seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (b, t, h, d); rotate interleaved pairs (2i, 2i+1) like run.c
    xr, xi = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    out = torch.stack((xr * cos - xi * sin, xr * sin + xi * cos), dim=-1).flatten(3)
    return out.type_as(x)


def fake_int4(w, group):
    """w rounded like the q4 format of tools/pack_model.py: symmetric int4 in [-7, 7], one fp16 scale per
    group of `group` weights along a row. Gradients pass straight through to the fp32 weights."""
    rows, cols = w.shape
    wg = w.float().reshape(rows, cols // group, group)
    scale = (wg.abs().amax(-1, keepdim=True) / 7).half().float().clamp(min=1e-8)
    q = ((wg / scale).round().clamp(-7, 7) * scale).reshape(rows, cols).to(w.dtype)
    return w + (q - w).detach()


class Linear(nn.Linear):
    group = 0  # > 0: quantization-aware training with fake_int4

    def forward(self, x):
        return F.linear(x, fake_int4(self.weight, self.group) if self.group else self.weight)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads, self.n_kv_heads = c["n_heads"], c["n_kv_heads"]
        self.head_dim = c["dim"] // c["n_heads"]
        dim, kv_dim = c["dim"], c["n_kv_heads"] * self.head_dim
        self.attention_norm = RMSNorm(dim)
        self.wq = Linear(dim, dim, bias=False)
        self.wk = Linear(dim, kv_dim, bias=False)
        self.wv = Linear(dim, kv_dim, bias=False)
        self.wo = Linear(dim, dim, bias=False)
        self.ffn_norm = RMSNorm(dim)
        self.w1 = Linear(dim, c["hidden_dim"], bias=False)
        self.w2 = Linear(c["hidden_dim"], dim, bias=False)
        self.w3 = Linear(dim, c["hidden_dim"], bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        h = self.attention_norm(x)
        q = self.wq(h).view(b, t, self.n_heads, self.head_dim)
        k = self.wk(h).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(b, t, self.n_kv_heads, self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.wo(att.transpose(1, 2).reshape(b, t, -1))
        h = self.ffn_norm(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class Transformer(nn.Module):
    def __init__(self, c, vocab_size, max_seq_len):
        super().__init__()
        self.c, self.vocab_size, self.max_seq_len = c, vocab_size, max_seq_len
        self.tok_embeddings = nn.Embedding(vocab_size, c["dim"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["n_layers"]))
        self.norm = RMSNorm(c["dim"])
        self.output = Linear(c["dim"], vocab_size, bias=False)
        self.output.weight = self.tok_embeddings.weight  # tied, as in llama2.c
        cos, sin = precompute_freqs(c["dim"] // c["n_heads"], max_seq_len)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("w3.weight") or name.endswith("wo.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c["n_layers"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def set_qat(self, group):
        """Train against int4 weights (see fake_int4); 0 turns it off."""
        self.qat_group = group
        for m in self.modules():
            if isinstance(m, Linear):
                m.group = group

    def forward(self, tokens, targets=None):
        t = tokens.shape[1]
        emb = self.tok_embeddings.weight
        x = F.embedding(tokens, fake_int4(emb, self.qat_group) if getattr(self, "qat_group", 0) else emb)
        cos, sin = self.freqs_cos[:t], self.freqs_sin[:t]
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.output(self.norm(x))
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ----------------------------------------------------------------------------
# Export (llama2.c legacy format) and a numpy check of it

def export_llama2c(model, path):
    c = model.c
    out = bytearray(struct.pack("7i", c["dim"], c["hidden_dim"], c["n_layers"], c["n_heads"],
                                c["n_kv_heads"], model.vocab_size, model.max_seq_len))

    def put(t):
        out.extend(t.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes())

    put(model.tok_embeddings.weight)
    for name in ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3"):
        for layer in model.layers:
            put(getattr(layer, name).weight)
    put(model.norm.weight)
    put(model.freqs_cos[:model.max_seq_len])  # legacy fields, skipped by the firmware
    put(model.freqs_sin[:model.max_seq_len])
    with open(path, "wb") as f:
        f.write(out)


def numpy_forward(path, tokens):
    """run.c's forward over a token sequence, reading the exported file. Returns last logits."""
    data = open(path, "rb").read()
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq = struct.unpack_from("7i", data)
    w = np.frombuffer(data, dtype="<f4", offset=28)
    hs = dim // n_heads
    kv_dim = n_kv * hs
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        t = w[pos:pos + n].reshape(shape)
        pos += n
        return t

    emb = take(vocab, dim)
    rms_att = take(n_layers, dim)
    wq, wk, wv, wo = take(n_layers, dim, dim), take(n_layers, kv_dim, dim), take(n_layers, kv_dim, dim), take(n_layers, dim, dim)
    rms_ffn = take(n_layers, dim)
    w1, w2, w3 = take(n_layers, hidden, dim), take(n_layers, dim, hidden), take(n_layers, hidden, dim)
    rms_final = take(dim)

    def rmsnorm(x, g):
        return g * (x / np.sqrt(np.mean(x * x) + 1e-5))

    kc = np.zeros((n_layers, len(tokens), kv_dim), np.float32)
    vc = np.zeros_like(kc)
    for p, tok in enumerate(tokens):
        x = emb[tok].astype(np.float32).copy()
        hd = np.arange(0, hs, 2)
        freq = 1.0 / (10000.0 ** (hd / hs))
        cr, ci = np.cos(p * freq), np.sin(p * freq)
        for l in range(n_layers):
            xb = rmsnorm(x, rms_att[l])
            q, k, v = wq[l] @ xb, wk[l] @ xb, wv[l] @ xb
            for vec in (q, k):
                r = vec.reshape(-1, hs // 2, 2)
                a, b = r[..., 0].copy(), r[..., 1].copy()
                r[..., 0], r[..., 1] = a * cr - b * ci, a * ci + b * cr
            kc[l, p], vc[l, p] = k, v
            out = np.zeros(dim, np.float32)
            for h in range(n_heads):
                kvh = h // (n_heads // n_kv)
                qh = q[h * hs:(h + 1) * hs]
                keys = kc[l, :p + 1, kvh * hs:(kvh + 1) * hs]
                att = keys @ qh / np.sqrt(hs)
                att = np.exp(att - att.max())
                att /= att.sum()
                out[h * hs:(h + 1) * hs] = att @ vc[l, :p + 1, kvh * hs:(kvh + 1) * hs]
            x = x + wo[l] @ out
            xb = rmsnorm(x, rms_ffn[l])
            hb = w1[l] @ xb
            hb = hb / (1 + np.exp(-hb)) * (w3[l] @ xb)
            x = x + w2[l] @ hb
    return emb @ rmsnorm(x, rms_final)


# ----------------------------------------------------------------------------
# Tokenizer (llama2.c tinystories.py train_vocab + tokenizer.py export)

def train_tokenizer(texts, prefix, vocab_size):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for t in texts:
            f.write(t.strip().replace("\n", " ") + "\n")
        corpus = f.name
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=prefix, model_type="bpe", vocab_size=vocab_size,
        self_test_sample_size=0, input_format="text", character_coverage=1.0,
        num_threads=os.cpu_count(), split_digits=True, allow_whitespace_only_pieces=True,
        byte_fallback=True, unk_surface=r" \342\201\207 ", normalization_rule_name="identity",
        minloglevel=2)
    os.remove(corpus)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def export_tokenizer(sp, path):
    tokens, scores = [], []
    for i in range(sp.vocab_size()):
        t = sp.id_to_piece(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        tokens.append(t.replace("\u2581", " ").encode("utf-8"))
        scores.append(sp.get_score(i))
    with open(path, "wb") as f:
        f.write(struct.pack("I", max(len(t) for t in tokens)))
        for b, s in zip(tokens, scores):
            f.write(struct.pack("fI", s, len(b)))
            f.write(b)


def load_stories(shard):
    path = hf_hub_download(DATASET, shard, repo_type="dataset")
    return [t for t in pq.read_table(path, columns=["text_es"]).column("text_es").to_pylist() if t]


def tokenize(sp, texts):
    ids = sp.encode([t.strip() for t in texts], num_threads=os.cpu_count())
    out = []
    for seq in ids:
        out.append(1)  # BOS delimits stories, as in llama2.c
        out.extend(seq)
    return np.array(out, dtype=np.uint16)


# ----------------------------------------------------------------------------
# Training step

def make_optimizer(model, lr, weight_decay=0.1):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def get_batch(data, batch_size, seq_len, device):
    ix = np.random.randint(0, len(data) - seq_len - 1, batch_size)
    x = torch.from_numpy(np.stack([data[i:i + seq_len] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + seq_len] for i in ix]).astype(np.int64))
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def autocast_dtype():
    if not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def flash_bytes(c, vocab):
    """Approximate int8 image size: what the board reads from flash per token."""
    hs = c["dim"] // c["n_heads"]
    kv = c["n_kv_heads"] * hs
    per_layer = 2 * c["dim"] * c["dim"] + 2 * kv * c["dim"] + 3 * c["dim"] * c["hidden_dim"]
    return c["n_layers"] * per_layer + vocab * c["dim"]


# ----------------------------------------------------------------------------
# Commands

def cmd_bench(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device:", torch.cuda.get_device_name() if device == "cuda" else f"cpu x{os.cpu_count()}",
        "| torch", torch.__version__, "| cpus", os.cpu_count())
    work = tempfile.mkdtemp()

    t0 = time.time()
    stories = load_stories(TRAIN_SHARDS[0])
    t_load = time.time() - t0
    log(f"shard 0: {len(stories)} stories in {t_load:.0f}s")
    log("sample:", stories[0][:300].replace("\n", " "))

    t0 = time.time()
    sp = train_tokenizer(stories[:args.tok_stories], os.path.join(work, "tok"), VOCAB_SIZE)
    t_tok_train = time.time() - t0
    log(f"tokenizer ({VOCAB_SIZE}) trained on {args.tok_stories} stories in {t_tok_train:.0f}s")
    log("pieces:", sp.encode("Había una vez una niña llamada Lucía que tenía un perro.", out_type=str))

    t0 = time.time()
    sample = stories[:args.encode_stories]
    data = tokenize(sp, sample)
    t_enc = time.time() - t0
    tok_per_story = len(data) / len(sample)
    total_tokens = tok_per_story * TOTAL_TRAIN_STORIES
    enc_total = t_enc / len(sample) * TOTAL_TRAIN_STORIES
    log(f"tokenized {len(sample)} stories in {t_enc:.1f}s: {tok_per_story:.0f} tokens/story "
        f"-> full train split ~{total_tokens / 1e6:.0f}M tokens, ~{enc_total / 60:.0f} min to tokenize")
    load_total = t_load * len(TRAIN_SHARDS)
    log(f"downloading all {len(TRAIN_SHARDS)} shards: ~{load_total / 60:.0f} min")

    tok_path = os.path.join(work, "tok.bin")
    export_tokenizer(sp, tok_path)
    log(f"tokenizer export: {os.path.getsize(tok_path)} bytes")

    dtype = autocast_dtype()
    results = {}
    for name, c in CONFIGS.items():
        torch.manual_seed(0)
        model = Transformer(c, VOCAB_SIZE, SEQ_LEN).to(device)
        opt = make_optimizer(model, lr=1e-3)
        scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
        bs = args.batch_size
        losses = []

        def step():
            x, y = get_batch(data, bs, SEQ_LEN, device)
            with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
                _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            return loss

        for _ in range(args.warmup_steps):
            step()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for i in range(args.steps):
            loss = step()
            if i % 50 == 0 or i == args.steps - 1:
                losses.append(round(loss.item(), 3))
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        tok_s = args.steps * bs * SEQ_LEN / dt
        results[name] = tok_s
        fb = flash_bytes(c, VOCAB_SIZE)
        log(f"{name}: {model.n_params() / 1e6:.2f}M params, ~{fb / 1e6:.2f} MB int8 per token, "
            f"{tok_s / 1e3:.0f}K train tokens/s, loss {losses}")

        # the exported file must give the same logits under run.c's math
        path = os.path.join(work, f"{name}.bin")
        export_llama2c(model.float(), path)
        model.eval()
        probe = [1] + sp.encode("Había una vez")
        with torch.no_grad():
            ref = model(torch.tensor([probe], device=device))[0, -1].float().cpu().numpy()
        got = numpy_forward(path, probe)
        err = float(np.max(np.abs(ref - got)))
        log(f"{name}: export check max |logit diff| = {err:.2e} ({'OK' if err < 1e-3 else 'MISMATCH'})")

    prep = load_total + enc_total + t_tok_train
    log("---- estimates (training on the full split once, i.e. 1 epoch) ----")
    for name, tok_s in results.items():
        for epochs in (0.5, 1.0):
            train_s = total_tokens * epochs / tok_s
            log(f"{name}: {epochs} epoch ~{total_tokens * epochs / 1e6:.0f}M tokens -> train {train_s / 3600:.2f} h "
                f"+ prep {prep / 3600:.2f} h")


# ----------------------------------------------------------------------------
# Full training

def prepare_data(data_dir, tok_stories):
    """Train the tokenizer and tokenize every split once; later runs reuse the files."""
    os.makedirs(data_dir, exist_ok=True)
    prefix = os.path.join(data_dir, "tok")
    train_bin, val_bin = os.path.join(data_dir, "train.bin"), os.path.join(data_dir, "val.bin")
    if os.path.exists(train_bin) and os.path.exists(val_bin) and os.path.exists(prefix + ".model"):
        log("data already prepared in", data_dir)
        return spm.SentencePieceProcessor(model_file=prefix + ".model")

    first = load_stories(TRAIN_SHARDS[0])
    t0 = time.time()
    if os.path.exists(prefix + ".model"):  # resuming: the checkpoint only fits the tokenizer it was trained with
        sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
        log("reusing tokenizer", prefix + ".model")
    else:
        sp = train_tokenizer(first[:tok_stories], prefix, VOCAB_SIZE)
        log(f"tokenizer trained on {tok_stories} stories in {time.time() - t0:.0f}s")
    export_tokenizer(sp, os.path.join(data_dir, "tok.bin"))

    tmp = train_bin + ".tmp"
    n_tokens = 0
    with open(tmp, "wb") as f:
        for i, shard in enumerate(TRAIN_SHARDS):
            stories = first if i == 0 else load_stories(shard)
            ids = tokenize(sp, stories)
            ids.tofile(f)
            n_tokens += len(ids)
            log(f"train shard {i + 1}/{len(TRAIN_SHARDS)}: {len(stories)} stories, {n_tokens / 1e6:.0f}M tokens so far")
    os.replace(tmp, train_bin)
    tokenize(sp, load_stories(VALID_SHARD)).tofile(val_bin)
    log(f"data ready: {n_tokens / 1e6:.0f}M train tokens")
    return sp


@torch.no_grad()
def generate(model, sp, prompt, max_new, temperature, device):
    model.eval()
    tokens = [1] + sp.encode(prompt)
    for _ in range(max_new):
        x = torch.tensor([tokens[-model.max_seq_len:]], device=device)
        logits = model(x)[0, -1].float()
        if temperature == 0:
            nxt = int(torch.argmax(logits))
        else:
            nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1))
        if nxt == 1:
            break
        tokens.append(nxt)
    model.train()
    return sp.decode(tokens[1:])


@torch.no_grad()
def eval_loss(model, data, batches, batch_size, device, dtype):
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, batch_size, SEQ_LEN, device)
        with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def lr_at(step, max_steps, lr, warmup, min_ratio=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def hub_restore(repo, data_dir, out_dir):
    """Fetch the checkpoint and tokenizer of an earlier, interrupted job (ephemeral machines keep nothing)."""
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    files = set(api.list_repo_files(repo))
    if "ckpt.pt" not in files:
        return
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    for name, dst in (("ckpt.pt", out_dir), ("tok.model", data_dir), ("tok.vocab", data_dir)):
        if name in files:
            shutil.copy(hf_hub_download(repo, name), os.path.join(dst, name))
    log("restored checkpoint and tokenizer from", repo)


def hub_save(repo, data_dir, out_dir):
    """Upload the checkpoint, the export and the tokenizer; runs in the background so training goes on."""
    api = HfApi()
    files = [(os.path.join(out_dir, n), n) for n in ("ckpt.pt", "model.bin")]
    files += [(os.path.join(data_dir, n), n) for n in ("tok.model", "tok.vocab", "tok.bin")]
    ops = []
    for path, name in files:
        if os.path.exists(path):
            with open(path, "rb") as f:  # snapshot now: the next eval replaces the file while uploading
                ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=f.read()))
    return api.create_commit(repo, ops, commit_message="checkpoint", run_as_future=True)


def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log("device:", torch.cuda.get_device_name() if device == "cuda" else f"cpu x{os.cpu_count()}")
    if args.hub_repo:
        hub_restore(args.hub_repo, args.data, args.out)
    if args.init_from and not os.path.exists(os.path.join(args.data, "tok.model")):
        os.makedirs(args.data, exist_ok=True)  # the model only fits the tokenizer it was trained with
        for name in ("tok.model", "tok.vocab"):
            shutil.copy(hf_hub_download(args.init_from, name), os.path.join(args.data, name))
    sp = prepare_data(args.data, args.tok_stories)
    train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")

    c = CONFIGS[args.config]
    tokens_per_step = args.batch_size * SEQ_LEN
    max_steps = int(len(train) * args.epochs / tokens_per_step)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")

    torch.manual_seed(0)
    np.random.seed(0)
    model = Transformer(c, VOCAB_SIZE, SEQ_LEN).to(device)
    opt = make_optimizer(model, args.lr)
    dtype = autocast_dtype()
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    step, best_val = 0, float("inf")
    if args.init_from and not os.path.exists(ckpt_path):  # start of a fine-tune; a resumed one has its checkpoint
        model.load_state_dict(torch.load(hf_hub_download(args.init_from, "ckpt.pt"), map_location=device,
                                         weights_only=False)["model"])
        log("initialized from", args.init_from)
    if args.qat_group:
        model.set_qat(args.qat_group)
        log(f"quantization-aware training: int4, groups of {args.qat_group}")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best_val = ck["step"], ck["best_val"]
        np.random.seed(step)
        log(f"resumed from step {step}")
    log(f"{args.config}: {model.n_params() / 1e6:.2f}M params, {max_steps} steps of {tokens_per_step} tokens "
        f"({args.epochs} epoch over {len(train) / 1e6:.0f}M tokens)")

    t0, t_last = time.time(), time.time()
    upload = None
    while step < max_steps:
        lr = lr_at(step, max_steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, args.batch_size, SEQ_LEN, device)
        with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % 100 == 0:
            dt = time.time() - t_last
            t_last = time.time()
            eta = (max_steps - step) * dt / 100 / 3600
            log(f"step {step}/{max_steps} loss {loss.item():.3f} lr {lr:.2e} "
                f"{100 * tokens_per_step / dt / 1e3:.0f}K tok/s eta {eta:.2f} h")
        if step % args.eval_every == 0 or step == max_steps:
            vl = eval_loss(model, val, 50, args.batch_size, device, dtype)
            best_val = min(best_val, vl)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "best_val": best_val, "config": c}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            export_llama2c(model, os.path.join(args.out, "model.bin"))
            log(f"eval step {step}: val loss {vl:.3f} (best {best_val:.3f}), checkpoint + export saved")
            if args.hub_repo:
                if upload is not None and upload.done() and upload.exception() is not None:
                    log("hub upload failed:", repr(upload.exception()))
                if upload is not None and not upload.done():
                    log("previous hub upload still running, skipping this one")
                else:
                    upload = hub_save(args.hub_repo, args.data, args.out)
            log("sample (greedy):", generate(model, sp, "Había una vez", 120, 0.0, device).replace("\n", " "))
            log("sample (t=0.8):", generate(model, sp, "Había una vez", 120, 0.8, device).replace("\n", " "))

    if args.hub_repo:  # the last eval may have skipped its upload while an earlier one ran
        if upload is not None:
            upload.result()
        hub_save(args.hub_repo, args.data, args.out).result()
        log("final outputs uploaded to", args.hub_repo)
    log(f"done in {(time.time() - t0) / 3600:.2f} h; outputs in {args.out}: model.bin, ckpt.pt; tokenizer in {args.data}/tok.bin")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--tok-stories", type=int, default=100_000)
    b.add_argument("--encode-stories", type=int, default=100_000)
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--warmup-steps", type=int, default=20)
    b.add_argument("--steps", type=int, default=200)
    t = sub.add_parser("train")
    t.add_argument("--config", choices=sorted(CONFIGS), default="large")
    t.add_argument("--data", default="/content/data")
    t.add_argument("--out", default="/content/out")
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--tok-stories", type=int, default=200_000)
    t.add_argument("--init-from", help="model repo whose ckpt.pt and tokenizer start a fine-tune")
    t.add_argument("--qat-group", type=int, default=0, help="train against int4 weights, one scale per group")
    t.add_argument("--hub-repo", help="model repo to back up the checkpoint to and resume from (for ephemeral machines)")
    args = ap.parse_args()
    if args.cmd == "bench":
        cmd_bench(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    sys.exit(main())
