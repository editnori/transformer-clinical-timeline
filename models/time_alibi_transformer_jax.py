"""Time-aware Transformer with ALiBi-time biases and topic embeddings."""

from __future__ import annotations

import functools
import math
import time
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np


# ----------------------- weight initialisation helpers -----------------------


def glorot_uniform(key: jax.random.KeyArray, shape: tuple[int, ...]) -> jnp.ndarray:
    fan_in = np.prod(shape[:-1]) if len(shape) > 1 else shape[0]
    fan_out = shape[-1]
    limit = math.sqrt(6.0 / float(fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def zeros(shape: tuple[int, ...]) -> jnp.ndarray:
    return jnp.zeros(shape, dtype=jnp.float32)


def ones(shape: tuple[int, ...]) -> jnp.ndarray:
    return jnp.ones(shape, dtype=jnp.float32)


# ------------------------------- layer normalisation -------------------------------


def layernorm(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    normed = (x - mean) / jnp.sqrt(var + eps)
    return normed * gamma + beta


# ------------------------------------ dropout ------------------------------------


def dropout(rng: jax.random.KeyArray, x: jnp.ndarray, rate: float, train: bool) -> jnp.ndarray:
    if not train or rate <= 0.0:
        return x
    keep = 1.0 - rate
    mask = jax.random.bernoulli(rng, p=keep, shape=x.shape)
    return (x * mask.astype(x.dtype)) / keep


# ------------------------------------ SwiGLU ------------------------------------


def swiglu_forward(x: jnp.ndarray, params: Dict[str, jnp.ndarray], rng: jax.random.KeyArray, dropout_rate: float, train: bool) -> jnp.ndarray:
    W1, W2, Wo = params["W1"], params["W2"], params["Wo"]
    b1 = params.get("b1")
    b2 = params.get("b2")
    bo = params.get("bo")

    u = x @ W1 if b1 is None else x @ W1 + b1
    v = x @ W2 if b2 is None else x @ W2 + b2
    gated = jax.nn.silu(u) * v
    gated = dropout(rng, gated, dropout_rate, train)
    out = gated @ Wo if bo is None else gated @ Wo + bo
    return out


# -------------------------------- multi-head attention -------------------------------


def split_heads(x: jnp.ndarray, n_heads: int) -> jnp.ndarray:
    B, T, C = x.shape
    head_dim = C // n_heads
    return x.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)


def combine_heads(x: jnp.ndarray) -> jnp.ndarray:
    B, H, T, Dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * Dh)


def compute_time_bias(dt_to_now: jnp.ndarray, slopes: jnp.ndarray, tau: float) -> jnp.ndarray:
    B, T = dt_to_now.shape
    dt_i = dt_to_now[:, :, None]
    dt_j = dt_to_now[:, None, :]
    dt_diff = jnp.maximum(0.0, dt_j - dt_i)
    penalty = jnp.log1p(dt_diff / tau)
    penalty = penalty[:, None, :, :]
    return slopes[None, :, None, None] * penalty


def mha_time(
    params: Dict[str, jnp.ndarray],
    x: jnp.ndarray,
    attn_mask: jnp.ndarray,
    dt_to_now: jnp.ndarray,
    slopes: jnp.ndarray,
    tau: float,
    n_heads: int,
    rng: jax.random.KeyArray,
    dropout_rate: float,
    train: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    Wq, Wk, Wv, Wo = params["Wq"], params["Wk"], params["Wv"], params["Wo"]
    head_dim = x.shape[-1] // n_heads

    Q = split_heads(x @ Wq, n_heads)
    K = split_heads(x @ Wk, n_heads)
    V = split_heads(x @ Wv, n_heads)

    logits = (Q @ K.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(head_dim))
    logits = logits - compute_time_bias(dt_to_now, slopes, tau)

    if attn_mask is not None:
        key_mask = attn_mask[:, None, None, :].astype(jnp.float32)
        logits = logits + (1.0 - key_mask) * (-1e9)

    attn = jax.nn.softmax(logits, axis=-1)
    attn = dropout(rng, attn, dropout_rate, train)
    ctx = attn @ V
    out = combine_heads(ctx) @ Wo
    return out, attn


# --------------------------- transformer encoder block ---------------------------


def encoder_block(
    params: Dict[str, Any],
    x: jnp.ndarray,
    attn_mask: jnp.ndarray,
    dt_to_now: jnp.ndarray,
    rng: jax.random.KeyArray,
    train: bool,
    dropout_rate: float,
    n_heads: int,
) -> jnp.ndarray:
    rng1, rng2 = jax.random.split(rng)
    x_norm = layernorm(x, params["ln1_gamma"], params["ln1_beta"])
    mha_out, _ = mha_time(
        params["mha"],
        x_norm,
        attn_mask,
        dt_to_now,
        jax.nn.softplus(params["slopes"]),
        float(params["tau"]),
        n_heads,
        rng1,
        dropout_rate,
        train,
    )
    x = x + dropout(rng1, mha_out, dropout_rate, train)

    y_norm = layernorm(x, params["ln2_gamma"], params["ln2_beta"])
    ffn_out = swiglu_forward(y_norm, params["ffn"], rng2, dropout_rate, train)
    return x + dropout(rng2, ffn_out, dropout_rate, train)


# ------------------------------------ init helpers ------------------------------------


def init_block_params(key: jax.random.KeyArray, d_model: int, n_heads: int, d_ff: int, tau: float) -> Dict[str, Any]:
    kq, kk, kv, ko, kff1, kff2, kffo, _ = jax.random.split(key, 8)
    Wq = glorot_uniform(kq, (d_model, d_model))
    Wk = glorot_uniform(kk, (d_model, d_model))
    Wv = glorot_uniform(kv, (d_model, d_model))
    Wo = glorot_uniform(ko, (d_model, d_model))
    W1 = glorot_uniform(kff1, (d_model, d_ff))
    W2 = glorot_uniform(kff2, (d_model, d_ff))
    Wo_ff = glorot_uniform(kffo, (d_ff, d_model))
    slopes = jnp.ones((n_heads,), dtype=jnp.float32) * 0.5
    return {
        "ln1_gamma": ones((d_model,)),
        "ln1_beta": zeros((d_model,)),
        "ln2_gamma": ones((d_model,)),
        "ln2_beta": zeros((d_model,)),
        "mha": {"Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo},
        "ffn": {"W1": W1, "W2": W2, "Wo": Wo_ff},
        "slopes": slopes,
        "tau": jnp.array(tau, dtype=jnp.float32),
    }


def init_model(
    key: jax.random.KeyArray,
    vocab_size: int,
    n_domains: int,
    n_note_domains: int,
    n_topics: int,
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    d_ff: int = 1024,
    tau: float = 24.0,
) -> tuple[Dict[str, Any], int]:
    splits = 4 + n_layers
    k_tok, k_dom, k_note, k_topic, k_val, *block_keys = jax.random.split(key, splits)
    E_c = glorot_uniform(k_tok, (vocab_size, d_model))
    E_d = glorot_uniform(k_dom, (n_domains, d_model))
    E_note = glorot_uniform(k_note, (n_note_domains, d_model))
    E_topic = glorot_uniform(k_topic, (n_topics, d_model))
    W_val = glorot_uniform(k_val, (1, d_model))
    blocks = [init_block_params(k, d_model, n_heads, d_ff, tau) for k in block_keys]
    ln_f_gamma, ln_f_beta = ones((d_model,)), zeros((d_model,))
    W_out = glorot_uniform(jax.random.PRNGKey(777), (d_model, vocab_size))
    params = {
        "E_c": E_c,
        "E_d": E_d,
        "E_note": E_note,
        "E_topic": E_topic,
        "W_val": W_val,
        "blocks": blocks,
        "ln_f_gamma": ln_f_gamma,
        "ln_f_beta": ln_f_beta,
        "W_out": W_out,
    }
    return params, n_heads


# ----------------------------------- forward pass -----------------------------------


def embed_inputs(
    params: Dict[str, Any],
    tokens: jnp.ndarray,
    domains: jnp.ndarray,
    note_domains: jnp.ndarray,
    topic_ids: jnp.ndarray,
    values: jnp.ndarray,
) -> jnp.ndarray:
    tok_emb = jnp.take(params["E_c"], tokens, axis=0)
    dom_emb = jnp.take(params["E_d"], domains, axis=0)
    note_emb = jnp.take(params["E_note"], note_domains, axis=0)
    topic_emb = jnp.take(params["E_topic"], topic_ids, axis=0)
    v = jnp.nan_to_num(values, nan=0.0)
    val_emb = v[..., None] @ params["W_val"]
    return tok_emb + dom_emb + note_emb + topic_emb + val_emb


def model_forward(
    params: Dict[str, Any],
    n_heads: int,
    batch: Dict[str, jnp.ndarray],
    rng: jax.random.KeyArray,
    train: bool = True,
    dropout_rate: float = 0.1,
) -> jnp.ndarray:
    tokens = batch["tokens"]
    domains = batch["domains"]
    note_domains = batch["note_domains"]
    topic_ids = batch["topic_ids"]
    values = batch["values"]
    dt_to_now = batch["dt_to_now"]
    attn_mask = batch["attn_mask"]

    x = embed_inputs(params, tokens, domains, note_domains, topic_ids, values)
    key = rng
    for block in params["blocks"]:
        key, sub = jax.random.split(key)
        x = encoder_block(block, x, attn_mask, dt_to_now, sub, train, dropout_rate, n_heads)

    x = layernorm(x, params["ln_f_gamma"], params["ln_f_beta"])
    return x @ params["W_out"]


# ------------------------------------- losses -------------------------------------


def cross_entropy_loss(logits: jnp.ndarray, targets: jnp.ndarray, ignore_index: int = -1) -> jnp.ndarray:
    logp = jax.nn.log_softmax(logits, axis=-1)
    B, T, V = logits.shape
    tgt = targets.reshape(-1)
    mask = (tgt != ignore_index).astype(jnp.float32)
    idx = jnp.arange(B * T)
    ll = logp.reshape(B * T, V)[idx, jnp.maximum(tgt, 0)] * mask
    denom = jnp.maximum(1.0, jnp.sum(mask))
    return -jnp.sum(ll) / denom


def mem_loss(params: Dict[str, Any], n_heads: int, batch: Dict[str, jnp.ndarray], rng: jax.random.KeyArray, train: bool = True) -> jnp.ndarray:
    logits = model_forward(params, n_heads, batch, rng, train=train)
    return cross_entropy_loss(logits, batch["mem_targets"], ignore_index=-1)


# ----------------------------------- optimiser -----------------------------------


def adamw_init(
    params: Dict[str, Any],
    lr: float = 3e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    wd: float = 0.01,
    eps: float = 1e-8,
):
    opt = {"lr": lr, "b1": beta1, "b2": beta2, "wd": wd, "eps": eps, "t": jnp.array(0)}
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return opt, m, v


def adamw_step(
    params: Dict[str, Any],
    grads: Dict[str, Any],
    opt: Dict[str, Any],
    m: Dict[str, Any],
    v: Dict[str, Any],
):
    t = opt["t"] + 1
    b1, b2, lr, wd, eps = opt["b1"], opt["b2"], opt["lr"], opt["wd"], opt["eps"]
    m = jax.tree_util.tree_map(lambda m_i, g: b1 * m_i + (1 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v_i, g: b2 * v_i + (1 - b2) * (g * g), v, grads)
    mhat = jax.tree_util.tree_map(lambda m_i: m_i / (1 - b1 ** t), m)
    vhat = jax.tree_util.tree_map(lambda v_i: v_i / (1 - b2 ** t), v)

    wd_mask = jax.tree_util.tree_map(lambda p: p.ndim >= 2, params)

    def update_param(p, m_i, v_i, decay_flag):
        decay = jnp.asarray(decay_flag, dtype=p.dtype)
        p = p - lr * wd * decay * p
        return p - lr * m_i / (jnp.sqrt(v_i) + eps)

    new_params = jax.tree_util.tree_map(update_param, params, mhat, vhat, wd_mask)
    new_opt = dict(opt)
    new_opt["t"] = t
    return new_params, new_opt, m, v


# ---------------------------- synthetic sanity generator ----------------------------


class SyntheticEHR:
    """Generate synthetic EHR-like sequences as a quick smoke test."""

    def __init__(self, vocab_size: int = 2048, n_domains: int = 6, n_topics: int = 8, seq_len: int = 256, batch_size: int = 32, key: int = 0):
        self.vocab_size = vocab_size
        self.n_domains = n_domains
        self.n_topics = n_topics
        self.L = seq_len
        self.B = batch_size
        self.key = jax.random.PRNGKey(key)
        self.MASK_ID = 1
        self.PAD_ID = 0
        self.DOM_MEAS = 0
        self.DOM_DRUG = 1
        self.DOM_COND = 3
        self.DOM_NOTE = 5
        self.ID_AMIO = 10
        self.ID_QTC_HIGH = 11
        self.ID_RENAL_LOW = 12
        self.ID_DECISION_A = 100
        self.ID_DECISION_B = 101

    def _sample_domains(self, key):
        return jax.random.randint(key, (self.B, self.L), 0, self.n_domains)

    def _base_tokens(self, key):
        return jax.random.randint(key, (self.B, self.L), 2, self.vocab_size)

    def _inject_logic(self, tokens, domains, topics, dt):
        B, L = tokens.shape
        k1, k2, k3 = jax.random.split(self.key, 3)
        self.key = k3
        pos_qtc = jax.random.randint(k1, (B,), L - 40, L - 5)
        pos_dec = jax.random.randint(k2, (B,), L - 6, L - 1)

        tokens = tokens.at[jnp.arange(B), pos_qtc].set(self.ID_QTC_HIGH)
        domains = domains.at[jnp.arange(B), pos_qtc].set(self.DOM_MEAS)

        pos_amio = jnp.clip(pos_qtc - jax.random.randint(k2, (B,), 5, 50), 5, L - 10)
        tokens = tokens.at[jnp.arange(B), pos_amio].set(self.ID_AMIO)
        domains = domains.at[jnp.arange(B), pos_amio].set(self.DOM_DRUG)

        pos_renal = jnp.clip(pos_qtc - jax.random.randint(k1, (B,), 2, 60), 2, L - 10)
        tokens = tokens.at[jnp.arange(B), pos_renal].set(self.ID_RENAL_LOW)
        domains = domains.at[jnp.arange(B), pos_renal].set(self.DOM_MEAS)

        dt_qtc = dt[jnp.arange(B), pos_qtc]
        dt_amio = dt[jnp.arange(B), pos_amio]
        cond_recent = (dt_qtc <= 4.0) & (dt_amio <= 24.0)
        choose_B = cond_recent
        decision_ids = jnp.where(choose_B, self.ID_DECISION_B, self.ID_DECISION_A)
        tokens = tokens.at[jnp.arange(B), pos_dec].set(decision_ids)
        domains = domains.at[jnp.arange(B), pos_dec].set(self.DOM_NOTE)
        topics = topics.at[jnp.arange(B), :].set(jax.random.randint(k1, (B, self.L), 1, self.n_topics + 1))
        return tokens, domains, topics

    def batch(self, mask_prob: float = 0.15) -> Dict[str, jnp.ndarray]:
        k1, k2, k3, k_mask, k80, k50, k_ids, new_key = jax.random.split(self.key, 8)
        self.key = new_key
        domains = self._sample_domains(k1)
        tokens = self._base_tokens(k2)
        topics = jax.random.randint(k3, (self.B, self.L), 1, self.n_topics + 1)

        steps = jnp.arange(self.L)[None, :]
        dt_to_now = (self.L - 1 - steps) * 0.5
        dt_to_now = jnp.repeat(dt_to_now, self.B, axis=0)
        values = jax.random.normal(k3, (self.B, self.L))

        tokens, domains, topics = self._inject_logic(tokens, domains, topics, dt_to_now)
        attn_mask = jnp.ones((self.B, self.L), dtype=jnp.float32)

        mask_sel = jax.random.bernoulli(k_mask, p=mask_prob, shape=(self.B, self.L))
        bias_window = jnp.arange(self.L)[None, :] > (self.L - 8)
        mask_sel = mask_sel | bias_window

        mem_targets = jnp.where(mask_sel, tokens, -jnp.ones_like(tokens))
        repl_mask = jax.random.bernoulli(k80, p=0.8, shape=(self.B, self.L)) & mask_sel
        tokens = jnp.where(repl_mask, jnp.full_like(tokens, self.MASK_ID), tokens)
        repl_rand = jax.random.bernoulli(k50, p=0.5, shape=(self.B, self.L)) & mask_sel & (~repl_mask)
        rand_ids = jax.random.randint(k_ids, (self.B, self.L), 2, self.vocab_size)
        tokens = jnp.where(repl_rand, rand_ids, tokens)

        return {
            "tokens": tokens.astype(jnp.int32),
            "domains": domains.astype(jnp.int32),
            "note_domains": jnp.zeros_like(tokens, dtype=jnp.int32),
            "topic_ids": topics.astype(jnp.int32),
            "values": values.astype(jnp.float32),
            "dt_to_now": dt_to_now.astype(jnp.float32),
            "attn_mask": attn_mask,
            "mem_targets": mem_targets.astype(jnp.int32),
        }


# ----------------------------------- training helper -----------------------------------


@functools.partial(jax.jit, static_argnums=(1, 4))
def loss_and_grads(params: Dict[str, Any], n_heads: int, batch: Dict[str, jnp.ndarray], rng: jax.random.KeyArray, train: bool, dropout_rate: float):
    def _loss(p):
        return mem_loss(p, n_heads, batch, rng, train=train)

    loss, grads = jax.value_and_grad(_loss, allow_int=True)(params)
    return loss, grads


def train_synthetic(iters: int = 200, vocab: int = 2048, n_domains: int = 6, n_topics: int = 8) -> Dict[str, Any]:
    rng = jax.random.PRNGKey(42)
    synth = SyntheticEHR(vocab_size=vocab, n_domains=n_domains, n_topics=n_topics)
    params, n_heads = init_model(jax.random.PRNGKey(0), vocab, n_domains, n_note_domains=6, n_topics=n_topics)
    opt, m, v = adamw_init(params)
    for step in range(1, iters + 1):
        batch = synth.batch()
        rng, sub = jax.random.split(rng)
        loss, grads = loss_and_grads(params, n_heads, batch, sub, True, 0.1)
        params, opt, m, v = adamw_step(params, grads, opt, m, v)
        if step % 50 == 0:
            print(f"step {step:4d} loss {float(loss):.4f}")
    return params


if __name__ == "__main__":
    train_synthetic()
