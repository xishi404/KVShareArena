#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model-family-independent chat-template and RoPE helpers, used for every model.

Qwen3 behavior is kept byte for byte so that earlier frozen results remain reproducible:
  - chat_kwargs: the Qwen3 template has an enable_thinking branch -> pass enable_thinking=False;
    the Llama-3.1 template has no such variable -> pass nothing.
  - build_rope_cache_from_model: reuse the (scaled) inv_freq of the model's own rotary_emb.
    Qwen3 (theta 1e6, no scaling) -> numerically identical to the standard theta formula;
    Llama-3.1 (theta 5e5 + llama3 rope_scaling, factor 8) -> inv_freq already includes the llama3
    piecewise scaling; hard-coding standard RoPE (theta only) would silently shift positions incorrectly.
"""
import torch


def chat_kwargs(tok):
    """Model-family-specific kwargs for apply_chat_template.
    Qwen3: {"enable_thinking": False} (keeps the frozen behavior); Llama-3.1 and other templates without the variable: {}."""
    tmpl = tok.chat_template or ""
    return {"enable_thinking": False} if "enable_thinking" in tmpl else {}


def template_pieces(tok):
    """Derive GEN_HEAD (assistant generation header) and USER_CLOSE (end of a user turn) from template differences, for any model family.
    Method: probe [system=s, user=SENT]; the difference between add_generation_prompt True and False gives GEN_HEAD;
          the suffix after the user content in the rendering without a generation prompt gives USER_CLOSE.
    Qwen3: GEN_HEAD='<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n', USER_CLOSE='<|im_end|>\\n';
    Llama: GEN_HEAD='<|start_header_id|>assistant<|end_header_id|>\\n\\n', USER_CLOSE='<|eot_id|>'."""
    ck = chat_kwargs(tok)
    _U = "%%KVA_USER_CONTENT_SENTINEL%%"
    probe = [{"role": "system", "content": "s"}, {"role": "user", "content": _U}]
    nogen = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=False, **ck)
    gen = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, **ck)
    assert gen.startswith(nogen), "chat template difference failed (the generation rendering does not extend the other one)"
    GEN_HEAD = gen[len(nogen):]
    assert nogen.count(_U) == 1, f"user-content sentinel found {nogen.count(_U)} times; USER_CLOSE derivation is unreliable"
    USER_CLOSE = nogen.split(_U, 1)[1]
    assert USER_CLOSE, "USER_CLOSE derivation is empty"
    return GEN_HEAD, USER_CLOSE


def build_rope_cache_from_model(model, max_pos, device):
    """Build fp32 cos/sin caches from the (scaled) inv_freq of the model's own rotary_emb.
    The composition rule R(p+d)=R(d)R(p) requires (1) angles linear in position (p*omega, true for any omega)
    and (2) no position-dependent scaling of cos/sin -> assert attention_scaling == 1 (true for llama3 and
    standard RoPE; yarn/longrope would differ). Returns (cos_c, sin_c) of shape [max_pos, head_dim] in fp32;
    index delta gives R(delta)."""
    rot = model.model.rotary_emb
    inv_freq = rot.inv_freq.detach().to(device=device, dtype=torch.float32)  # [head_dim/2], includes llama3 scaling
    attn_scaling = float(getattr(rot, "attention_scaling", 1.0))
    assert abs(attn_scaling - 1.0) < 1e-6, \
        f"attention_scaling={attn_scaling} != 1: the shift_k composition assumption does not hold (not llama3 or standard RoPE?); stopping"
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)             # [max_pos, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)      # [max_pos, head_dim]
    return emb.cos(), emb.sin()


def note_eos_strip_ids(tok, model):
    """Set of turn-end tokens stripped from the end of generated reports (used when freezing reports).
    Qwen: keep the frozen behavior, only {tok.eos_token_id} (frozen reports were stripped this way, byte for byte).
    Llama-3.1: strip the full eos set (gen_config.eos_token_id=[128001,128008,128009] includes <|eot_id|> 128009;
              the instruct turn-end token differs from tok.eos_token_id 128001, and a leftover <|eot_id|> would pollute the KV segment).
    Same criterion as chat_kwargs (a template with enable_thinking means the Qwen family)."""
    tmpl = tok.chat_template or ""
    if "enable_thinking" in tmpl:
        return {tok.eos_token_id}
    gce = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gce is None:
        return {tok.eos_token_id}
    return set(gce) if isinstance(gce, (list, tuple)) else {gce}


def output_health(text):
    """Output health checks (independent of the model family).
    Reported as summary observations; an empty answer is also a hard check when generating reports, because empty reports break KV concatenation.
      empty              : empty after strip;
      ctrl_leak          : leaked chat control-token literals ('<|'...); should not appear with skip_special_tokens=True;
      distinct_word_ratio: unique words / total words (repetition check; it collapses when positions or KV are broken);
      repetition         : distinct_word_ratio < 0.5 and non-empty, a repetitive degeneration;
      garbage            : empty or ctrl_leak or repetition (overall format failure)."""
    s = (text or "").strip()
    empty = 0 if s else 1
    ctrl_leak = 1 if "<|" in (text or "") else 0
    w = s.split()
    dwr = round(len(set(w)) / len(w), 3) if w else 1.0
    repetition = 1 if (w and dwr < 0.5) else 0
    return {"empty": empty, "ctrl_leak": ctrl_leak, "distinct_word_ratio": dwr,
            "repetition": repetition, "garbage": 1 if (empty or ctrl_leak or repetition) else 0}


def rope_report(model):
    """Snapshot of RoPE parameters (theta and scaling dict), recorded in the summary."""
    cfg = model.config
    rot = model.model.rotary_emb
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    return {
        "rope_theta": getattr(cfg, "rope_theta", None),
        "rope_scaling": getattr(cfg, "rope_scaling", None),
        "attention_scaling": float(getattr(rot, "attention_scaling", 1.0)),
        "head_dim": head_dim,
        "inv_freq_head4": rot.inv_freq.detach().float().cpu().tolist()[:4],
        "inv_freq_tail4": rot.inv_freq.detach().float().cpu().tolist()[-4:],
    }
