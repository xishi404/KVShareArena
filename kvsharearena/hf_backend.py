"""HF (transformers 4.52.4) receiver backend: prompt scaffold, RoPE position shifts, cache concatenation, and greedy decoding.

This is the receiver side shared by all HF-backend drivers. A method decides only how payload KV is
built and repaired; the receiver side is identical for every method.
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.cache_utils import DynamicCache

from .model_family import (build_rope_cache_from_model, rope_report, output_health,  # noqa: F401
                           template_pieces, chat_kwargs)

ROPE_MAX_POS = 40960


# ---------- RoPE re-rotation: shift already-rotated keys by delta positions ----------
def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def shift_k(k, delta, cos_c, sin_c):
    """k: [B,H,T,D], already rotated at position p -> rotate to p+delta. R(p+d)=R(d)R(p) with the same delta for every T. Computed in fp32."""
    if delta == 0:
        return k
    cos, sin = cos_c[abs(delta)], sin_c[abs(delta)]
    if delta < 0:
        sin = -sin
    kf = k.float()
    return (kf * cos + rotate_half(kf) * sin).to(k.dtype)


# ---------- cache utilities (transformers 4.52.4 list API) ----------
def cache_slice(cache, s, e):
    """Take the token range [s:e) and return a list of legacy tuples."""
    return [(cache.key_cache[i][:, :, s:e, :], cache.value_cache[i][:, :, s:e, :])
            for i in range(len(cache.key_cache))]


def cache_concat(segs, shifts=None, cos_c=None, sin_c=None):
    """segs: list of legacy lists; shifts: position shift of each segment's keys (None = unchanged). Returns a DynamicCache."""
    n_layers = len(segs[0])
    layers = []
    for li in range(n_layers):
        ks, vs = [], []
        for si, seg in enumerate(segs):
            k, v = seg[li]
            if shifts and shifts[si]:
                k = shift_k(k, shifts[si], cos_c, sin_c)
            ks.append(k)
            vs.append(v)
        layers.append((torch.cat(ks, dim=2), torch.cat(vs, dim=2)))
    return DynamicCache.from_legacy_cache(tuple(layers))


def kv_bytes_of(segs):
    """KV bytes actually held by the given legacy segments (tensor elements x element size, excluding allocator overhead)."""
    total = 0
    for seg in segs:
        for k, v in seg:
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return int(total)


class _FirstTokenClock(StoppingCriteria):
    """Record when the first generated token lands. Does not change generation: it never requests a stop."""

    def __init__(self, t0):
        self.t0 = t0
        self.t_first = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.t_first is None:
            torch.cuda.synchronize()
            self.t_first = time.perf_counter()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class HFReceiver:
    """Receiver model plus frozen template pieces; built once per process."""

    def __init__(self, model_id, dtype=torch.bfloat16, device="cuda"):
        self.model_id = model_id
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.cos_c, self.sin_c = build_rope_cache_from_model(self.model, ROPE_MAX_POS, self.device)
        self.rope = rope_report(self.model)
        self._phase0_gate()
        self.GEN_HEAD, self.USER_CLOSE = template_pieces(self.tok)
        self.CK = chat_kwargs(self.tok)
        self.n_layers = int(self.model.config.num_hidden_layers)

    def _phase0_gate(self):
        """Checks: shift_k(delta=0) is the identity, RoPE at position 0 is the identity, and a (+d, -d) round trip restores the input. Refuse to run otherwise."""
        k0 = torch.randn(1, 4, 3, self.cos_c.shape[-1], device=self.device, dtype=torch.bfloat16)
        assert torch.equal(shift_k(k0, 0, self.cos_c, self.sin_c), k0), "[gate] shift_k(delta=0) is not the identity"
        assert torch.allclose(self.cos_c[0], torch.ones_like(self.cos_c[0])) and \
            torch.allclose(self.sin_c[0], torch.zeros_like(self.sin_c[0])), \
            "[gate] RoPE cos[0] != 1 or sin[0] != 0 (inv_freq built incorrectly)"
        assert torch.allclose(shift_k(shift_k(k0, 137, self.cos_c, self.sin_c), -137,
                                      self.cos_c, self.sin_c).float(), k0.float(), atol=3e-2), \
            "[gate] shift_k round trip (+137, -137) did not restore the input"

    def ids_of(self, text, add_special=False):
        return self.tok(text, add_special_tokens=add_special, return_tensors="pt").input_ids.to(self.device)

    def open_user_prefix(self, sys_text, user_head):
        """[chat header + system + user header + start of the user text], without the closing tokens the template adds to the user message, so that later segments can be appended directly."""
        full = self.tok.apply_chat_template([{"role": "system", "content": sys_text},
                                             {"role": "user", "content": user_head}],
                                            tokenize=False, add_generation_prompt=False, **self.CK)
        assert full.endswith(self.USER_CLOSE)
        return full[: -len(self.USER_CLOSE)]

    @torch.no_grad()
    def prefill(self, ids, past=None):
        """Run one prefill segment and return the cache. Starts a new cache when past is None; positions advance with the attention_mask length."""
        if past is None:
            out = self.model(input_ids=ids, use_cache=True)
            return out.past_key_values
        past_len = past.key_cache[0].shape[2]
        attn = torch.ones((1, past_len + ids.shape[1]), dtype=torch.long, device=self.device)
        cache_pos = torch.arange(past_len, past_len + ids.shape[1], device=self.device)
        out = self.model(input_ids=ids, past_key_values=past, attention_mask=attn,
                         use_cache=True, cache_position=cache_pos)
        return out.past_key_values

    @torch.no_grad()
    def generate_with(self, past, full_ids, max_new):
        """transformers prefix-cache convention: input_ids carries the full sequence (segments covered by past plus the new segment); generate crops it to the part after the cache.
        Returns (text, sec, ttft_ms)."""
        past_len = past.key_cache[0].shape[2]
        assert full_ids.shape[1] > past_len, f"full({full_ids.shape[1]}) must be > past({past_len})"
        attn = torch.ones((1, full_ids.shape[1]), dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        clock = _FirstTokenClock(t0)
        out = self.model.generate(input_ids=full_ids, past_key_values=past, attention_mask=attn,
                                  max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id,
                                  stopping_criteria=StoppingCriteriaList([clock]))
        sec = time.perf_counter() - t0
        ttft_ms = (clock.t_first - t0) * 1000.0 if clock.t_first is not None else None
        return self.tok.decode(out[0][full_ids.shape[1]:], skip_special_tokens=True), sec, ttft_ms
