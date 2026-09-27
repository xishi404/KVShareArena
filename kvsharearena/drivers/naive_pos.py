"""naive_pos: position alignment (reference row, method class 3).

Each source is encoded in isolation (positions start at 0; question-blind). At answer time, the
keys of each segment are re-rotated with RoPE to their target absolute positions and the segments
are concatenated directly. No payload token is recomputed and no cross-segment attention is repaired.
"""
import torch

from ..contract import AnswerResult, BaseRepairMethod, register
from ..hf_backend import HFReceiver, cache_concat, cache_slice, kv_bytes_of


@register("naive_pos")
class NaivePos(BaseRepairMethod):
    track = frozenset({"re"})
    mechanism_class = 3
    provenance = "reference"
    backend = "hf"
    training_data = None
    cost_notes = ("recomputed_layer_tokens=0 (no payload recompute); dense_payload_layer_tokens = "
                  "payload tokens × layers; kv_bytes = bf16 K/V tensor bytes of all payload segments; "
                  "ttft_ms = host time from generate() call to first token (cuda-synchronized)")

    def setup(self, model_id, config):
        self.R = HFReceiver(model_id)

    def build_cache(self, source_text):
        R = self.R
        ids = R.ids_of(source_text)
        c = R.prefill(ids)                          # encode in isolation: positions start at 0
        return {"ids": ids, "kv": cache_slice(c, 0, ids.shape[1]), "n_tokens": int(ids.shape[1])}

    def answer(self, question, caches, config):
        R, exam = self.R, config["exam"]
        segA_ids = R.ids_of(R.open_user_prefix(exam["system_prompt"], exam["pre_ctx"]))
        cacheA_full = R.prefill(segA_ids)
        a_len = segA_ids.shape[1]
        segA = cache_slice(cacheA_full, 0, a_len)
        seg_list, shifts, id_list, cur = [segA], [0], [segA_ids], a_len
        for c in caches:
            seg_list.append(c["kv"])
            shifts.append(cur)                      # shift to the target absolute positions
            id_list.append(c["ids"])
            cur += c["n_tokens"]
        cache = cache_concat(seg_list, shifts, R.cos_c, R.sin_c)
        cache_len = cache.key_cache[0].shape[2]
        segB_ids = R.ids_of(exam["mid_q"] + question + exam["tail"] + R.USER_CLOSE + R.GEN_HEAD)
        full_ids = torch.cat(id_list + [segB_ids], dim=1)
        assert full_ids.shape[1] == cache_len + segB_ids.shape[1]
        text, sec, ttft_ms = R.generate_with(cache, full_ids, exam["max_new_tokens"])
        payload_tokens = sum(c["n_tokens"] for c in caches)
        kvb = kv_bytes_of([c["kv"] for c in caches])
        del cache
        torch.cuda.empty_cache()
        return AnswerResult(text=text, recomputed_layer_tokens=0,
                            dense_payload_layer_tokens=payload_tokens * R.n_layers,
                            kv_bytes=kvb, ttft_ms=ttft_ms,
                            aux={"sec": sec, "cache_len": int(cache_len), "a_len": int(a_len),
                                 "payload_tokens": int(payload_tokens)})

    def teardown(self):
        self.R = None
        torch.cuda.empty_cache()
