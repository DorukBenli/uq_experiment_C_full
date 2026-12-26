"""One frozen reader at a time. No reference answers or labels are imported.

The decoder starts at the final real prompt token. Left padding has zero mask
and each real sequence starts at rotary position zero. We read selected hidden
states before consuming the first generated token. Log probabilities exclude
the end marker. We keep the end marker separately for auditability.
"""
import json
import os
from pathlib import Path
from time import monotonic
import inspect
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
PINS = {"llama": "a2856192dd7c25b842431f39c179a6c2c2f627d1",
        "qwen": "a09a35458c702b33eeacc393d103063234e8bc28"}


def seconds():
    torch.cuda.synchronize()
    return monotonic()


def fingerprint(token_ids):
    from hashlib import sha256
    return sha256(np.asarray(token_ids, dtype="<i4").tobytes()).hexdigest()


class Reader:
    def __init__(self, member, root=ROOT):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Select a GPU with BF16 support")
        self.member = member
        self.path = Path(json.loads((root / "model_paths.json").read_text())[member])
        if self.path.name != PINS[member]:
            raise RuntimeError("Unexpected revision")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad = self.tok.pad_token_id
        self.net = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        self.backbone = self.net.model
        self.param = ("cache" if "cache" in inspect.signature(self.backbone.forward).parameters
                      else "past_key_values")
        self.device = self.net.device
        self.depth = len(self.backbone.layers)
        self.dim = self.net.config.hidden_size
        self.layers = sorted({8, 16, 24, self.depth, self.depth // 2})
        if self.depth != {"llama": 32, "qwen": 28}[member]:
            raise ValueError("Wrong architecture")
        generation = json.loads((self.path / "generation_config.json").read_text())
        stops = generation["eos_token_id"]
        self.ends = set(stops if isinstance(stops, list) else [stops])
        self.ends.add(self.tok.eos_token_id)
        self.letter_ids = self.letters("AB")
        if next(self.net.parameters()).dtype != torch.bfloat16:
            raise ValueError("Reader must remain in BF16")
        print(self.member, "revision", self.path.name, "hidden", self.layers,
              "stop tokens", sorted(self.ends), "pad", self.pad, flush=True)

    def letters(self, options):
        ids = [self.tok.encode(s, add_special_tokens=False) for s in options]
        if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != len(ids):
            raise ValueError("Choices must be unique single tokens")
        return [x[0] for x in ids]

    def encode(self, messages):
        # Freeze any use of the calendar in a chat template.
        tokens = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False,
            date_string="26 Dec 2026")
        if not tokens or len(tokens) > 4096:
            raise ValueError(f"Unexpected prompt length {len(tokens)}. No silent truncation.")
        return tokens

    def padded(self, prompts, width=None):
        sizes = np.asarray([len(p) for p in prompts], dtype=np.int32)
        width = int(width or sizes.max())
        if min(sizes) <= 0 or int(sizes.max()) > width:
            raise ValueError("Inputs must fit without truncation")
        batch = np.full((len(prompts), width), self.pad, dtype=np.int64)
        for i, tokens in enumerate(prompts):
            batch[i, -len(tokens):] = tokens
        ids = torch.as_tensor(batch, device=self.device)
        lengths = torch.as_tensor(sizes, device=self.device, dtype=torch.long)
        position = torch.arange(width, device=self.device)[None, :] + lengths[:, None] - width
        mask = (position >= 0).long()
        return ids, mask, position.clamp(min=0)

    @torch.inference_mode()
    def prefill(self, prompts, layers=(), kv=True, width=None):
        ids, mask, pos = self.padded(prompts, width)
        saved = {}
        def save(layer):
            def capture(module, args, result):
                x = result[0] if isinstance(result, tuple) else result
                saved[layer] = x[:, -1].clone()
            return capture

        hooks = [self.backbone.layers[k - 1].register_forward_hook(save(k))
                 for k in layers if k != self.depth]
        cache = DynamicCache(config=self.net.config) if kv else None
        try:
            out = self.backbone(input_ids=ids, attention_mask=mask, position_ids=pos,
                                use_cache=kv, **{self.param: cache})
        finally:
            for hook in hooks:
                hook.remove()
        last = out.last_hidden_state[:, -1]
        if self.depth in layers:
            saved[self.depth] = last.clone()
        logits = self.net.lm_head(last).float()
        return logits, saved, mask, pos[:, -1:], cache

    @torch.inference_mode()
    def check_hidden(self, prompts):
        # Compare the low-memory hooks with the library's own layer indexing.
        ids, mask, position = self.padded(prompts)
        reference = self.backbone(input_ids=ids, attention_mask=mask, position_ids=position,
                                  output_hidden_states=True, use_cache=False)
        logits, vectors, *_ = self.prefill(prompts, self.layers, kv=False)
        maximum = {layer: (vectors[layer] - reference.hidden_states[layer][:, -1])
                   .abs().max().item() for layer in self.layers}
        if any(maximum.values()):
            raise ValueError(f"Hidden-state indexing mismatch {maximum}")
        solo = self.prefill([prompts[0]], self.layers, kv=False)
        padded = torch.nn.functional.cosine_similarity(
            vectors[16][0].float(), solo[1][16][0].float(), dim=0).item()
        if padded < .995:
            raise ValueError(f"Padding sensitivity {padded}")
        return dict(layer_abs_error=maximum, layer16_padded_cosine=padded,
                    first_greedy_agrees=bool(logits[0].argmax() == solo[0][0].argmax()),
                    prompt_lengths=list(map(len, prompts)), choice_tokens=self.letter_ids)

    @torch.inference_mode()
    def advance(self, token, mask, pos, cache):
        next_mask = torch.cat((mask, mask.new_ones((len(mask), 1))), dim=1)
        next_pos = pos + 1
        out = self.backbone(input_ids=token[:, None], attention_mask=next_mask,
                            position_ids=next_pos, use_cache=True, **{self.param: cache})
        logits = self.net.lm_head(out.last_hidden_state[:, -1]).float()
        return logits, next_mask, next_pos

    @torch.inference_mode()
    def greedy(self, prompts, layers=(), limit=32):
        logits, hidden, mask, pos, cache = self.prefill(prompts, layers)
        count = len(prompts)
        ids = torch.full((count, limit), self.pad, device=self.device, dtype=torch.long)
        ll = torch.zeros((count, limit), device=self.device, dtype=torch.float)
        active = torch.ones(count, device=self.device, dtype=torch.bool)
        size = torch.zeros(count, device=self.device, dtype=torch.long)
        end = torch.full_like(size, -1)
        for t in range(limit):
            logp = logits.log_softmax(-1)
            if t == 0:
                entropy = -(logp.exp() * logp).sum(-1)
                margin = logits.topk(2).values.diff(dim=-1).squeeze(-1).neg()
            best, token = logp.max(-1)
            stop = torch.zeros_like(active)
            for code in self.ends:
                stop |= token.eq(code)
            end = torch.where(active & stop, token, end)
            active &= ~stop
            ids[:, t] = token
            ll[:, t] = torch.where(active, best, 0.)
            size += active.long()
            if t == limit - 1 or not active.any():
                break
            logits, mask, pos = self.advance(token, mask, pos, cache)
        return self.finish(ids, ll, size, end, entropy, margin), hidden

    def finish(self, ids, ll, size, end, entropy, margin):
        lengths = size.tolist()
        tokens = [row[:n] for row, n in zip(ids.tolist(), lengths)]
        probs = [row[:n] for row, n in zip(ll.tolist(), lengths)]
        texts = self.tok.batch_decode(tokens, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
        rows = []
        for i, (text, n, marker, h, m) in enumerate(zip(
                texts, lengths, end.tolist(), entropy.tolist(), margin.tolist())):
            rows.append(dict(text=text, tokens=tokens[i], logp=probs[i], n=n, eos=marker,
                             capped=marker < 0, entropy=h, top_gap=m,
                             mean_nll=-sum(probs[i]) / n if n else None))
        return rows

    @torch.inference_mode()
    def choices(self, prompts, letters="AB", layers=()):
        logits, hidden, *_ = self.prefill(prompts, layers, kv=False)
        scores = logits[:, self.letters(letters)]
        return scores.cpu().numpy(), hidden


def save_vectors(tensors):
    # Raw BF16 bits round-trip without saturation or changes in precision.
    return {f"L{k}": x.contiguous().view(torch.uint16).cpu().numpy()
            for k, x in tensors.items()}


def decode_vectors(bits):
    if bits.dtype != np.uint16:
        raise TypeError("Expected raw bfloat16 storage")
    return (bits.astype(np.uint32) << 16).view(np.float32)
