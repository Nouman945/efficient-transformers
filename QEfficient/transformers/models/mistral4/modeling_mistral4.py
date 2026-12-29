# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.mistral4.modeling_mistral4 import (
    Mistral4Attention,
    Mistral4Model,
    Mistral4MoE,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave,
    get_llama_4_attn_scale,
)

from QEfficient.transformers.cache_utils import QEffDynamicCache
from QEfficient.transformers.modeling_attn_mask_utils import _create_causal_mask
from QEfficient.transformers.moe import MoEFlavour, MoEWeights, QEffMoEBlockMixin, build_canonical_expert_weights
from QEfficient.utils.constants import MIN_MASKED_ATTENTION_VALUE


class QEffMistral4MoE(QEffMoEBlockMixin, Mistral4MoE):
    supported_moe_flavours = (MoEFlavour.DECODE_BMM, MoEFlavour.SIMPLE_LOOP)

    def transform_weights(self) -> MoEWeights:
        if not self.weights_transformed:
            self.moe_weights = build_canonical_expert_weights(
                gate_up=self.experts.gate_up_proj, down=self.experts.down_proj
            )
            del self.experts
            self.weights_transformed = True
        return self.moe_weights

    def route(self, x: torch.Tensor):
        if self.gate.num_group == self.gate.topk_group:
            # Every group is eligible. Avoid materializing a dense group mask and scattering into it.
            logits = F.linear(x, self.gate.weight)
            weights, indices = logits.softmax(-1).topk(self.gate.top_k, dim=-1)
            if self.gate.norm_topk_prob:
                weights = weights / (torch.einsum("tk->t", weights).unsqueeze(-1) + 1e-20)
            weights = weights * self.gate.routed_scaling_factor
        else:
            logits, weights, indices = self.gate(x)
        return (indices, weights), logits

    def apply_shared_experts(self, out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return out + self.shared_experts(residual)


class QEffMistral4Attention(Mistral4Attention):
    """Keep both MLA cache tensors single-headed, including during attention."""

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        past_key_values=None,
        batch_index=None,
        comp_ctx_lengths=None,
        **kwargs,
    ):
        if not isinstance(past_key_values, QEffDynamicCache):
            return super().forward(
                hidden_states, position_embeddings, attention_mask, position_ids, past_key_values, **kwargs
            )

        batch, seq_len, _ = hidden_states.shape
        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            query = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        query = query.view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rot = query.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        latent, k_rot = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        latent = self.kv_a_layernorm(latent).unsqueeze(1)
        cos, sin, query_scale = position_embeddings
        rotate = apply_rotary_pos_emb_interleave if self.config.rope_interleave else apply_rotary_pos_emb
        q_rot, k_rot = rotate(q_rot, k_rot.unsqueeze(1), cos, sin)

        cache_kwargs = {"position_ids": position_ids, "batch_index": batch_index}
        if comp_ctx_lengths is not None:
            cache_kwargs["CCL"] = comp_ctx_lengths.shape[0]
        latent, k_rot = past_key_values.update(latent, k_rot, self.layer_idx, cache_kwargs)

        # Move the key up-projection onto the query and the value up-projection after the
        # weighted sum. Neither projection then scales with the length of the cached prefix.
        kv_weight = self.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        k_up, v_up = kv_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        scores = ((q_nope * query_scale) @ k_up) @ latent.transpose(-2, -1)
        scores = (scores + (q_rot * query_scale) @ k_rot.transpose(-2, -1)) * self.scaling
        scores = torch.where(attention_mask, MIN_MASKED_ATTENTION_VALUE, scores)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        output = (weights @ latent) @ v_up.transpose(-2, -1)
        output = output.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.v_head_dim)
        return self.o_proj(output), weights


class QEffMistral4Model(Mistral4Model):
    def __qeff_init__(self):
        # Build one lookup table for all layers. Computing angles in fp16 on device loses
        # consecutive positions above 2048 and changes the YaRN attention scale.
        positions = torch.arange(self.config.max_position_embeddings, device=self.embed_tokens.weight.device)[None]
        cos, sin = self.rotary_emb(self.embed_tokens.weight, positions)
        rope = self.config.rope_parameters
        scale = get_llama_4_attn_scale(
            positions, rope["llama_4_scaling_beta"], rope["original_max_position_embeddings"]
        )
        self.register_buffer("cos_cached", cos[0], persistent=False)
        self.register_buffer("sin_cached", sin[0], persistent=False)
        self.register_buffer("query_scale", scale.flatten().to(cos.dtype), persistent=False)

    def get_dummy_pkv_cache(self, batch_size, seq_len):
        # Retain the normalized KV latent and the already rotated shared key, respectively.
        shape = (batch_size, 1, seq_len)
        return tuple(
            (
                self.embed_tokens.weight.new_zeros((*shape, self.config.kv_lora_rank)),
                self.embed_tokens.weight.new_zeros((*shape, self.config.qk_rope_head_dim)),
            )
            for _ in self.layers
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        comp_ctx_lengths=None,
        batch_index=None,
        **kwargs,
    ):
        if not isinstance(past_key_values, (tuple, list, QEffDynamicCache)):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        cache = past_key_values
        if not isinstance(cache, QEffDynamicCache):
            cache = QEffDynamicCache.from_legacy_cache(cache)
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        target_length = cache.get_seq_length() if comp_ctx_lengths is None else comp_ctx_lengths.shape[0]
        # Keep the -1 padding sentinel for cache writes only.
        positions = position_ids.clamp_min(0)
        mask = _create_causal_mask(positions, target_length)
        position_embeddings = (
            self.cos_cached[positions],
            self.sin_cached[positions],
            self.query_scale[positions][:, None, :, None],
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=cache,
                batch_index=batch_index,
                comp_ctx_lengths=comp_ctx_lengths,
            )
        return MoeModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states), past_key_values=cache.to_legacy_cache()
        )
