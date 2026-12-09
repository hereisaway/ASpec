# ASpec modifications:
# Copyright 2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""Strict native assets and a block-proposal component, not a serving runtime."""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from aspec.config.draft_algorithm import draft_model_semantics, resolve_draft_algorithm
from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_native_asset(path, *, expected_config=None, weights_only=False):
    """Check bytes and effective semantics before allocating/loading a model."""
    path = Path(path)
    manifest = json.loads((path / "export_manifest.json").read_text())
    if manifest.get("storage_format") != "aspec_native":
        raise ValueError("Expected an explicit ASpec native artifact, not SGLang weights")
    for name, field in (("config.json", "config_sha256"), ("model.safetensors", "model_sha256")):
        if _sha256(path / name) != manifest.get(field):
            raise ValueError("Native artifact checksum mismatch: " + name)
    raw = json.loads((path / "config.json").read_text())
    config = AutoDraftModelConfig.from_dict(raw)
    if resolve_draft_algorithm(config.to_dict()) != manifest.get("algorithm"):
        raise ValueError("Native artifact algorithm identity mismatch")
    from aspec.config.mtp_conditioning import mtp_conditioning_semantics

    if manifest.get("mtp_conditioning") != mtp_conditioning_semantics(config.to_dict()):
        raise ValueError("Native artifact MTP conditioning semantics mismatch")
    if expected_config is not None and draft_model_semantics(config) != draft_model_semantics(expected_config):
        raise ValueError("Native artifact semantics disagree with the requested Draft")
    from aspec.config.draft_attention import resolve_draft_attention

    attention = resolve_draft_attention(config.to_dict())
    recorded_dsa = ((manifest.get("draft_structure") or {}).get("attention") or {}).get("dsa")
    if recorded_dsa != attention.get("dsa"):
        raise ValueError("Native artifact DSA policy disagrees with its model configuration")
    if expected_config is not None:
        expected_attention = resolve_draft_attention(
            expected_config if isinstance(expected_config, dict) else expected_config.to_dict()
        )
        if attention.get("dsa") is not None or expected_attention.get("dsa") is not None:
            def dsa_semantics(policy, *, phase_transition):
                dsa = policy.get("dsa")
                return (policy["layer_types"], None if dsa is None else {
                    key: value for key, value in dsa.items()
                    if key != "workspace_bytes" and not (
                        phase_transition and key == "training_stage"
                    )
                })
            if dsa_semantics(attention, phase_transition=weights_only) != dsa_semantics(
                expected_attention, phase_transition=weights_only
            ):
                raise ValueError("Native artifact DSA stage/semantics disagree with the requested Draft")
    return config, manifest


def validate_eagle4_native_state(config, state, manifest):
    from aspec.config.eagle4 import eagle4_asset_metadata

    steps = state.get("candidate_head_steps")
    if steps is None or steps.shape != () or steps.dtype != torch.long:
        raise ValueError("EAGLE4 native asset has invalid candidate step state")
    if manifest.get("eagle4") != eagle4_asset_metadata(config.to_dict(), int(steps)):
        raise ValueError("EAGLE4 native asset stage or candidate training state disagrees with manifest")


def load_native_draft(path, *, device="cpu", dtype=None):
    """Load all native weights strictly; no dropped indexer/compressor/head tensors."""
    path = Path(path)
    config, manifest = validate_native_asset(path)
    state = load_file(str(path / "model.safetensors"), device="cpu")
    if len(state) != manifest.get("tensor_count"):
        raise ValueError("Native artifact tensor count mismatch")
    checkpoint_dtype = (
        state["embed_tokens.weight"].dtype if "embed_tokens.weight" in state
        else next(iter(state.values())).dtype)
    model = AutoEagle3DraftModel.from_config(config, torch_dtype=dtype or checkpoint_dtype)
    # Establish mixed precision BEFORE load; casting FP32 compressors through
    # BF16 and back would silently destroy the checkpoint's retained precision.
    if hasattr(model, "keep_csa_projection_precision"):
        model.keep_csa_projection_precision()
    if dtype is not None:
        expected = model.state_dict()
        state = {key: value.to(expected[key].dtype) if value.is_floating_point() else value
                 for key, value in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to(device=device).eval()
    if manifest.get("algorithm") == "eagle4":
        validate_eagle4_native_state(config, model.state_dict(), manifest)
    return model


def verify_native_export(path, *, expected=None):
    """Strictly reload a native artifact and compare it with the exported values.

    ``expected`` is the state that was written; comparing the reloaded model with
    it catches loader-side casts or drops. Without it the artifact's own bytes are
    re-read, which only proves the loader is idempotent, not that it roundtripped
    the exported tensors.
    """
    path = Path(path)
    model = load_native_draft(path)
    reloaded = model.state_dict()
    if expected is None:
        expected = load_file(str(path / "model.safetensors"))
    if set(reloaded) != set(expected):
        raise ValueError("Native reload changed the exported tensor set")
    for key, value in reloaded.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
            raise ValueError(f"Native reload changed {key} shape/dtype")
        if not torch.equal(value, expected[key]):
            raise ValueError(f"Native reload changed {key} values")
    return {"method": "strict_load_and_tensor_equality", "tensors": len(reloaded)}


class BlockDraftConsumer:
    """One DSpark/DFlash block from verifier features and its frozen output head.

    The caller owns the verifier, its KV/feature cache, verification and acceptance.
    This component makes no SGLang compatibility or end-to-end speed claim.
    """

    def __init__(self, draft_model, *, block_size):
        from aspec.models.dflash import DFlashModel

        self.model = draft_model.eval()
        if getattr(draft_model.config, "mtp_conditioning", None):
            raise ValueError("MTP-conditioned assets require an MTP-aware proposal consumer")
        self.algorithm = resolve_draft_algorithm(draft_model.config.to_dict())
        if self.algorithm not in {"dspark", "dflash"}:
            raise ValueError("BlockDraftConsumer requires a DSpark or DFlash asset")
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        saved = getattr(draft_model.config, "block_size", None)
        if saved is not None and saved != block_size:
            raise ValueError("Proposal block size disagrees with the trained asset")
        self.block_size = block_size
        self.backbone = DFlashModel(draft_model, block_size=block_size, num_anchors=1,
                                   attention_backend="fa4")
        # Explicit inference component: keep the actual stage and selection, but
        # never project teacher distributions or compute training-only indexer KL.
        from aspec.models.draft.csa import CSALayer, CSALightningIndexer
        from aspec.models.draft.dsa import DSALayer, DSALightningIndexer
        from aspec.models.draft.qsa import QSAIndexer, QSALayer

        for module in draft_model.modules():
            if isinstance(module, (CSALayer, CSALightningIndexer, QSALayer, QSAIndexer,
                                   DSALayer, DSALightningIndexer)):
                module.compute_auxiliary_loss = False

    @torch.no_grad()
    def propose(self, input_ids, target_features, *, lm_head_weight):
        """IDs/features describe one known prefix, including its last anchor token."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Block proposal currently consumes one nonempty prefix")
        length = input_ids.shape[1]
        config = self.model.config
        width = config.target_hidden_size * config.num_target_layers
        if target_features.shape != (1, length, width):
            raise ValueError("Target features must match the asset's ordered layers and prefix")
        if lm_head_weight.shape != (config.vocab_size, config.hidden_size):
            raise ValueError("Frozen Target output head shape does not match the Draft")
        if input_ids.device != target_features.device or input_ids.device != lm_head_weight.device:
            raise ValueError("Proposal IDs, features and output head must share a device")
        if length + self.block_size - 1 > config.max_position_embeddings:
            raise ValueError("Proposal exceeds the artifact's supported position range")
        # Pad only cheap token IDs for the training wrapper's anchor bounds.
        # Future context features are neither constructed nor copied.
        anchor = torch.tensor([[length - 1]], device=input_ids.device)
        hidden = self.backbone._draft_backbone(
            F.pad(input_ids, (0, self.block_size)), target_features,
            torch.ones((1, length + self.block_size), device=input_ids.device),
            packed_context_positions=torch.arange(length, device=input_ids.device)[None],
            injected_anchors=anchor, injected_keep_mask=torch.ones_like(anchor, dtype=torch.bool),
        )[0][0]
        if self.algorithm == "dflash":
            return {"token_ids": F.linear(hidden[1:], lm_head_weight).argmax(-1)[None],
                    "algorithm": self.algorithm}
        logits = F.linear(hidden, lm_head_weight)
        previous = input_ids[:, -1]
        tokens, confidence = [], []
        markov = self.model.markov_head
        for position in range(self.block_size):
            row = logits[position:position + 1]
            if markov is not None:
                row = row + markov.compute_step_bias(previous)
            head = self.model.confidence_head
            if head is not None:
                features = hidden[position:position + 1]
                if self.model.confidence_head_with_markov:
                    features = torch.cat((features, markov.get_prev_embeddings(previous).to(features.dtype)), -1)
                confidence.append(head(features))
            previous = row.argmax(-1)
            tokens.append(previous)
        result = {"token_ids": torch.stack(tokens, dim=1), "algorithm": self.algorithm}
        if confidence:
            result["draft_confidence_logits"] = torch.stack(confidence, dim=1)
        return result


class DominoConsumer:
    """One Domino block from verifier features and its frozen output head.

    The backbone stays block-parallel. Only the suffix is rolled out
    sequentially through the GRU-conditioned correction head, matching the
    published Domino inference path. The caller owns verification/acceptance.
    """

    def __init__(self, draft_model, *, block_size):
        from aspec.models.dflash import DFlashModel

        self.model = draft_model.eval()
        self.algorithm = resolve_draft_algorithm(draft_model.config.to_dict())
        if self.algorithm != "domino":
            raise ValueError("DominoConsumer requires a Domino asset")
        self.config = draft_model.config
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        if self.config.block_size != block_size:
            raise ValueError("Proposal block size disagrees with the trained asset")
        self.block_size = block_size
        self.shift_label = bool(self.config.shift_label)
        self.suffix_start = int(self.config.pure_draft_prefix_len)
        if self.shift_label:
            self.k_draft = block_size
        else:
            self.k_draft = block_size - 1
        if not 0 <= self.suffix_start < self.k_draft:
            raise ValueError("Domino prefix leaves no corrected position in the block")
        backend = "fa4" if next(draft_model.parameters()).device.type == "cuda" else "sdpa"
        self.backbone = DFlashModel(draft_model, block_size=block_size, num_anchors=1,
                                   attention_backend=backend)
        # Match Domino training on CPU: hide context rows at/after the anchor and
        # other blocks with the same dense block mask instead of plain SDPA.
        self.backbone._materialize_cpu_block_mask = True

    @torch.no_grad()
    def propose(self, input_ids, target_features, *, lm_head_weight):
        """IDs/features describe one known prefix, including its last anchor token."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Block proposal currently consumes one nonempty prefix")
        length = input_ids.shape[1]
        config = self.model.config
        width = config.target_hidden_size * config.num_target_layers
        if target_features.shape != (1, length, width):
            raise ValueError("Target features must match the asset's ordered layers and prefix")
        if lm_head_weight.shape != (config.vocab_size, config.hidden_size):
            raise ValueError("Frozen Target output head shape does not match the Draft")
        if input_ids.device != target_features.device or input_ids.device != lm_head_weight.device:
            raise ValueError("Proposal IDs, features and output head must share a device")
        if length + self.block_size - 1 > config.max_position_embeddings:
            raise ValueError("Proposal exceeds the artifact's supported position range")

        anchor = torch.tensor([[length - 1]], device=input_ids.device)
        padded = F.pad(input_ids, (0, self.block_size), value=config.mask_token_id)
        mask = torch.ones((1, length + self.block_size), device=input_ids.device)
        if self.backbone.attention_backend == "fa4":
            features = target_features
            packed_positions = torch.arange(length, device=input_ids.device)[None]
        else:
            # The non-direct-CP context path expects one feature row per context
            # token. Anchor visibility excludes these padded future rows.
            features = F.pad(target_features, (0, 0, 0, self.block_size))
            packed_positions = None
        hidden = self.backbone._draft_backbone(
            padded, features, mask,
            packed_context_positions=packed_positions,
            injected_anchors=anchor, injected_keep_mask=torch.ones_like(anchor, dtype=torch.bool),
        )[0][0].unsqueeze(0)
        if not self.shift_label:
            hidden = hidden[:, 1:, :]
        base_logits = F.linear(hidden, lm_head_weight)

        prefix_ids = base_logits[:, : self.suffix_start].argmax(-1)
        realized = torch.cat((input_ids[:, -1:], prefix_ids), dim=1)
        prefix_embeds = self.model.embed_tokens(realized).to(self.model.prefix_gru.weight_ih_l0.dtype)
        _, gru_hidden = self.model.prefix_gru(prefix_embeds)

        tokens = [prefix_ids]
        for position in range(self.suffix_start, self.k_draft):
            z = hidden[:, position : position + 1, :]
            state = gru_hidden.transpose(0, 1)
            bias = self.model.embed_proj(torch.cat((z, state), dim=-1))
            current = (base_logits[:, position : position + 1, :] + bias).argmax(-1)
            tokens.append(current)
            if position + 1 < self.k_draft:
                new_embed = self.model.embed_tokens(current).to(
                    self.model.prefix_gru.weight_ih_l0.dtype
                )
                _, gru_hidden = self.model.prefix_gru(new_embed, gru_hidden)
        return {"token_ids": torch.cat(tokens, dim=1), "algorithm": "domino"}


class JetSpecConsumer:
    """One JetSpec block from verifier features and its frozen output head.

    JetSpec keeps the DFlash block head but uses causal intra-block attention.
    The caller owns the verifier, its KV/feature cache, verification and
    acceptance; this component makes no serving or end-to-end speed claim.
    """

    def __init__(self, draft_model, *, block_size):
        from aspec.models.jetspec import JetSpecModel

        self.model = draft_model.eval()
        self.algorithm = resolve_draft_algorithm(draft_model.config.to_dict())
        if self.algorithm != "jetspec":
            raise ValueError("JetSpecConsumer requires a JetSpec asset")
        self.config = draft_model.config
        if bool(getattr(self.config, "is_causal", False)) is not True:
            raise ValueError("JetSpecConsumer requires causal intra-block attention")
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        if self.config.block_size != block_size:
            raise ValueError("Proposal block size disagrees with the trained asset")
        self.block_size = block_size
        backend = "flex_attention" if next(draft_model.parameters()).device.type == "cuda" else "sdpa"
        self.backbone = JetSpecModel(
            draft_model,
            block_size=block_size,
            num_anchors=1,
            attention_backend=backend,
            ce_loss_alpha=0.0,
            l1_loss_alpha=0.0,
        )
        # Match JetSpec training on CPU: hide context rows at/after the anchor
        # and other blocks with the same dense causal block mask.
        self.backbone._materialize_cpu_block_mask = True

    @torch.no_grad()
    def propose(self, input_ids, target_features, *, lm_head_weight):
        """IDs/features describe one known prefix, including its last anchor token."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Block proposal currently consumes one nonempty prefix")
        length = input_ids.shape[1]
        config = self.model.config
        width = config.target_hidden_size * config.num_target_layers
        if (target_features.ndim != 3 or target_features.shape[0] != 1
                or target_features.shape[2] != width
                or target_features.shape[1] not in {length, length - 1}):
            raise ValueError(
                "Target features must match the asset's ordered layers and prefix"
            )
        if target_features.shape[1] == length - 1:
            # The verifier has sampled the anchor but not exposed its hidden
            # state yet. The causal block mask hides that row anyway.
            target_features = F.pad(target_features, (0, 0, 0, 1))
        if lm_head_weight.shape != (config.vocab_size, config.hidden_size):
            raise ValueError("Frozen Target output head shape does not match the Draft")
        if input_ids.device != target_features.device or input_ids.device != lm_head_weight.device:
            raise ValueError("Proposal IDs, features and output head must share a device")
        if length + self.block_size - 1 > config.max_position_embeddings:
            raise ValueError("Proposal exceeds the artifact's supported position range")

        anchor = torch.tensor([[length - 1]], device=input_ids.device)
        padded = F.pad(input_ids, (0, self.block_size), value=config.mask_token_id)
        mask = torch.ones((1, padded.shape[1]), device=input_ids.device)
        if self.backbone.attention_backend == "fa4":
            features = target_features
            packed_positions = torch.arange(length, device=input_ids.device)[None]
        else:
            # The non-direct-CP context path expects one feature row per context
            # token. The block mask excludes padded future rows at/after the anchor.
            features = F.pad(target_features, (0, 0, 0, self.block_size))
            packed_positions = None
        hidden = self.backbone._draft_backbone(
            padded, features, mask,
            packed_context_positions=packed_positions,
            injected_anchors=anchor, injected_keep_mask=torch.ones_like(anchor, dtype=torch.bool),
        )[0][0].unsqueeze(0)
        token_ids = F.linear(hidden[:, 1:, :], lm_head_weight).argmax(-1)
        return {"token_ids": token_ids, "algorithm": "jetspec"}


class DSpineConsumer:
    """One DSpine block from verifier features and the frozen Target head.

    The backbone runs block-parallel with a causal block mask, then the draft's
    own top-k shortlist is rescored with the exact last-write refinement. The
    caller owns verification/acceptance; no Target teacher distribution is used.
    """

    def __init__(self, draft_model, *, block_size):
        self.model = draft_model.eval()
        self.algorithm = resolve_draft_algorithm(draft_model.config.to_dict())
        if self.algorithm != "dspine":
            raise ValueError("DSpineConsumer requires a DSpine asset")
        self.config = draft_model.config
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size must be an integer >= 2")
        if self.config.block_size != block_size:
            raise ValueError("Proposal block size disagrees with the trained asset")
        if getattr(self.config, "is_causal", None) is not True:
            raise ValueError("DSpineConsumer requires a causal DSpine asset")
        if not bool(draft_model.transfer_ready):
            raise ValueError("DSpine asset has an uninitialized transfer space")
        self.block_size = block_size
        self.top_k = int(draft_model.dspine_config.top_k)

    @torch.no_grad()
    def propose(self, input_ids, target_features, *, lm_head_weight):
        """IDs/features describe one known prefix, including its last anchor token.

        Returns ``(block_size - 1)`` refined proposal tokens for the block after
        the prefix, mirroring the training path's anchor + proposal layout.
        """
        from aspec.models.dflash import _create_dflash_dense_mask

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("DSpine proposal consumes one nonempty prefix")
        length = input_ids.shape[1]
        config = self.config
        width = config.target_hidden_size * config.num_target_layers
        if target_features.shape != (1, length, width):
            raise ValueError("Target features must match the asset's ordered layers and prefix")
        if lm_head_weight.shape != (config.vocab_size, config.hidden_size):
            raise ValueError("Frozen Target output head shape does not match the Draft")
        if input_ids.device != target_features.device or input_ids.device != lm_head_weight.device:
            raise ValueError("Proposal IDs, features and output head must share a device")
        # Draft positions span anchor..anchor+block_size-1 == length-1..length+bs-2.
        # The last position is length+block_size-2, which must stay within range.
        if length + self.block_size - 1 > config.max_position_embeddings:
            raise ValueError("Proposal exceeds the artifact's supported position range")

        model = self.model
        bs = self.block_size
        device = input_ids.device
        anchor = torch.tensor([[length - 1]], device=device, dtype=torch.long)
        keep = torch.ones_like(anchor, dtype=torch.bool)

        # Labels seed the backbone's noise embedding: only the anchor token is
        # known; proposal positions are MASK because their tokens are predicted.
        labels = torch.full((1, 1, bs), config.mask_token_id, dtype=torch.long, device=device)
        labels[0, 0, 0] = input_ids[0, -1]

        noise_ids = torch.full((1, bs), config.mask_token_id, dtype=torch.long, device=device)
        noise_ids[0, 0] = input_ids[0, -1]
        noise = model.embed_tokens(noise_ids)

        context_feature = model.extract_context_feature(target_features)
        offsets = torch.arange(bs, device=device).view(1, 1, -1)
        draft_pos = (anchor.unsqueeze(-1) + offsets).view(1, bs)
        context_pos = torch.arange(length, device=device).unsqueeze(0)
        dense_mask = _create_dflash_dense_mask(
            anchor, keep, length, bs, is_causal=True,
        )
        output = model(
            context_feature=context_feature,
            draft_position_ids=draft_pos,
            context_position_ids=context_pos,
            draft_attention_mask=dense_mask,
            noise_embedding=noise,
            block_token_ids=labels,
        )
        hidden = output.hidden_states  # (1, 1, bs, D)
        pre_injection = output.pre_injection[..., 1:, :]  # (1, 1, bs-1, D)
        draft_logits = F.linear(hidden[..., 1:, :], lm_head_weight)
        candidates = torch.topk(draft_logits, self.top_k, dim=-1).indices
        candidate_embeds = F.embedding(candidates, lm_head_weight)

        # Refinement uses the token chosen at the previous position as the
        # predecessor, matching training. The shortlist comes from the single
        # block-parallel pass; only the refinement/rescoring is sequential.
        predecessor = input_ids[0, -1].reshape(1, 1)
        tokens = []
        for position in range(self.block_size - 1):
            row_hidden = pre_injection[:, :, position : position + 1, :]
            refined = model.refine(row_hidden, predecessor)
            scores = torch.einsum(
                "...h,...kh->...k", refined, candidate_embeds[:, :, position : position + 1]
            ).float()
            current = candidates[:, :, position : position + 1].gather(
                dim=-1, index=scores.argmax(-1, keepdim=True)
            )
            tokens.append(current.reshape(1, -1))
            predecessor = current.reshape(1, 1)
        return {"token_ids": torch.cat(tokens, dim=1), "algorithm": "dspine"}


class MLAEagleConsumer:
    """Greedy recurrent MLA proposals with an owner-local materialized KV cache.

    Features at t align with next_input_ids at t+1, as in EAGLE3 training.
    The last next_input_id is already sampled/accepted by the verifier.
    """

    def __init__(self, draft_model):
        if draft_model.config.architectures != ["Eagle3DeepseekV2ForCausalLM"]:
            raise ValueError("MLAEagleConsumer requires the retained DeepSeek MLA EAGLE asset")
        self.model = draft_model.eval()

    @torch.no_grad()
    def propose(self, next_input_ids, target_features, *, num_tokens=3):
        model, layer = self.model, self.model.midlayer
        attention = layer.self_attn
        if next_input_ids.ndim != 2 or next_input_ids.shape[0] != 1 or next_input_ids.shape[1] == 0:
            raise ValueError("MLA EAGLE proposal requires one aligned nonempty prefix")
        length = next_input_ids.shape[1]
        if target_features.shape != (1, length, model.fc.in_features):
            raise ValueError("MLA EAGLE features must match the asset's ordered layers")
        if type(num_tokens) is not int or num_tokens < 1 or length + num_tokens - 1 > model.config.max_position_embeddings:
            raise ValueError("Invalid MLA EAGLE proposal length")
        if next_input_ids.device != target_features.device:
            raise ValueError("MLA EAGLE IDs and features must share a device")
        if model.vocab_size != model.target_vocab_size:
            from aspec.models.vocab import validate_vocab_mapping

            validate_vocab_mapping(model.d2t, model.t2d, model.vocab_size, model.target_vocab_size)
        hidden = model.project_hidden_states(target_features)
        embeddings = model.embed_input_ids(next_input_ids)
        keys = values = None
        tokens, logits_out = [], []
        for depth in range(num_tokens):
            combined = torch.cat((layer.input_layernorm(embeddings), layer.hidden_norm(hidden)), -1)
            query, nope, rope, value = attention._project_qkv(combined)
            start = 0 if depth == 0 else length + depth - 1
            positions = torch.arange(start, start + combined.shape[1], device=combined.device)[None]
            query, key = attention._apply_rope_and_assemble(
                query, nope, rope, positions, 0, rotary_length=length + depth,
            )
            if keys is None:
                keys = key.new_empty(1, key.shape[1], length + num_tokens - 1, key.shape[-1])
                values = value.new_empty(1, value.shape[1], length + num_tokens - 1, value.shape[-1])
            end = start + key.shape[2]
            keys[:, :, start:end].copy_(key)
            values[:, :, start:end].copy_(value)
            # Only the last query is needed. No context-by-context attention
            # matrix or repeated full-prefix decoder/MLP execution.
            attended = F.scaled_dot_product_attention(
                query[:, :, -1:], keys[:, :, :end], values[:, :, :end], dropout_p=0.0,
                is_causal=False, scale=attention.softmax_scale,
            ).transpose(1, 2).flatten(2)
            output = hidden[:, -1:] + attention.o_proj(attended)
            output = output + layer.mlp(layer.post_attention_layernorm(output))
            logits = model.compute_logits(output)[:, 0]
            row = logits.argmax(-1)
            if model.vocab_size != model.target_vocab_size:
                row = row + model.d2t[row]
            tokens.append(row)
            logits_out.append(logits)
            hidden = model.norm(output) if model.norm_output else output
            embeddings = model.embed_input_ids(row[:, None])
        return {"token_ids": torch.stack(tokens, 1), "logits": torch.stack(logits_out, 1),
                "algorithm": "eagle3"}
