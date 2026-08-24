import torch
import torch.nn as nn
from transformers.models.bert.modeling_bert import BertConfig, BertEncoder  # type: ignore


class PerPositionPredictor(nn.Module):
    """
    I-JEPA-style predictor: a distinct prediction per target patch position.

    Each target slot receives a learnable mask-token embedding plus a learned
    positional embedding; a small Transformer runs over the full patch
    sequence (context representations at visible positions, mask queries at
    target positions, both position-tagged), and the outputs at the target
    positions are the predictions. Replaces SimplePredictor, whose single
    pooled prediction shared across every target slot has the targets' mean
    as its MSE optimum (thesis ch5, Analysis of Failure).

    Drop-in replacement: the forward signature and the output packing match
    SimplePredictor and extract_target_representations exactly.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_attention_heads: int = 2,
        num_hidden_layers: int = 2,
        max_positions: int = 4096,
    ) -> None:
        super().__init__()  # type: ignore
        config = BertConfig(
            hidden_size=hidden_dim,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            intermediate_size=hidden_dim * 4,
            attn_implementation="eager",
        )
        # Raw BertConfig skips from_pretrained's attn-implementation
        # resolution on some transformers versions, leaving
        # _attn_implementation None -> KeyError in BertSelfAttention.
        config._attn_implementation = "eager"
        self.encoder = BertEncoder(config)
        self.mask_token = nn.Parameter(torch.zeros(hidden_dim))
        self.position_embeddings = nn.Embedding(max_positions, hidden_dim)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, std=0.02)

    def forward(
        self,
        context_repr: torch.Tensor,
        target_mask: torch.Tensor,
        context_mask: torch.Tensor,
        num_targets: int,
    ) -> torch.Tensor:
        """
        Args:
            context_repr: [B, L, D] - context representations, zeroed at
                non-context positions by the caller.
            target_mask: [B, L] - 1 where a prediction is required.
            context_mask: [B, L] - 1 for valid context positions.
            num_targets: Pre-computed global max targets across all ranks.

        Returns:
            predictions: [B, num_targets, D] with gradients. Row i of sample
            b is the prediction for b's i-th target position in ascending
            index order; rows past the sample's actual target count are
            zeros, matching the padding of extract_target_representations
            (so padded slots contribute zero loss against zero targets).
        """
        B, L, D = context_repr.shape
        device = context_repr.device
        dtype = context_repr.dtype

        if num_targets == 0:
            # Empty tensor with computation graph, as SimplePredictor returns
            empty = (self.mask_token.to(dtype)).view(1, 1, D).expand(B, 1, D)
            return empty[:, :0, :]

        tmask = (target_mask >= 0.5).to(dtype)  # [B, L]

        positions = torch.arange(L, device=device)
        pos = self.position_embeddings(positions).to(dtype).unsqueeze(0)  # [1, L, D]

        # Mask queries at target slots, context representations elsewhere,
        # every position tagged with where it sits.
        hidden = context_repr + tmask.unsqueeze(-1) * self.mask_token.to(dtype) + pos

        # Attend over context and target positions; padding stays invisible.
        valid = ((context_mask >= 0.5) | (target_mask >= 0.5)).to(dtype)  # [B, L]
        extended_attention_mask = (1.0 - valid[:, None, None, :]) * -10000.0

        encoded = self.encoder(
            hidden_states=hidden,
            attention_mask=extended_attention_mask,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state  # [B, L, D]

        predictions = torch.zeros(B, num_targets, D, device=device, dtype=dtype)
        for i in range(B):
            target_indices = torch.where(target_mask[i] >= 0.5)[0]
            n = min(int(len(target_indices)), num_targets)
            if n > 0:
                predictions[i, :n] = encoded[i, target_indices[:n]]

        return predictions
