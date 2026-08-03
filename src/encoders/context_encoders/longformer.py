from transformers import LongformerConfig, LongformerModel, LongformerTokenizer
from src.encoders.base import ContextEncoder
import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Union, List


class Longformer(ContextEncoder):
    # Off-Gadi revival (repro/jepa-mlm-probe): resolve the config/vocab source
    # from the model_id passed by the builder, falling back to the HF Hub name.
    # LONGFORMER_MODEL_ID env var can point at a local snapshot if offline.
    # Random init (load_pretrained=False) is preserved unchanged.
    DEFAULT_LONGFORMER_ID = "allenai/longformer-base-4096"

    def __init__(
        self,
        model_id: str | None = None,
        config: dict | None = None,
        load_pretrained: bool = False,
        **kwargs,
    ):
        """
        Load Longformer config/vocab from a HF identifier or local snapshot.

        Args:
            model_id: HF Hub id or local path for the Longformer config/vocab.
            config: Optional config overrides
            load_pretrained: If True, load pretrained weights. If False, initialize with random weights.
        """
        super().__init__()
        source = (
            os.environ.get("LONGFORMER_MODEL_ID")
            or model_id
            or self.DEFAULT_LONGFORMER_ID
        )
        # Only force offline loading when pointed at an on-disk snapshot.
        local_only = Path(source).exists()

        # Always load tokenizer from pretrained (you need the vocabulary)
        self._tokenizer = LongformerTokenizer.from_pretrained(
            source, local_files_only=local_only
        )

        # Load config
        base_config = LongformerConfig.from_pretrained(
            source, local_files_only=local_only
        )
        
        # Apply config overrides if provided
        if config:
            for k, v in config.items():
                if hasattr(base_config, k):
                    setattr(base_config, k, v)

        # Initialize model with or without pretrained weights
        if load_pretrained:
            # Load pretrained weights
            self.model = LongformerModel.from_pretrained(
                source,
                config=base_config,
                local_files_only=local_only
            )
            print("✓ Loaded Longformer with PRETRAINED weights")
        else:
            # Initialize with RANDOM weights
            self.model = LongformerModel(base_config)
            print(f"✓ Initialized Longformer with RANDOM weights: {self.model.num_parameters():,} parameters")


    @property
    def tokenizer(self):
        return self._tokenizer

    def get_input_embeddings(self) -> nn.Module:
        """Return the input embedding layer for patching."""
        return self.model.embeddings.word_embeddings

    def get_embeddings(self, input_data: Union[str, List[str], torch.Tensor]) -> torch.Tensor:
        """Get word embeddings from text or token IDs."""
        device = next(self.model.parameters()).device

        token_ids: torch.Tensor
        if isinstance(input_data, list) and all(isinstance(x, str) for x in input_data):
            token_ids = torch.tensor(
                [self.tokenizer.convert_tokens_to_ids(input_data)], device=device)
        elif isinstance(input_data, str):
            encoded = self.tokenizer.encode(input_data, return_tensors="pt")
            token_ids = encoded.to(device)
        else:
            # Already a tensor or convertible to tensor
            if isinstance(input_data, torch.Tensor):
                token_ids = input_data.to(device)
            else:
                token_ids = torch.tensor(input_data, device=device)

        return self.model.embeddings.word_embeddings(token_ids)

    def forward(self, 
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Encode text inputs and return representations."""
        return self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask
        )
