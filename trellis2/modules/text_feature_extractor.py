from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, T5EncoderModel
import numpy as np
from PIL import Image

from .utils import str_to_dtype


class T5FeatureExtractor(nn.Module):
    """
    Feature extractor for T5/FLAN-T5 encoder models, with optional LoRA adapters.
    Used for extracting text embeddings that can be fused with image conditioning
    in the TRELLIS.2 texturing pipeline.

    Unlike CLIP-based text encoders (which use no_grad), this one maintains
    gradients for LoRA adapters while keeping base weights frozen.

    Args:
        model_name: HuggingFace model name (e.g. 'google/flan-t5-base' or 'google/flan-t5-xl').
        max_length: Maximum token length for truncation/padding.
        dtype: Dtype string for the base model weights ('bfloat16', 'float16', 'float32').
        lora: Optional dict with LoRA config keys: 'r', 'alpha', 'target_modules' ['q','k','v','o'],
              'dropout' (def 0.0).
    """
    def __init__(
        self,
        model_name: str,
        max_length: int = 77,
        dtype: str = 'bfloat16',
        lora: Optional[dict] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.lora = lora
        self.dtype_str = dtype
        self._dtype = str_to_dtype(dtype)

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = T5EncoderModel.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
        )

        # Freeze all base parameters
        for name, p in self.model.named_parameters():
            p.requires_grad_(False)

        # Inject LoRA adapters if requested
        if lora is not None:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError:
                raise ImportError(
                    "peft library not found. Install with: pip install peft>=0.10.0"
                )
            r = lora.get('r', 8)
            alpha = lora.get('alpha', r * 2)
            target_modules = lora.get('target_modules', ['q', 'k', 'v', 'o'])
            dropout = lora.get('dropout', 0.0)
            lora_cfg = LoraConfig(
                r=r,
                lora_alpha=alpha,
                target_modules=target_modules,
                lora_dropout=dropout,
                bias='none',
                task_type='FEATURE_EXTRACTION',
            )
            self.model = get_peft_model(self.model, lora_cfg)

        self.hidden_size = self.model.config.d_model
        self.eval()

    def to(self, *args, **kwargs):
        self.model.to(*args, **kwargs)
        return self

    def cuda(self):
        self.model.cuda()
        return self

    def cpu(self):
        self.model.cpu()
        return self

    def forward(self, text: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a list of text strings.

        Args:
            text: list of strings, one per batch element.

        Returns:
            (embeddings, attention_mask) where
            - embeddings: (B, L, hidden_size)
            - attention_mask: (B, L) with 1 for real tokens, 0 for pad.
        """
        assert isinstance(text, list) and isinstance(text[0], str), \
            "Expected list[str] for text input"
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        input_ids = enc['input_ids'].to(next(self.model.parameters()).device)
        attn_mask = enc['attention_mask'].to(next(self.model.parameters()).device)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
        ).last_hidden_state
        return out, attn_mask
