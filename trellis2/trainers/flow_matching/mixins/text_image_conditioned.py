"""
TextImageConditionedMixin - Combines image + text conditioning for texture flow model training.

This mixin fuses DINO image features with T5 text features and injects them into the
flow-matching denoiser. It supports:
  - Per-sample text dropout (p_drop_text)
  - 4-state classifier-free guidance drop policy
  - Optional GatedLoRA on flow model cross-attention
  - Bit-exact image-only backward compatibility when text is dropped
"""
from typing import *
import os
import numpy as np
import torch
import torch.nn as nn

from ....modules.text_feature_extractor import T5FeatureExtractor
from ....modules.conditioning_fusion import (
    TextProjector,
    fuse_image_text_context,
    GatedLoRALinear,
    inject_cross_attn_lora,
    set_has_text_flag,
)
from .image_conditioned import DinoV2FeatureExtractor, DinoV3FeatureExtractor
from .classifier_free_guidance import ClassifierFreeGuidanceMixin


class TextImageConditionedMixin(ClassifierFreeGuidanceMixin):
    """
    Mixin that combines image and text conditioning for flow-matching training.

    The mixin manages:
      - A frozen image feature extractor (DINOv2 or DINOv3).
      - A T5 text encoder with optional LoRA adapters (keeps base frozen, trains LoRA).
      - A TextProjector that aligns text features into the image condition space.
      - Optional GatedLoRA injected into the denoiser cross-attention layers.

    During training, it performs a 4-state CFG drop:
      50% full (image + text)
      30% image + null text
      10% null image + text
      10% null image + null text

    When a sample has no text (or text is dropped), has_text=0 is propagated
    to every GatedLoRALinear wrapper so the output is numerically identical to
    the original image-only pipeline.
    """

    def __init__(
        self,
        *args,
        image_cond_model: dict,
        text_cond_model: dict,
        text_projector: dict,
        p_drop_text: float = 0.1,
        flow_lora: Optional[dict] = None,
        p_uncond: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, p_uncond=p_uncond, **kwargs)

        # Store configs
        self.image_cond_model_config = image_cond_model
        self.text_cond_model_config = text_cond_model
        self.text_projector_config = text_projector
        self.p_drop_text = p_drop_text
        self.flow_lora_config = flow_lora
        self._cfg_p_uncond = p_uncond

        # Lazy init placeholders
        self.image_cond_model = None
        self.text_cond_model = None
        self.text_projector = None
        self.flow_lora_params: List[nn.Parameter] = []
        self._text_null_emb: Optional[torch.Tensor] = None
        self._text_null_mask: Optional[torch.Tensor] = None
        self._image_null_emb: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    #  Lazy initialisation helpers
    # ------------------------------------------------------------------
    def _init_image_cond_model(self):
        if self.image_cond_model is not None:
            return
        cls = globals().get(self.image_cond_model_config["name"])
        if cls is None:
            cls = {
                "DinoV2FeatureExtractor": DinoV2FeatureExtractor,
                "DinoV3FeatureExtractor": DinoV3FeatureExtractor,
            }.get(self.image_cond_model_config["name"])
        self.image_cond_model = cls(**self.image_cond_model_config.get("args", {}))
        self.image_cond_model.cuda()
        self.image_cond_model.eval()
        for p in self.image_cond_model.parameters():
            p.requires_grad_(False)

    def _init_text_cond_model(self):
        if self.text_cond_model is not None:
            return
        self.text_cond_model = T5FeatureExtractor(**self.text_cond_model_config)
        self.text_cond_model.cuda()
        self.text_cond_model.eval()
        for p in self.text_cond_model.parameters():
            p.requires_grad_(False)

    def _init_text_projector(self):
        if self.text_projector is not None:
            return
        cfg = self.text_projector_config.copy()
        d_img = self._image_feature_dim()
        self.text_projector = TextProjector(
            in_dim=self.text_cond_model.hidden_size,
            out_dim=d_img,
            hidden_dim=cfg.pop("hidden_dim", None),
            init_gate=cfg.pop("init_gate", 0.0),
        )
        self.text_projector.cuda()

    def _image_feature_dim(self) -> int:
        if self.image_cond_model is None:
            self._init_image_cond_model()
        # Try to infer from a dummy forward pass
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 518, 518, device="cuda", dtype=torch.float32)
                feat = self.image_cond_model(dummy)
                return feat.shape[-1]
        except Exception:
            pass
        return self.text_projector_config.get("out_dim", 1024)

    # ------------------------------------------------------------------
    #  Override BasicTrainer  init_models_and_more
    # ------------------------------------------------------------------
    def init_models_and_more(self, **kwargs):
        """
        Freeze the pretrained denoiser, inject optional flow LoRAs,
        lazily init conditioning sub-models, and then call the parent
        so that only the trainable parameters are picked up for
        optimisation/EMA/checkpointing.
        """
        # 1) Freeze the base denoiser (1.3B) – no gradients should flow through it
        denoiser = self.models["denoiser"]
        for p in denoiser.parameters():
            p.requires_grad_(False)

        # 2) Inject optional GatedLoRA into cross-attn (Strategy C)
        if self.flow_lora_config is not None and self.flow_lora_config.get("enabled", False):
            self.flow_lora_params = inject_cross_attn_lora(
                denoiser,
                r=self.flow_lora_config.get("r", 8),
                alpha=self.flow_lora_config.get("alpha", 8.0),
                targets=tuple(self.flow_lora_config.get("targets", ["to_kv"])),
            )
            for p in self.flow_lora_params:
                p.requires_grad_(True)

        # 3) Lazily init conditioning sub-models (so they have requires_grad correctly)
        self._init_image_cond_model()
        self._init_text_cond_model()
        self._init_text_projector()

        # 4) Register text encoder as a model so that its LoRA adapters
        #    appear in state_dict() and are boxed by DDP / EMA / checkpoints.
        if "text_encoder" not in self.models:
            self.models["text_encoder"] = self.text_cond_model.model

        # 5) Register text_projector similarly
        if "text_projector" not in self.models:
            self.models["text_projector"] = self.text_projector

        # 6) Now let BasicTrainer build master_params, optimiser, DDP, EMA, etc.
        # It only collects parameters with requires_grad=True, so the frozen
        # denoiser + frozen T5 base are excluded; only LoRAs + projector
        # show up in the optimiser.
        super().init_models_and_more(**kwargs)

    # ------------------------------------------------------------------
    #  Encode helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_image(self, image: Union[torch.Tensor, List]) -> torch.Tensor:
        if self.image_cond_model is None:
            self._init_image_cond_model()
        return self.image_cond_model(image)

    def encode_text(self, text: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.text_cond_model is None:
            self._init_text_cond_model()
        out, mask = self.text_cond_model(text)
        return out, mask

    @torch.no_grad()
    def _build_null_embeddings(self, device: torch.device):
        if self._text_null_emb is None:
            t_emb, t_mask = self.text_cond_model([""])
            self._text_null_emb = t_emb.to(device)
            self._text_null_mask = t_mask.to(device)
        if self._image_null_emb is None:
            dummy = torch.zeros(
                1, 3, 518, 518, device=device, dtype=torch.float32
            )
            self._image_null_emb = self.encode_image(dummy)

    # ------------------------------------------------------------------
    #  get_cond : four-state CFG drop + image/text fusion
    # ------------------------------------------------------------------
    def get_cond(self, cond, **kwargs):
        """
        Build conditioning tokens for the denoiser.
        Supports cond being either:
          - a dict with keys "image" and "text"
          - a plain tensor (legacy image-only path)
        """
        # Resolve image and text inputs
        if isinstance(cond, dict):
            image_input = cond.get("image", cond.get("cond"))
            text_input = cond.get("text", None)
        else:
            image_input = cond
            text_input = None

        # Lazy init all sub-models
        if self.image_cond_model is None:
            self._init_image_cond_model()
        if self.text_cond_model is None:
            self._init_text_cond_model()
        if self.text_projector is None:
            self._init_text_projector()

        batch_size = image_input.shape[0] if hasattr(image_input, "shape") else len(image_input)
        device = next(self.models["denoiser"].parameters()).device
        self._build_null_embeddings(device)

        # ----- encode image (no grad) -----
        with torch.no_grad():
            img_tokens = self.encode_image(image_input)
            img_tokens = img_tokens.to(device)

        # ----- encode text (with grad via T5 LoRA) -----
        if text_input is not None:
            if isinstance(text_input, str):
                text_input = [text_input]
            if not isinstance(text_input, list):
                text_input = list(text_input)
            txt_tokens, txt_mask = self.encode_text(text_input)
            txt_tokens = txt_tokens.to(device)
            txt_mask = txt_mask.to(device)
            # Project text into image feature space
            txt_tokens = self.text_projector(txt_tokens)
        else:
            txt_tokens = self._text_null_emb.repeat(batch_size, 1, 1).to(device)
            txt_mask = self._text_null_mask.repeat(batch_size, 1).to(device)

        # ----- per-sample text dropout (p_drop_text) -----
        if self.p_drop_text > 0 and text_input is not None:
            text_drop_mask = torch.rand(batch_size, device=device) < self.p_drop_text
            txt_tokens = torch.where(
                text_drop_mask.view(batch_size, 1, 1),
                self._text_null_emb.repeat(batch_size, 1, 1).to(device),
                txt_tokens,
            )
            txt_mask = torch.where(
                text_drop_mask.view(batch_size, 1),
                self._text_null_mask.repeat(batch_size, 1).to(device),
                txt_mask,
            )

        # ----- 4-state CFG drop -----
        has_text_flags = torch.ones(batch_size, dtype=torch.bool, device=device)
        if self._cfg_p_uncond > 0:
            rand = torch.rand(batch_size, device=device)
            # Cumulative thresholds:
            #   0.00 - 0.50  => full (img + txt)
            #   0.50 - 0.80  => img + null-txt
            #   0.80 - 0.90  => null-img + txt
            #   0.90 - 1.00  => null-img + null-txt
            m_img_null = (rand >= 0.80)
            m_txt_null = ((rand >= 0.50) & (rand < 0.80)) | (rand >= 0.90)

            img_null_emb = self._image_null_emb.repeat(batch_size, 1, 1)
            txt_null_emb = self._text_null_emb.repeat(batch_size, 1, 1)
            txt_null_mask = self._text_null_mask.repeat(batch_size, 1)

            img_tokens = torch.where(
                m_img_null.view(batch_size, 1, 1), img_null_emb, img_tokens
            )
            txt_tokens = torch.where(
                m_txt_null.view(batch_size, 1, 1), txt_null_emb, txt_tokens
            )
            txt_mask = torch.where(
                m_txt_null.view(batch_size, 1), txt_null_mask, txt_mask
            )

            # has_text = 0 for any sample where text was dropped
            has_text_flags = ~m_txt_null

        # ----- set has_text flag for flow cross-attn LoRAs -----
        set_has_text_flag(self.models["denoiser"], has_text_flags)

        # ----- fuse image + text tokens -----
        cond_tokens = fuse_image_text_context(img_tokens, txt_tokens, txt_mask)

        # Provide negative condition for CFG inference
        kwargs["neg_cond"] = self._image_null_emb.repeat(batch_size, 1, 1).to(device)

        return super().get_cond(cond_tokens, **kwargs)

    # ------------------------------------------------------------------
    #  get_inference_cond
    # ------------------------------------------------------------------
    def get_inference_cond(self, cond, **kwargs):
        """
        Build conditioning for inference (sampling).
        Uses per-sample has_text flag but does not apply random drops.
        """
        if isinstance(cond, dict):
            image_input = cond.get("image", cond.get("cond"))
            text_input = cond.get("text", None)
        else:
            image_input = cond
            text_input = None

        if self.image_cond_model is None:
            self._init_image_cond_model()
        if self.text_cond_model is None:
            self._init_text_cond_model()
        if self.text_projector is None:
            self._init_text_projector()

        batch_size = image_input.shape[0] if hasattr(image_input, "shape") else len(image_input)
        device = next(self.models["denoiser"].parameters()).device
        self._build_null_embeddings(device)

        with torch.no_grad():
            img_tokens = self.encode_image(image_input).to(device)

        if text_input is not None:
            if isinstance(text_input, str):
                text_input = [text_input]
            if not isinstance(text_input, list):
                text_input = list(text_input)
            txt_tokens, txt_mask = self.encode_text(text_input)
            txt_tokens = self.text_projector(txt_tokens.to(device))
            txt_mask = txt_mask.to(device)
            has_text_flags = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            txt_tokens = self._text_null_emb.repeat(batch_size, 1, 1).to(device)
            txt_mask = self._text_null_mask.repeat(batch_size, 1).to(device)
            has_text_flags = torch.zeros(batch_size, dtype=torch.bool, device=device)

        set_has_text_flag(self.models["denoiser"], has_text_flags)

        cond_tokens = fuse_image_text_context(img_tokens, txt_tokens, txt_mask)
        neg_cond = self._image_null_emb.repeat(batch_size, 1, 1).to(device)

        return super().get_inference_cond(cond_tokens, neg_cond=neg_cond, **kwargs)

    # ------------------------------------------------------------------
    #  vis_cond
    # ------------------------------------------------------------------
    def vis_cond(self, cond, **kwargs):
        """Visualisation hook for conditioning data."""
        if isinstance(cond, dict):
            image = cond.get("image", cond.get("cond"))
            text = cond.get("text", None)
        else:
            image = cond
            text = None
        result = {"image": {"value": image, "type": "image"}}
        if text is not None:
            result["text"] = {"value": text, "type": "text"}
        return result
