from typing import *
import torch
import torch.nn as nn


class TextProjector(nn.Module):
    """
    Aligns text encoder features into the image-condition space using an MLP
    with residual-style gate.

    The gate is a single learnable scalar (init=0 via tanh) so that at t=0
    the text branch contributes nothing and the model behaves exactly as the
    original image-only TRELLIS.2 pipeline.

    Architecture:
        LN -> Linear -> GELU -> Linear -> LN -> gate(tanh)·output

    Args:
        in_dim:     input dimension from text encoder.
        out_dim:    target dimension matching image cond_channels (default 1024).
        hidden_dim: hidden dimension for the MLP (defaults to out_dim).
        init_gate:  initial value of the gate logit before tanh. Default 0.0
                    means zero contribution at start.
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        init_gate: float = 0.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or out_dim
        self.norm_in = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm_out = nn.LayerNorm(out_dim)
        # Scalar gate – init logit at 0.0 so tanh(0)=0 => no contribution.
        self.gate_logit = nn.Parameter(torch.tensor(init_gate))

        # Standard init
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm_in(x))))
        h = self.norm_out(h)
        return torch.tanh(self.gate_logit.to(h.dtype)) * h


def fuse_image_text_context(
    img_tokens: torch.Tensor,
    txt_tokens: Optional[torch.Tensor] = None,
    txt_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Concatenate image and text tokens along the sequence (token) dimension.

    When txt_mask is provided, padded positions are zeroed so that the
    contribution of pad tokens in the cross-attention softmax is negligible.
    This works because SparseMultiHeadAttention does not accept explicit
    attention masks; zeroing out padded feature positions is equivalent to
    ignoring them.

    Args:
        img_tokens: (B, N_img, C) image patch tokens from DINOv3.
        txt_tokens: (B, N_txt, C) projected text tokens, or None for image-only.
        txt_mask:   (B, N_txt) attention mask with 0 for pad tokens.

    Returns:
        fused: (B, N_img + N_txt, C)
    """
    if txt_tokens is None:
        return img_tokens
    if txt_mask is not None:
        txt_tokens = txt_tokens * txt_mask.unsqueeze(-1).to(txt_tokens.dtype)
    return torch.cat([img_tokens, txt_tokens], dim=1)


# ---------------------------------------------------------------------------
#  Strategy C: Gated LoRA on the flow model's cross-attention projections
# ---------------------------------------------------------------------------

class GatedLoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with an additive LoRA branch gated by a
    per-sample boolean flag `has_text`.

    When `has_text == 0` (or absent) the wrapper is numerically identical
    to the base linear.  When `has_text == 1` the LoRA branch is added.

    This guarantees *exact* backward compatibility with the original
    TRELLIS.2 image-only pipeline.
    """
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        # freeze base weights
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        # A: (r, in_features), B: (out_features, r).
        # A initialized with small normal, B zero so delta == 0 at start.
        std_a = (base.in_features ** -0.5)
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) * std_a)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        # set externally by the trainer before every forward
        self.has_text: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.has_text is None or float(self.has_text.sum()) == 0.0:
            return out
        delta = (x @ self.lora_A.T) @ self.lora_B.T
        delta = delta * self.scale
        gate = self.has_text.to(out.dtype).view(-1, *[1] * (out.ndim - 1))
        return out + gate * delta


def inject_cross_attn_lora(
    flow_model: nn.Module,
    r: int = 8,
    alpha: float = 8.0,
    targets: Tuple[str, ...] = ('to_kv',),
) -> List[nn.Parameter]:
    """
    Wraps cross-attention projections of every transformer block with
    GatedLoRALinear.

    Args:
        flow_model: the denoiser (ElasticSLatFlowModel) after loading pretrained ckpt.
        r: LoRA rank.
        alpha: LoRA alpha scaling.
        targets: sequence of linear names inside cross_attn to wrap.
                 Default is ('to_kv',) which aligns K/V to the text context.

    Returns:
        List of all newly created trainable parameters (lora_A, lora_B per
        target per block).
    """
    new_params: List[nn.Parameter] = []
    for block in flow_model.blocks:
        for tgt in targets:
            base = getattr(block.cross_attn, tgt, None)
            if base is None:
                continue
            wrapped = GatedLoRALinear(
                base, r=r, alpha=alpha,
            ).to(base.weight.device).to(base.weight.dtype)
            setattr(block.cross_attn, tgt, wrapped)
            new_params.extend([wrapped.lora_A, wrapped.lora_B])
    return new_params


def set_has_text_flag(flow_model: nn.Module, has_text: torch.Tensor) -> None:
    """
    Propagate the per-sample ``has_text`` flag to every GatedLoRALinear
    wrapper inside the flow model.

    Args:
        flow_model: the denoiser (ElasticSLatFlowModel).
        has_text: (B,) bool or float tensor.
    """
    for block in flow_model.blocks:
        for _m in block.cross_attn.modules():
            if isinstance(_m, GatedLoRALinear):
                _m.has_text = has_text
