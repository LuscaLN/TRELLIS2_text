from . import text_feature_extractor
from . import conditioning_fusion
from . import image_feature_extractor
from . import norm
from . import spatial
from . import utils

# Expose new feature extractors and fusion helpers
from .text_feature_extractor import T5FeatureExtractor
from .conditioning_fusion import (
    TextProjector,
    fuse_image_text_context,
    GatedLoRALinear,
    inject_cross_attn_lora,
    set_has_text_flag,
)
from .image_feature_extractor import (
    DinoV2FeatureExtractor,
    DinoV3FeatureExtractor,
)

__all__ = [
    'T5FeatureExtractor',
    'TextProjector',
    'fuse_image_text_context',
    'GatedLoRALinear',
    'inject_cross_attn_lora',
    'set_has_text_flag',
    'DinoV2FeatureExtractor',
    'DinoV3FeatureExtractor',
]
