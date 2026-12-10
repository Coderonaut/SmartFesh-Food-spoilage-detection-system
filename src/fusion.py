"""Phase 4: Multimodal confidence-weighted fusion with conflict detection."""
from typing import Dict, Tuple


def fuse_modalities(
    gas_proba: Dict[str, float],
    vision_proba: Dict[str, float],
    gas_weight: float = 0.55,
) -> Tuple[str, Dict[str, float], str]:
    vision_weight = 1.0 - gas_weight
    all_classes = sorted(set(gas_proba.keys()) | set(vision_proba.keys()))
    fused = {}
    for cls in all_classes:
        fused[cls] = gas_weight * gas_proba.get(cls, 0.0) + vision_weight * vision_proba.get(
            cls, 0.0
        )

    gas_top = max(gas_proba, key=gas_proba.get)
    vis_top = max(vision_proba, key=vision_proba.get)
    fused_top = max(fused, key=fused.get)

    if gas_top == vis_top:
        status = f"Modalities agree: {fused_top}"
    else:
        status = (
            f"Modality conflict (Gas={gas_top}, Vision={vis_top}) — "
            "verify ambient VOC baseline and lighting"
        )
    return fused_top, fused, status
