import torch

from .model_bundle import FlowMatchInferenceScheduler, ModelBundle

__all__ = ["FlowMatchInferenceScheduler", "ModelBundle", "dtype_from_name"]


def dtype_from_name(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]
