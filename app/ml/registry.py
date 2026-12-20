"""Load the five models once and bind each output index to its training label."""

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from pydantic import BaseModel, Field
from torch import nn
from torchvision.models import mobilenet_v3_small

from app.ml.mobileplant import MobilePlantViT


class Crop(StrEnum):
    CASHEW = "cashew"
    CASSAVA = "cassava"
    MAIZE = "maize"
    TOMATO = "tomato"


class ModelSpec(BaseModel):
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    labels: tuple[str, ...] = Field(min_length=2)


class Manifest(BaseModel):
    router: ModelSpec
    classifiers: dict[Crop, ModelSpec]


def load_weights(model: nn.Module, folder: Path, spec: ModelSpec) -> nn.Module:
    path = folder / spec.filename
    if len(set(spec.labels)) != len(spec.labels):
        raise ValueError(f"Duplicate labels for {spec.filename}")
    with path.open("rb") as source:
        # Several heads have the same dimensions, so strict loading alone misses swaps.
        if hashlib.file_digest(source, "sha256").hexdigest() != spec.sha256:
            raise ValueError(f"Checkpoint checksum mismatch for {path}")
        source.seek(0)
        state = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


@dataclass(frozen=True)
class ModelRegistry:
    manifest: Manifest
    router: nn.Module
    classifiers: dict[Crop, nn.Module]

    @classmethod
    def load(cls, folder: Path) -> "ModelRegistry":
        manifest = Manifest.model_validate_json((folder / "manifest.json").read_bytes())
        if set(manifest.router.labels) != set(Crop) or set(manifest.classifiers) != set(Crop):
            raise ValueError("Router and classifiers must cover all supported crops")

        router = mobilenet_v3_small(weights=None)
        router.classifier[-1] = nn.Linear(router.classifier[-1].in_features, len(Crop))
        load_weights(router, folder, manifest.router)
        classifiers = {
            crop: load_weights(MobilePlantViT(len(spec.labels)), folder, spec)
            for crop, spec in manifest.classifiers.items()
        }
        return cls(manifest, router, classifiers)
