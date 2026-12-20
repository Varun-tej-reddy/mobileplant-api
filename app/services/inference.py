from typing import BinaryIO

import torch

from app.core.photo import FULL_FRAME, Framing
from app.ml.preprocessing import preprocess
from app.ml.registry import Crop, ModelRegistry
from app.schemas import Prediction, Score


class InferenceService:
    def __init__(self, registry: ModelRegistry, max_pixels: int):
        self.models = registry
        self.max_pixels = max_pixels

    @torch.inference_mode()
    def predict(
        self,
        source: BinaryIO,
        crop: Crop | None,
        top_k: int,
        compare: bool = False,
        framing: Framing = FULL_FRAME,
    ) -> Prediction:
        batch = preprocess(source, self.max_pixels, framing)
        manifest = self.models.manifest
        crop_confidence = None
        crop_scores = []
        if crop is None or compare:
            values, indices = self.models.router(batch)[0].softmax(dim=0).sort(descending=True)
            crop_scores = [
                Score(label=manifest.router.labels[i], confidence=score)
                for i, score in zip(indices.tolist(), values.tolist(), strict=True)
            ]
        if crop is None:
            crop = Crop(crop_scores[0].label)
            crop_confidence = crop_scores[0].confidence

        labels = manifest.classifiers[crop].labels
        probabilities = self.models.classifiers[crop](batch)[0].softmax(dim=0)
        values, indices = probabilities.topk(min(top_k, len(labels)))
        ranked = [
            Score(label=labels[index], confidence=value)
            for index, value in zip(indices.tolist(), values.tolist(), strict=True)
        ]
        return Prediction(
            **framing.model_dump(),
            crop=crop,
            crop_scores=crop_scores,
            crop_source="user" if crop_confidence is None else "router",
            crop_confidence=crop_confidence,
            prediction=ranked[0],
            alternatives=ranked[1:],
        )
