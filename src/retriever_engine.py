"""Visual retriever (ColQwen / ColSmol family) built on `colpali-engine`.

This is the RETRIEVER: it converts page images and text queries into *multi-vector*
embeddings (one vector per image patch / query token) for late-interaction (MaxSim)
search. It is separate from the GENERATOR (see llm_engine.py).

NOTE: the exact model + processor classes depend on the backbone. We default to the
ColSmol (Idefics3) classes for CPU. If you switch RETRIEVER_MODEL to a ColQwen2.5
checkpoint, import ColQwen2_5 / ColQwen2_5_Processor instead. Verify the class names
against the installed colpali-engine version after `uv sync`.
"""

from functools import lru_cache

import torch
from PIL import Image

from src.config import settings


@lru_cache(maxsize=1)
def _load_model():
    """Load and cache the retriever model + processor exactly once. Input: none. Output: (model, processor)."""
    from colpali_engine.models import ColIdefics3, ColIdefics3Processor

    model = ColIdefics3.from_pretrained(
        settings.retriever_model,
        torch_dtype=torch.float32,  # float32 is safest on CPU
        device_map=settings.device,
    ).eval()
    processor = ColIdefics3Processor.from_pretrained(settings.retriever_model)
    return model, processor


def embed_images(images: list[Image.Image]) -> list[torch.Tensor]:
    """Embed page images into multi-vector patch embeddings. Input: PIL images. Output: one tensor per image."""
    model, processor = _load_model()
    batch = processor.process_images(images).to(settings.device)
    with torch.no_grad():
        embeddings = model(**batch)
    return list(torch.unbind(embeddings.to("cpu")))


def embed_query(query: str) -> torch.Tensor:
    """Embed a text query into token-level vectors for late interaction. Input: query text. Output: a tensor."""
    model, processor = _load_model()
    batch = processor.process_queries([query]).to(settings.device)
    with torch.no_grad():
        embeddings = model(**batch)
    return embeddings.to("cpu")[0]
