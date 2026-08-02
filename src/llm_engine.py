"""Answer generation via the Groq API using a vision-capable LLM.

This is the GENERATOR: it receives the retrieved page images + the user's question and
writes a grounded, cited answer. Because ColQwen retrieves page *images*, the model here
must be vision-capable (we default to a Groq Llama-4 multimodal model).
"""

import base64
import json
import re
from io import BytesIO

from groq import Groq
from PIL import Image

from src.config import settings

_SYSTEM_PROMPT = (
    "You are a careful document assistant. Answer ONLY using facts explicitly stated in the "
    "provided document page images, and cite the page number(s) you used. "
    "Do NOT infer, guess, calculate, or use outside knowledge. If the pages do not explicitly "
    "state the answer, reply that you cannot find it in the documents — do not offer a partial, "
    "derived, or guessed answer."
)


def _image_to_data_url(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URL for the vision API. Input: image. Output: data URL string."""
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


def _strip_reasoning(text: str) -> str:
    """Remove a reasoning model's <think>...</think> block. Input: raw model text. Output: clean answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def generate_answer(question: str, page_images: list[Image.Image]) -> str:
    """Generate a grounded answer from a question + retrieved page images.

    Input: the question and the retrieved page images. Output: the answer text.
    """
    client = Groq(api_key=settings.groq_api_key)

    user_content: list[dict] = [{"type": "text", "text": question}]
    for image in page_images:
        user_content.append(
            {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}}
        )

    response = client.chat.completions.create(
        model=settings.generator_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    return _strip_reasoning(response.choices[0].message.content or "")


_EXTRACTION_PROMPT = (
    "Extract the key entities and their relationships from this document page. "
    "Respond with ONLY a JSON object, no prose:\n"
    '{"entities": [{"name": "Acme Corp", "type": "Organization"}], '
    '"relationships": [{"source": "Acme Corp", "relation": "grants", "target": "20 days leave"}]}\n'
    "Rules: use only information explicitly on the page; keep entity names short and canonical; "
    "each relationship's source and target should appear in the entities list."
)


def extract_graph(image: Image.Image) -> dict:
    """Extract entities + relationships from a page image via the vision LLM. Input: page image. Output: {entities, relationships}."""
    client = Groq(api_key=settings.groq_api_key)
    content = [
        {"type": "text", "text": _EXTRACTION_PROMPT},
        {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
    ]
    raw = client.chat.completions.create(
        model=settings.generator_model,
        messages=[{"role": "user", "content": content}],
    ).choices[0].message.content or ""
    match = re.search(r"\{.*\}", _strip_reasoning(raw), flags=re.DOTALL)
    if not match:
        return {"entities": [], "relationships": []}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"entities": [], "relationships": []}
    return {"entities": data.get("entities", []), "relationships": data.get("relationships", [])}
