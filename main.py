"""Anything-RAG API entrypoint.

Phase 1 (text + documents) exposes three endpoints:
  - GET  /health : liveness check
  - POST /upload : ingest a PDF/image (render -> embed -> index)
  - POST /query  : ask a question and get a grounded, cited answer

Run locally:  uvicorn main:app --reload
"""

import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from PIL import Image

from src.config import settings
from src.document_loader import load_image, pdf_to_images
from src.graph_engine import GraphEngine
from src.llm_engine import extract_graph, generate_answer
from src.retriever_engine import embed_images, embed_query
from src.schemas import QueryRequest, QueryResponse, Source, UploadResponse
from src.vector_engine import VectorEngine

app = FastAPI(
    title="Anything-RAG",
    description="A multimodal RAG pipeline (Phase 1: text + documents).",
    version="0.1.0",
)

# Shared vector-store handle. The Qdrant connection is created lazily on first use,
# so simply importing this module does not require Qdrant to be running.
vector_engine = VectorEngine()
graph_engine = GraphEngine()


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect the base URL to the web UI. Input: none. Output: redirect to /ui."""
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False)
def ui() -> HTMLResponse:
    """Serve the simple single-page web UI. Input: none. Output: index.html as HTML."""
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check. Input: none. Output: {'status': 'ok'}."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    """Ingest a document: render pages to images, embed with ColQwen, index in Qdrant.

    Input: an uploaded PDF or image file. Output: the document name + pages indexed.
    """
    raw = await file.read()
    is_pdf = (file.filename or "").lower().endswith(".pdf")
    images = pdf_to_images(raw) if is_pdf else load_image(raw)

    embeddings = embed_images(images)
    vector_engine.ensure_collection(vector_size=embeddings[0].shape[-1])

    # Replace-on-reupload: drop any existing pages for this filename so uploading the
    # same document again refreshes it instead of duplicating its pages.
    if file.filename:
        vector_engine.delete_document(file.filename)

    # We persist the rendered page images so the /query step can send them to the
    # vision LLM later (the vector store only holds embeddings, not the pictures).
    pages_dir = Path(settings.pages_dir)
    pages_dir.mkdir(parents=True, exist_ok=True)

    for page_number, (image, embedding) in enumerate(zip(images, embeddings)):
        point_id = str(uuid.uuid4())
        image_path = pages_dir / f"{point_id}.png"
        image.convert("RGB").save(image_path)
        vector_engine.upsert_page(
            point_id=point_id,
            embedding=embedding.tolist(),
            payload={
                "document": file.filename,
                "page": page_number,
                "image_path": str(image_path),
            },
        )

    return UploadResponse(document=file.filename or "unknown", pages_indexed=len(images))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Answer a question using late-interaction retrieval + a vision LLM.

    Input: a question (+ optional top_k). Output: a grounded answer and its source pages.
    """
    top_k = request.top_k or settings.top_k
    query_embedding = embed_query(request.question)
    hits = vector_engine.search(query_embedding.tolist(), top_k=top_k)

    # Cap how many page images we send to the vision LLM (models have image limits,
    # e.g. 3 for qwen3.6-27b). Retrieval `top_k` and this cap are separate knobs.
    hits = hits[: settings.max_images]

    sources = [
        Source(document=h.payload["document"], page=h.payload["page"], score=h.score)
        for h in hits
    ]
    page_images = [Image.open(h.payload["image_path"]) for h in hits]
    answer = generate_answer(request.question, page_images)

    return QueryResponse(answer=answer, sources=sources)


@app.get("/graph")
def graph() -> dict:
    """Return the current knowledge graph as nodes + edges for the UI. Input: none. Output: {nodes, edges}."""
    return graph_engine.to_dict()


@app.post("/graph/build")
def build_graph() -> dict:
    """Build the knowledge graph from all indexed pages (opt-in; one LLM call per page). Output: {nodes, edges}."""
    graph_engine.graph.clear()
    for payload in vector_engine.iter_pages():
        try:
            image = Image.open(payload["image_path"])
            extracted = extract_graph(image)
            graph_engine.add_page_extraction(
                extracted["entities"],
                extracted["relationships"],
                payload.get("document", "unknown"),
                payload.get("page", 0),
            )
        except Exception:
            continue
    graph_engine.save()
    return graph_engine.to_dict()
