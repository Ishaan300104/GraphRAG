"""Qdrant-backed vector store for multi-vector (late-interaction) page embeddings.

We use Qdrant because it natively supports MULTI-VECTOR points with MaxSim scoring,
which is exactly what ColQwen late interaction needs. (Single-vector stores like a
plain Chroma collection cannot express this.)
"""

from qdrant_client import QdrantClient, models

from src.config import settings


class VectorEngine:
    """Thin wrapper around a Qdrant collection of page embeddings. Input: config. Output: index/search ops."""

    def __init__(self) -> None:
        """Prepare the engine (connection is lazy). Input: none. Output: a ready VectorEngine."""
        self._client: QdrantClient | None = None
        self.collection = settings.qdrant_collection

    @property
    def client(self) -> QdrantClient:
        """Create the Qdrant client on first use. Input: none. Output: a connected QdrantClient."""
        if self._client is None:
            self._client = QdrantClient(url=settings.qdrant_url)
        return self._client

    def ensure_collection(self, vector_size: int) -> None:
        """Create the multivector collection if it does not exist. Input: embedding dim. Output: none."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )

    def upsert_page(
        self, point_id: str, embedding: list[list[float]], payload: dict
    ) -> None:
        """Index one page's multi-vector + metadata. Input: id, multivector, payload. Output: none."""
        self.client.upsert(
            collection_name=self.collection,
            points=[models.PointStruct(id=point_id, vector=embedding, payload=payload)],
        )

    def delete_document(self, document: str) -> None:
        """Delete all indexed pages for a document name so re-upload replaces (not duplicates) it. Input: filename. Output: none."""
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document", match=models.MatchValue(value=document)
                        )
                    ]
                )
            ),
        )

    def search(self, query_embedding: list[list[float]], top_k: int):
        """Late-interaction search for the most relevant pages. Input: query multivector, k. Output: hit points."""
        return self.client.query_points(
            collection_name=self.collection,
            query=query_embedding,
            limit=top_k,
        ).points

    def iter_pages(self) -> list[dict]:
        """Return payloads of all indexed pages (used for opt-in graph building). Input: none. Output: list of payloads."""
        if not self.client.collection_exists(self.collection):
            return []
        payloads: list[dict] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=64,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(point.payload for point in points)
            if offset is None:
                break
        return payloads
