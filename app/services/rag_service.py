"""LangChain + ChromaDB RAG pipeline for the RepairFlow AI knowledge base."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import CHROMA_PERSIST_DIR, KNOWLEDGE_BASE_DIR, settings
from app.schemas.knowledge import RetrievedChunk


class KnowledgeRetriever(Protocol):
    """Protocol for retrieving scored knowledge-base chunks."""

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[RetrievedChunk]:
        """Return top-k retrieved chunks ordered by descending similarity."""
        ...


def load_knowledge_documents(
    knowledge_base_dir: Optional[Path] = None,
) -> list[Document]:
    """Load markdown knowledge-base documents as LangChain Documents."""
    kb_dir = knowledge_base_dir or KNOWLEDGE_BASE_DIR
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    docs: list[Document] = []
    for md_file in sorted(kb_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8").strip()
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": md_file.name, "path": str(md_file)},
                )
            )
    return docs


def split_knowledge_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Split markdown documents into overlapping chunks preserving source metadata."""
    chunks: list[Document] = []

    for doc in documents:
        paragraphs = [p.strip() for p in doc.page_content.split("\n\n") if p.strip()]
        current_parts: list[str] = []
        current_len = 0
        chunk_idx = 0

        for para in paragraphs:
            addition_len = len(para) + (2 if current_parts else 0)
            if current_parts and current_len + addition_len > chunk_size:
                chunk_text = "\n\n".join(current_parts)
                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata={**doc.metadata, "chunk_index": chunk_idx},
                    )
                )
                chunk_idx += 1

                # Retain tail overlap from previous chunk if configured
                overlap_text = chunk_text[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                current_parts = [overlap_text] if overlap_text else []
                current_len = len(overlap_text)

            current_parts.append(para)
            current_len += addition_len

        if current_parts:
            chunks.append(
                Document(
                    page_content="\n\n".join(current_parts),
                    metadata={**doc.metadata, "chunk_index": chunk_idx},
                )
            )

    return chunks


class ChromaRAGService:
    """ChromaDB-backed RAG retriever using Gemini embeddings."""

    def __init__(
        self,
        knowledge_base_dir: Optional[Path] = None,
        persist_dir: Optional[Path] = None,
        collection_name: str = "repairflow_knowledge_base",
        api_key: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embeddings: Optional[Any] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self.knowledge_base_dir = knowledge_base_dir or KNOWLEDGE_BASE_DIR
        self.persist_dir = persist_dir or CHROMA_PERSIST_DIR
        self.collection_name = collection_name
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._embedding_model = embedding_model or settings.gemini_embedding_model
        self._embeddings = embeddings
        self.top_k = top_k or settings.rag_top_k
        self._client: Any = None

    def _get_embeddings(self) -> Any:
        """Lazily initialize Gemini embeddings."""
        if self._embeddings is not None:
            return self._embeddings
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured for embeddings. "
                "Set it in .env or inject a mock retriever."
            )
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=self._embedding_model,
            google_api_key=self._api_key,
        )
        return self._embeddings

    def _get_client(self) -> Any:
        """Lazily initialize persistent ChromaDB client."""
        if self._client is None:
            import chromadb  # Lazy import so unit tests with mocks do not require it

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def build_vector_store(self, rebuild: bool = False) -> int:
        """Index knowledge-base chunks into ChromaDB, optionally rebuilding."""
        client = self._get_client()
        if rebuild:
            try:
                client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if collection.count() > 0 and not rebuild:
            return collection.count()

        docs = load_knowledge_documents(self.knowledge_base_dir)
        chunks = split_knowledge_documents(docs)
        if not chunks:
            return 0

        texts = [c.page_content for c in chunks]
        vectors = self._get_embeddings().embed_documents(texts)
        ids = [
            f"{c.metadata['source']}::chunk-{c.metadata['chunk_index']}"
            for c in chunks
        ]
        metadatas = [
            {
                "source": str(c.metadata["source"]),
                "chunk_index": int(c.metadata["chunk_index"]),
            }
            for c in chunks
        ]
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
        return len(chunks)

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[RetrievedChunk]:
        """Query ChromaDB by cosine similarity and return scored RetrievedChunks."""
        client = self._get_client()
        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if collection.count() == 0:
            self.build_vector_store(rebuild=False)

        k = top_k or self.top_k
        query_vector = self._get_embeddings().embed_query(query)
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for doc_text, meta, dist in zip(documents, metadatas, distances):
            # ChromaDB cosine distance = 1 - cosine_similarity; convert to [0, 1] similarity.
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunks.append(
                RetrievedChunk(
                    content=doc_text,
                    source=str((meta or {}).get("source", "unknown")),
                    score=round(similarity, 4),
                    chunk_index=int((meta or {}).get("chunk_index", 0)),
                )
            )

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks
