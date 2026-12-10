"""Penyimpanan vektor ChromaDB (persisten, cosine)."""
from __future__ import annotations

from pathlib import Path

from core.types import Chunk


class VectorStoreError(RuntimeError):
    pass


class VectorStore:
    def __init__(self, path: Path, collection_name: str):
        import chromadb

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._name = collection_name
        self._col = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    # ---- tulis ----
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Jumlah chunk dan embedding tidak sama.")
        try:
            self._col.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=embeddings,
                metadatas=[c.metadata() for c in chunks],
            )
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "dimension" in msg.lower():
                raise VectorStoreError(
                    "Dimensi embedding tidak cocok dengan koleksi yang ada. Model embedding berubah? "
                    "Reset Knowledge Base di halaman Pengaturan lalu index ulang dokumen."
                ) from exc
            raise VectorStoreError(msg) from exc

    def delete_document(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def update_document_metadata(self, doc_id: str, fields: dict) -> None:
        got = self._col.get(where={"doc_id": doc_id}, include=["metadatas"])
        ids = got["ids"]
        if not ids:
            return
        metas = [{**m, **fields} for m in got["metadatas"]]
        self._col.update(ids=ids, metadatas=metas)

    def reset(self) -> None:
        try:
            self._client.delete_collection(self._name)
        except Exception:  # noqa: BLE001
            pass
        self._col = self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    # ---- baca ----
    def count(self) -> int:
        return self._col.count()

    def query(self, embedding: list[float], n: int, where: dict | None = None) -> list[tuple[Chunk, float]]:
        total = self.count()
        if total == 0 or n <= 0:
            return []
        try:
            res = self._col.query(
                query_embeddings=[embedding],
                n_results=min(n, total),
                where=where or None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001
            if "dimension" in str(exc).lower():
                raise VectorStoreError(
                    "Dimensi embedding query tidak cocok dengan koleksi. Reset & index ulang dokumen."
                ) from exc
            raise VectorStoreError(str(exc)) from exc
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append((Chunk.from_store(cid, doc, meta), 1.0 - float(dist)))  # cosine similarity
        return out

    def all_chunks(self, where: dict | None = None) -> list[Chunk]:
        got = self._col.get(where=where or None, include=["documents", "metadatas"])
        chunks = [Chunk.from_store(i, d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
        chunks.sort(key=lambda c: (c.filename, c.page, c.chunk_index))
        return chunks
