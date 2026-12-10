"""Manajemen dokumen PDF: unggah, validasi, indexing, metadata, hapus, index ulang."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from core.config import Settings
from core.types import Chunk
from rag.chunker import split_text
from rag.embedder import Embedder
from rag.loader import PDFError, extract_pages, is_pdf_bytes
from rag.retriever import Retriever
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentError(ValueError):
    """Kesalahan yang aman ditampilkan ke pengguna."""


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    scholarship_name: str
    category: str
    year: int
    sha256: str
    size_bytes: int
    pages: int = 0
    chunks: int = 0
    status: str = "pending"       # pending | indexed | failed
    error: str = ""
    uploaded_at: str = ""
    indexed_at: str = ""


def _safe_name(name: str) -> str:
    name = Path(name).name.strip() or "dokumen.pdf"
    return re.sub(r"[^\w.\- ()]", "_", name)


class DocumentService:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder,
                 retriever: Retriever, documents_dir: Path, registry_file: Path):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.retriever = retriever
        self.documents_dir = documents_dir
        self.registry_file = registry_file
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    # ---- registry ----
    def _load(self) -> dict[str, dict]:
        if not self.registry_file.exists():
            return {}
        try:
            return json.loads(self.registry_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("registry.json rusak; memakai registry kosong.")
            return {}

    def _save(self, data: dict[str, dict]) -> None:
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.registry_file)

    def list_documents(self) -> list[DocumentRecord]:
        recs = [DocumentRecord(**d) for d in self._load().values()]
        return sorted(recs, key=lambda r: r.uploaded_at, reverse=True)

    def get(self, doc_id: str) -> DocumentRecord | None:
        d = self._load().get(doc_id)
        return DocumentRecord(**d) if d else None

    def scholarship_names(self) -> list[str]:
        return sorted({r.scholarship_name for r in self.list_documents()
                       if r.status == "indexed" and r.scholarship_name})

    def file_path(self, doc_id: str) -> Path:
        return self.documents_dir / f"{doc_id}.pdf"

    # ---- tambah ----
    def add_pdf(self, data: bytes, filename: str, scholarship_name: str = "", category: str = "Lainnya",
                year: int | None = None,
                progress: Callable[[float, str], None] | None = None) -> DocumentRecord:
        if not is_pdf_bytes(data):
            raise DocumentError("File bukan PDF yang valid.")
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise DocumentError(f"Ukuran file melebihi batas {self.settings.max_upload_mb} MB.")
        sha = hashlib.sha256(data).hexdigest()
        registry = self._load()
        for d in registry.values():
            if d["sha256"] == sha:
                raise DocumentError(f"Dokumen duplikat: file yang sama sudah ada sebagai '{d['filename']}'.")
        doc_id = sha[:12]
        safe = _safe_name(filename)
        rec = DocumentRecord(
            doc_id=doc_id, filename=safe,
            scholarship_name=(scholarship_name.strip() or Path(safe).stem),
            category=category or "Lainnya", year=int(year or 0), sha256=sha, size_bytes=len(data),
            uploaded_at=datetime.now().isoformat(timespec="seconds"),
        )
        self.file_path(doc_id).write_bytes(data)
        registry[doc_id] = asdict(rec)
        self._save(registry)
        return self.index_document(doc_id, progress)

    # ---- indexing ----
    def index_document(self, doc_id: str, progress: Callable[[float, str], None] | None = None) -> DocumentRecord:
        """Index (atau index ulang) satu dokumen. Vektor lama baru dihapus SETELAH embedding baru berhasil dibuat,
        sehingga kegagalan embedding tidak menghilangkan data yang sudah ada."""
        report = progress or (lambda frac, msg: None)
        registry = self._load()
        if doc_id not in registry:
            raise DocumentError("Dokumen tidak ditemukan.")
        rec = DocumentRecord(**registry[doc_id])
        previous = DocumentRecord(**registry[doc_id])
        rec.status = "processing"
        registry[doc_id] = asdict(rec)
        self._save(registry)
        path = self.file_path(doc_id)
        try:
            if not path.exists():
                raise PDFError("File PDF tidak ditemukan di disk.")
            report(0.05, "Mengekstrak teks PDF…")
            pages = extract_pages(path)
            report(0.2, f"Memotong {len(pages)} halaman menjadi chunk…")
            chunks: list[Chunk] = []
            for page_no, text in pages:
                for idx, piece in enumerate(split_text(text, self.settings.chunk_size, self.settings.chunk_overlap)):
                    chunks.append(Chunk(
                        chunk_id=f"{doc_id}-p{page_no}-c{idx}", text=piece, doc_id=doc_id,
                        filename=rec.filename, scholarship_name=rec.scholarship_name,
                        category=rec.category, year=rec.year, page=page_no, chunk_index=idx,
                    ))
            if not chunks:
                raise PDFError("Tidak ada potongan teks yang dihasilkan.")
            embeddings: list[list[float]] = []
            texts = [c.text for c in chunks]
            for i in range(0, len(texts), 64):
                report(0.25 + 0.65 * i / len(texts), f"Embedding chunk {min(i + 64, len(texts))}/{len(texts)}…")
                embeddings.extend(self.embedder.encode(texts[i:i + 64]))
            report(0.92, "Menyimpan ke ChromaDB…")
            self.store.delete_document(doc_id)  # idempoten: tidak menggandakan vektor
            self.store.add_chunks(chunks, embeddings)
            report(1.0, "Selesai")
            rec.pages, rec.chunks = len(pages), len(chunks)
            rec.status, rec.error = "indexed", ""
            rec.indexed_at = datetime.now().isoformat(timespec="seconds")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Indexing gagal untuk %s", rec.filename)
            rec.status, rec.error = "failed", str(exc)[:300]
            rec.pages, rec.chunks = previous.pages, previous.chunks  # vektor lama (jika ada) tidak disentuh
        registry[doc_id] = asdict(rec)
        self._save(registry)
        self.retriever.invalidate()
        return rec

    def reindex_all(self, progress: Callable[[int, int, str], None] | None = None) -> int:
        recs = self.list_documents()
        ok = 0
        for i, rec in enumerate(recs, start=1):
            if progress:
                progress(i, len(recs), rec.filename)
            if self.index_document(rec.doc_id).status == "indexed":
                ok += 1
        return ok

    # ---- ubah / hapus ----
    def update_metadata(self, doc_id: str, scholarship_name: str, category: str, year: int | None) -> DocumentRecord:
        registry = self._load()
        if doc_id not in registry:
            raise DocumentError("Dokumen tidak ditemukan.")
        rec = DocumentRecord(**registry[doc_id])
        rec.scholarship_name = scholarship_name.strip() or Path(rec.filename).stem
        rec.category, rec.year = category, int(year or 0)
        registry[doc_id] = asdict(rec)
        self._save(registry)
        if rec.status == "indexed":
            self.store.update_document_metadata(doc_id, {
                "scholarship_name": rec.scholarship_name, "category": rec.category, "year": rec.year})
            self.retriever.invalidate()
        return rec

    def delete(self, doc_id: str) -> None:
        registry = self._load()
        if doc_id not in registry:
            raise DocumentError("Dokumen tidak ditemukan.")
        self.store.delete_document(doc_id)
        self.file_path(doc_id).unlink(missing_ok=True)
        registry.pop(doc_id)
        self._save(registry)
        self.retriever.invalidate()

    def reset_knowledge_base(self) -> None:
        """Hapus seluruh vektor (file PDF dan registry tetap; status kembali 'pending')."""
        self.store.reset()
        registry = self._load()
        for d in registry.values():
            d.update(status="pending", chunks=0, indexed_at="")
        self._save(registry)
        self.retriever.invalidate()

    def stats(self) -> dict:
        recs = self.list_documents()
        return {
            "documents": len(recs),
            "indexed": sum(r.status == "indexed" for r in recs),
            "failed": sum(r.status == "failed" for r in recs),
            "chunks": self.store.count(),
            "scholarships": len({r.scholarship_name for r in recs if r.status == "indexed"}),
        }
