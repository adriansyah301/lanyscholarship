"""Perakitan layanan (dependency container)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from agent.scholarship_agent import ScholarshipAgent
from core import config
from core.config import Settings
from evaluation.dataset import EvalDataset
from rag.embedder import Embedder, HashEmbedder, SentenceTransformerEmbedder
from rag.llm import LLM, GroqLLM
from rag.pipeline import RAGPipeline
from rag.retriever import Retriever
from rag.vector_store import VectorStore
from services.documents import DocumentService
from services.history import HistoryService
from services.profile import ProfileService


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    embedder: Embedder
    llm: LLM
    retriever: Retriever
    pipeline: RAGPipeline
    agent: ScholarshipAgent
    documents: DocumentService
    history: HistoryService
    profiles: ProfileService
    dataset: EvalDataset


def build_services(settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None,
                   base_dir: Path | None = None) -> Services:
    """base_dir memungkinkan seluruh data diarahkan ke folder lain (dipakai pada pengujian)."""
    settings = settings or config.load_settings()
    if embedder is None:
        # LANY_TEST_MODE hanya untuk pengujian offline; JANGAN dipakai untuk evaluasi skripsi.
        embedder = HashEmbedder() if os.getenv("LANY_TEST_MODE") == "1" else SentenceTransformerEmbedder(settings.embedding_model)
    llm = llm or GroqLLM(settings)
    root = base_dir or config.BASE_DIR
    store = VectorStore(settings.chroma_path if base_dir is None else root / "chroma", settings.collection_name)
    retriever = Retriever(store, embedder, settings)
    docs_dir = config.DOCUMENTS_DIR if base_dir is None else root / "documents"
    return Services(
        settings=settings, store=store, embedder=embedder, llm=llm, retriever=retriever,
        pipeline=RAGPipeline(retriever, llm, settings),
        agent=ScholarshipAgent(retriever, llm, settings),
        documents=DocumentService(settings, store, embedder, retriever, docs_dir, docs_dir / "registry.json"),
        history=HistoryService(config.HISTORY_FILE if base_dir is None else root / "history.json"),
        profiles=ProfileService(config.PROFILE_FILE if base_dir is None else root / "profile.json"),
        dataset=EvalDataset(config.DATASET_FILE if base_dir is None else root / "eval_dataset.json"),
    )
