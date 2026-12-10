"""Pipeline RAG: retrieval -> konteks berlabel -> LLM -> jawaban dengan sumber."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from core.config import Settings
from core.types import Retrieved
from rag.llm import LLM, LLMUnavailable, llm_complete, llm_complete
from rag.prompts import build_context, chat_messages
from rag.retriever import Retriever

logger = logging.getLogger(__name__)

NO_KB_MESSAGE = (
    "Knowledge Base masih kosong. Unggah dan index dokumen PDF beasiswa di halaman "
    "**Manajemen Dokumen** terlebih dahulu."
)
NOT_FOUND_MESSAGE = "Informasi yang Anda tanyakan tidak ditemukan pada dokumen yang tersedia di Knowledge Base."


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)      # semua konteks yang dikirim ke LLM
    cited: list[int] = field(default_factory=list)         # nomor [S#] yang dirujuk di jawaban
    used_llm: bool = False
    notice: str = ""
    method: str = "hybrid"
    error_code: str = ""

    def to_dict(self) -> dict:
        return {"answer": self.answer, "sources": self.sources, "cited": self.cited,
                "used_llm": self.used_llm, "notice": self.notice, "method": self.method}


def _cited_indices(text: str, n: int) -> list[int]:
    found = {int(x) for x in re.findall(r"\[S(\d+)\]", text)}
    return sorted(i for i in found if 1 <= i <= n)


def _contextual_query(question: str, history: list[dict] | None) -> str:
    """Untuk pertanyaan lanjutan yang sangat singkat, tambahkan pertanyaan user sebelumnya."""
    if history and len(question.split()) < 5:
        prev = [m["content"] for m in history if m.get("role") == "user"]
        if prev:
            return f"{prev[-1]} {question}"
    return question


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    def answer(self, question: str, method: str = "hybrid", history: list[dict] | None = None,
               filters: dict | None = None) -> RAGAnswer:
        question = question.strip()
        if self.retriever.store.count() == 0:
            return RAGAnswer(question, NO_KB_MESSAGE, method=method)
        results = self.retriever.search(_contextual_query(question, history), method=method,
                                        k=self.settings.top_k, filters=filters)
        if not results:
            return RAGAnswer(question, NOT_FOUND_MESSAGE, method=method)

        context, used = build_context(results, self.settings.max_context_chars)
        sources = [r.to_dict() for r in used]
        try:
            resp = llm_complete(self.llm, chat_messages(question, context, history))
        except LLMUnavailable as exc:
            logger.info("LLM tidak tersedia [%s]: %s", exc.code, exc)
            notice = f"Mode tanpa LLM [{exc.label}]: {exc} {exc.hint}".strip() + " Ditampilkan cuplikan dokumen hasil retrieval."
            return RAGAnswer(question, self._excerpt_answer(used), sources, [], False, notice, method, exc.code)
        notice = ""
        if resp.truncated:
            notice = ("Jawaban terpotong karena mencapai batas token output. Naikkan 'Max output tokens' di Pengaturan "
                      "atau ajukan pertanyaan yang lebih spesifik.")
        return RAGAnswer(question, resp.text, sources, _cited_indices(resp.text, len(used)), True, notice, method)

    @staticmethod
    def _excerpt_answer(used: list[Retrieved]) -> str:
        lines = ["**Cuplikan dokumen yang paling relevan** (tanpa penjelasan AI):", ""]
        for i, r in enumerate(used, start=1):
            c = r.chunk
            snippet = c.text if len(c.text) <= 450 else c.text[:450].rsplit(" ", 1)[0] + " …"
            lines.append(f"**[S{i}]** {c.filename}, hlm. {c.page}\n> {snippet}\n")
        return "\n".join(lines)
