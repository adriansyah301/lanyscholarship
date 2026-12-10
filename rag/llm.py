"""Klien LLM (Groq) yang tahan galat.

Menangani: API key kosong/ditolak, model tidak tersedia, rate limit, timeout, koneksi, jawaban kosong,
finish_reason="length" (termasuk habisnya token oleh reasoning), dan parameter yang tidak didukung model.
API key tidak pernah dimasukkan ke pesan error, log, maupun UI.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from core.config import Settings, get_api_key

logger = logging.getLogger(__name__)

MAX_BUDGET = 8192  # batas atas otomatis saat jawaban terpotong sebelum ada teks

STATUS_LABELS = {
    "CONNECTED": "CONNECTED",
    "FAILED": "FAILED",
    "INVALID_API_KEY": "INVALID API KEY",
    "MODEL_NOT_AVAILABLE": "MODEL NOT AVAILABLE",
    "RATE_LIMITED": "RATE LIMITED",
    "TIMEOUT": "TIMEOUT",
    "EMPTY_RESPONSE": "EMPTY RESPONSE",
}


class LLMUnavailable(RuntimeError):
    """LLM tidak dapat dipakai. `code` salah satu kunci STATUS_LABELS; `hint` berisi saran perbaikan."""

    def __init__(self, message: str, code: str = "FAILED", hint: str = ""):
        super().__init__(message)
        self.code, self.hint = code, hint

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.code, "FAILED")


@dataclass
class LLMResponse:
    text: str
    finish_reason: str = "stop"
    model: str = ""
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    attempts: int = 1
    latency_ms: int = 0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


@dataclass
class ConnectionResult:
    status: str            # kunci STATUS_LABELS
    model: str
    detail: str = ""
    hint: str = ""
    latency_ms: int = 0
    finish_reason: str = ""
    reply: str = ""
    suggestions: list[str] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "CONNECTED"

    @property
    def label(self) -> str:
        return STATUS_LABELS[self.status]


class LLM(Protocol):
    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None) -> str: ...


def llm_complete(llm, messages: list[dict], temperature: float | None = None,
                 max_tokens: int | None = None) -> LLMResponse:
    """Panggil llm.complete bila ada; jika tidak (mis. LLM tiruan di tes), bungkus llm.chat."""
    if hasattr(llm, "complete"):
        return llm.complete(messages, temperature=temperature, max_tokens=max_tokens)
    return LLMResponse(text=llm.chat(messages, temperature=temperature, max_tokens=max_tokens))


# ------------------------------------------------------------------ util
def _safe(text: object, limit: int = 280) -> str:
    s = re.sub(r"gsk_[A-Za-z0-9_\-]+", "gsk_***", str(text))
    s = re.sub(r"(?i)(bearer|api[_-]?key)\s*[:=]?\s*\S+", r"\1 ***", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit] + ("…" if len(s) > limit else "")


def _exc_message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return _safe(err["message"])
    return _safe(getattr(exc, "message", None) or str(exc))


def is_reasoning_model(model: str) -> bool:
    m = model.lower()
    return any(t in m for t in ("gpt-oss", "qwen3", "deepseek-r1", "-r1-", "o1", "o3"))


def _extract_text(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(getattr(p, "text", "")) for p in content)
    text = (content or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S) if "</think>" in text else text
    return text.strip()


def map_exception(exc: Exception, model: str) -> LLMUnavailable:
    """Terjemahkan exception SDK Groq menjadi LLMUnavailable dengan kode, pesan aman, dan saran."""
    import groq

    msg = _exc_message(exc)
    low = msg.lower()
    if isinstance(exc, groq.APITimeoutError):
        return LLMUnavailable("Permintaan ke Groq melewati batas waktu.", "TIMEOUT",
                              "Naikkan Timeout di Pengaturan, periksa koneksi internet, atau coba model yang lebih ringan.")
    if isinstance(exc, groq.APIConnectionError):
        return LLMUnavailable(f"Tidak dapat terhubung ke Groq ({type(exc.__cause__ or exc).__name__}).", "FAILED",
                              "Periksa koneksi internet, proxy, firewall, atau antivirus yang memblokir api.groq.com.")
    if isinstance(exc, groq.AuthenticationError):
        return LLMUnavailable("API key ditolak oleh Groq.", "INVALID_API_KEY",
                              "Periksa GROQ_API_KEY di file .env (tanpa spasi/tanda kutip ganda), buat key baru di console.groq.com, lalu restart aplikasi.")
    if isinstance(exc, groq.PermissionDeniedError):
        if "model" in low:
            return LLMUnavailable(f"Akun tidak memiliki akses ke model '{model}'. {msg}", "MODEL_NOT_AVAILABLE",
                                  "Pilih model lain di Pengaturan atau aktifkan akses model di console.groq.com.")
        return LLMUnavailable(f"Akses ditolak oleh Groq. {msg}", "INVALID_API_KEY",
                              "Periksa izin API key dan status organisasi Anda di console.groq.com.")
    if isinstance(exc, groq.NotFoundError) or (isinstance(exc, groq.BadRequestError) and "model" in low and any(
            t in low for t in ("not exist", "not found", "decommission", "no longer supported", "does not have access"))):
        return LLMUnavailable(f"Model '{model}' tidak tersedia. {msg}", "MODEL_NOT_AVAILABLE",
                              "Pilih model lain di Pengaturan (gunakan 'Muat daftar model dari Groq' untuk melihat model yang tersedia).")
    if isinstance(exc, groq.RateLimitError):
        retry = ""
        try:
            retry = exc.response.headers.get("retry-after", "")
        except Exception:  # noqa: BLE001
            pass
        wait = f" Coba lagi setelah {retry} detik." if retry else ""
        return LLMUnavailable(f"Batas penggunaan (rate limit/kuota) Groq tercapai.{wait}", "RATE_LIMITED",
                              "Tunggu sebentar, kurangi frekuensi permintaan, atau gunakan model dengan kuota lebih besar.")
    if isinstance(exc, groq.BadRequestError):
        return LLMUnavailable(f"Permintaan ditolak Groq (400): {msg}", "FAILED",
                              "Parameter mungkin tidak didukung model ini. Coba model lain atau turunkan Max output tokens.")
    if isinstance(exc, groq.APIStatusError):
        return LLMUnavailable(f"Groq mengembalikan error HTTP {exc.status_code}. {msg}", "FAILED",
                              "Gangguan di sisi Groq mungkin terjadi; coba lagi beberapa saat.")
    return LLMUnavailable(f"Kesalahan tak terduga: {type(exc).__name__}. {msg}", "FAILED", "")


def _param_unsupported(exc: Exception) -> bool:
    low = _exc_message(exc).lower()
    return any(t in low for t in ("reasoning", "include_reasoning", "reasoning_format", "unsupported", "not supported",
                                  "unknown parameter", "invalid parameter", "does not support"))


# ------------------------------------------------------------------ klien
class GroqLLM:
    def __init__(self, settings: Settings, client_factory: Callable[[str], object] | None = None):
        self.settings = settings
        self._factory = client_factory

    @property
    def available(self) -> bool:
        return get_api_key() is not None

    def _client(self):
        key = get_api_key()
        if not key:
            raise LLMUnavailable("GROQ_API_KEY belum diatur.", "FAILED",
                                 "Salin .env.example menjadi .env, isi GROQ_API_KEY, lalu restart aplikasi.")
        if self._factory:
            return self._factory(key)
        from groq import Groq

        return Groq(api_key=key, timeout=float(self.settings.llm_timeout), max_retries=1)

    def _request_kwargs(self, model: str, messages: list[dict], temperature: float, budget: int, extras: bool) -> dict:
        kw: dict = {"model": model, "messages": messages, "temperature": temperature,
                    "max_completion_tokens": budget}
        if extras and is_reasoning_model(model):
            if "gpt-oss" in model.lower():
                kw["reasoning_effort"] = self.settings.reasoning_effort
            else:
                kw["reasoning_format"] = "hidden"
        return kw

    def complete(self, messages: list[dict], temperature: float | None = None,
                 max_tokens: int | None = None, model: str | None = None) -> LLMResponse:
        client = self._client()
        model = model or self.settings.llm_model
        temp = self.settings.temperature if temperature is None else temperature
        budget = int(max_tokens or self.settings.max_output_tokens)
        extras, last_finish = True, ""
        started = time.monotonic()
        for attempt in range(1, 4):
            try:
                resp = client.chat.completions.create(**self._request_kwargs(model, messages, temp, budget, extras))
            except Exception as exc:  # noqa: BLE001
                import groq

                if isinstance(exc, TypeError) and extras:   # SDK lama tidak mengenal parameter reasoning
                    logger.info("SDK Groq tidak mendukung parameter tambahan; mengulang tanpa parameter tersebut.")
                    extras = False
                    continue
                if isinstance(exc, groq.BadRequestError) and extras and is_reasoning_model(model) and _param_unsupported(exc):
                    logger.info("Parameter reasoning ditolak model %s; mengulang tanpa parameter tambahan.", model)
                    extras = False
                    continue
                err = map_exception(exc, model)
                logger.warning("Panggilan LLM gagal [%s] model=%s: %s", err.code, model, err)
                raise err from None
            choice = resp.choices[0] if getattr(resp, "choices", None) else None
            if choice is None:
                raise LLMUnavailable("Groq tidak mengembalikan pilihan jawaban.", "EMPTY_RESPONSE", "Coba kirim ulang.")
            text = _extract_text(choice.message)
            last_finish = str(getattr(choice, "finish_reason", "") or "")
            usage = getattr(resp, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            if text:
                if last_finish == "length":
                    logger.warning("Jawaban terpotong (finish_reason=length) model=%s budget=%s", model, budget)
                return LLMResponse(text=text, finish_reason=last_finish or "stop", model=model,
                                   completion_tokens=getattr(usage, "completion_tokens", None),
                                   reasoning_tokens=getattr(details, "reasoning_tokens", None),
                                   attempts=attempt, latency_ms=int((time.monotonic() - started) * 1000))
            if last_finish == "length" and budget < MAX_BUDGET and attempt < 3:
                logger.info("Teks kosong dengan finish_reason=length; menaikkan budget %s -> %s", budget, min(budget * 2, MAX_BUDGET))
                budget = min(budget * 2, MAX_BUDGET)
                continue
            break
        if last_finish == "length":
            raise LLMUnavailable(
                f"Jawaban kosong: token output habis sebelum teks dihasilkan (finish_reason=length, budget={budget}).",
                "EMPTY_RESPONSE",
                "Model reasoning memakai token untuk berpikir. Naikkan 'Max output tokens', turunkan 'Reasoning effort' ke low, "
                "atau pakai model non-reasoning seperti llama-3.3-70b-versatile.")
        raise LLMUnavailable(f"Model mengembalikan jawaban kosong (finish_reason={last_finish or 'tidak ada'}).",
                             "EMPTY_RESPONSE", "Coba kirim ulang atau ganti model di Pengaturan.")

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None) -> str:
        return self.complete(messages, temperature, max_tokens).text

    # ---- diagnostik ----
    def list_models(self) -> list[str]:
        """Daftar model chat yang tersedia untuk API key ini (request nyata ke Groq)."""
        client = self._client()
        try:
            data = client.models.list().data
        except Exception as exc:  # noqa: BLE001
            raise map_exception(exc, self.settings.llm_model) from None
        skip = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "distil-whisper")
        return sorted(m.id for m in data if not any(t in m.id.lower() for t in skip))

    def test_connection(self, model: str | None = None) -> ConnectionResult:
        """Kirim permintaan uji sungguhan. CONNECTED hanya jika Groq mengembalikan teks tidak kosong."""
        model = model or self.settings.llm_model
        started = time.monotonic()
        try:
            r = self.complete([{"role": "user", "content": "Balas dengan satu kata saja: siap"}],
                              temperature=0, max_tokens=256, model=model)
        except LLMUnavailable as exc:
            res = ConnectionResult(exc.code, model, str(exc), exc.hint,
                                   int((time.monotonic() - started) * 1000))
            if exc.code == "MODEL_NOT_AVAILABLE":
                try:
                    res.suggestions = self.list_models()[:12]
                except LLMUnavailable:
                    pass
            return res
        extra = f" (reasoning tokens: {r.reasoning_tokens})" if r.reasoning_tokens else ""
        return ConnectionResult("CONNECTED", model, f"Groq merespons dalam {r.latency_ms} ms{extra}.", "",
                                r.latency_ms, r.finish_reason, r.text[:80])
