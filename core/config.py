"""Konfigurasi terpusat LANY.

Nilai rahasia (API key) hanya dibaca dari .env. Pengaturan non-rahasia dapat
diubah di halaman Pengaturan dan disimpan di data/settings.json.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, fields
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_file() -> None:
    """Muat .env. Nilai tidak kosong di .env menimpa variabel lingkungan lama (mencegah API key basi
    dari sesi/terminal sebelumnya); nilai kosong tidak menghapus variabel yang sudah ada."""
    for key, value in dotenv_values(BASE_DIR / ".env").items():
        if value and value.strip():
            os.environ[key] = value.strip().strip('"').strip("'")


_load_env_file()

APP_NAME = "LANY"
APP_TAGLINE = "Scholarship Intelligence Platform"
APP_VERSION = "2.1.0"
PROVIDER = "Groq"

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
REGISTRY_FILE = DOCUMENTS_DIR / "registry.json"
EVALUATION_DIR = BASE_DIR / "data" / "evaluation"
DATASET_FILE = EVALUATION_DIR / "eval_dataset.json"
RESULTS_DIR = EVALUATION_DIR / "results"
HISTORY_FILE = BASE_DIR / "storage" / "history" / "chat_history.json"
PROFILE_FILE = BASE_DIR / "storage" / "profile.json"
SETTINGS_FILE = BASE_DIR / "data" / "settings.json"
BACKUP_DIR = BASE_DIR / "data" / "backups"
LOGS_DIR = BASE_DIR / "logs"

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]

DOCUMENT_CATEGORIES = [
    "Pedoman resmi",
    "Persyaratan pendaftaran",
    "Kriteria penerima",
    "Panduan dokumen",
    "Ketentuan akademik",
    "Informasi program",
    "Tahapan seleksi",
    "Lainnya",
]


@dataclass
class Settings:
    llm_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    chroma_dir: str = "database/chromadb"
    collection_name: str = "lany_scholarship_docs"
    top_k: int = 5
    candidate_pool: int = 20
    rrf_k: int = 60
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_context_chars: int = 7000
    max_upload_mb: int = 25
    temperature: float = 0.1
    llm_timeout: int = 40
    max_output_tokens: int = 2048
    reasoning_effort: str = "low"   # hanya dipakai model reasoning (mis. gpt-oss): low | medium | high

    @property
    def chroma_path(self) -> Path:
        p = Path(self.chroma_dir)
        return p if p.is_absolute() else BASE_DIR / p


def _env_overrides() -> dict:
    mapping = {
        "llm_model": os.getenv("LLM_MODEL"),
        "embedding_model": os.getenv("EMBEDDING_MODEL"),
        "chroma_dir": os.getenv("CHROMA_DIR"),
        "collection_name": os.getenv("CHROMA_COLLECTION"),
    }
    return {k: v for k, v in mapping.items() if v}


def baseline_settings() -> Settings:
    """Nilai dasar: default kode, ditimpa .env. (Tanpa settings.json.)"""
    values = asdict(Settings())
    values.update(_env_overrides())
    return _typed(values)


def _typed(values: dict) -> Settings:
    casts = {"int": int, "float": float, "str": str}
    out = {}
    for f in fields(Settings):
        default = getattr(Settings(), f.name)
        try:
            out[f.name] = casts.get(str(f.type), str)(values.get(f.name, default))
        except (TypeError, ValueError):
            out[f.name] = default
    return Settings(**out)


def _read_overrides(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {k: v for k, v in raw.items() if k in Settings.__dataclass_fields__} if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        logging.getLogger(__name__).warning("settings.json rusak, diabaikan (file asli tidak diubah).")
        return {}


def load_settings(settings_file: Path | None = None) -> Settings:
    """Prioritas: default kode < .env < data/settings.json (override yang disimpan lewat halaman Pengaturan)."""
    values = asdict(baseline_settings())
    values.update(_read_overrides(settings_file or SETTINGS_FILE))
    return _typed(values)


def settings_sources(settings_file: Path | None = None) -> dict[str, str]:
    """Asal nilai tiap pengaturan: 'default' | '.env' | 'settings.json'."""
    env = _env_overrides()
    saved = _read_overrides(settings_file or SETTINGS_FILE)
    return {f.name: ("settings.json" if f.name in saved else ".env" if f.name in env else "default")
            for f in fields(Settings)}


def backup_file(path: Path) -> Path | None:
    if not path.exists():
        return None
    from datetime import datetime
    dest_dir = path.parent / "backups"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}"
    dest.write_bytes(path.read_bytes())
    return dest


def save_settings(settings: Settings, settings_file: Path | None = None) -> None:
    """Simpan HANYA nilai yang berbeda dari baseline (default+.env), sehingga perubahan .env tetap berlaku
    untuk pengaturan yang tidak diubah. File lama dicadangkan, penulisan atomik."""
    path = settings_file or SETTINGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    base = asdict(baseline_settings())
    diff = {k: v for k, v in asdict(settings).items() if v != base[k]}
    backup_file(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(diff, indent=2), encoding="utf-8")
    tmp.replace(path)


def reset_settings(settings_file: Path | None = None) -> Path | None:
    """Hapus override (setelah dicadangkan). Mengembalikan lokasi backup."""
    path = settings_file or SETTINGS_FILE
    bak = backup_file(path)
    path.unlink(missing_ok=True)
    return bak


def get_api_key() -> str | None:
    key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    if not key or key.lower().startswith(("isi_", "your_", "isi ")):
        return None
    return key


def mask_key(key: str | None) -> str:
    if not key:
        return "(belum diatur)"
    return f"{key[:4]}…{key[-3:]}" if len(key) > 10 else "****"


class _SecretFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = re.sub(r"gsk_[A-Za-z0-9]+", "gsk_***", str(record.msg))
        return True


def ensure_directories() -> None:
    for d in (DOCUMENTS_DIR, EVALUATION_DIR, RESULTS_DIR, HISTORY_FILE.parent, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_logging() -> None:
    ensure_directories()
    root = logging.getLogger()
    if any(getattr(h, "_lany", False) for h in root.handlers):
        return
    handler = RotatingFileHandler(LOGS_DIR / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler._lany = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(_SecretFilter())
    root.addHandler(handler)
    root.setLevel(logging.INFO)
