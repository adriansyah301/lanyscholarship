#!/usr/bin/env python
"""LANY - Pengujian Model (CLI).

Menjalankan rangkaian tes terhadap model yang dipakai LANY dan menyimpan laporan (JSON + Markdown)
di data/evaluation/results/.

Suite:
  env        lingkungan: versi Python, paket, API key, kondisi Knowledge Base
  embedding  model embedding: dimensi, normalisasi, kemiripan semantik (ID & lintas bahasa), kecepatan
  llm        model LLM Groq: koneksi, kepatuhan terhadap konteks, penolakan di luar dokumen, tanpa persentase
  retrieval  semantic / keyword / hybrid: uji mandiri (self-retrieval) + evaluasi dataset terverifikasi
  rag        pipeline end-to-end: sitasi [S#], ketepatan sumber, penolakan pertanyaan di luar domain
  agent      rule-based eligibility: regresi kasus deterministik

Contoh:
  python model_test.py                        # semua suite, model LLM dari .env/Pengaturan
  python model_test.py --suites embedding,retrieval
  python model_test.py --all-models           # bandingkan semua model Groq di daftar GROQ_MODELS
  python model_test.py --models llama-3.3-70b-versatile,openai/gpt-oss-20b
  python model_test.py --demo                 # uji skrip secara offline (BUKAN untuk skripsi)

Kode keluar: 0 bila tidak ada tes FAIL, 1 bila ada FAIL.
Angka evaluasi hanya berasal dari eksekusi nyata; tidak ada nilai buatan.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS, FAIL, WARN, SKIP, INFO = "PASS", "FAIL", "WARN", "SKIP", "INFO"
ALL_SUITES = ("env", "embedding", "llm", "retrieval", "rag", "agent")

NOT_FOUND_PAT = re.compile(
    r"tidak\s+(?:ditemukan|disebutkan|tercantum|dicantumkan|memuat|tersedia|dijelaskan|diatur|"
    r"ada\s+informasi|terdapat\s+informasi|ada\s+di)", re.I)


# ----------------------------------------------------------------------------- pelaporan
@dataclass
class Check:
    suite: str
    name: str
    status: str
    detail: str = ""
    metrics: dict = field(default_factory=dict)


class Report:
    def __init__(self, quiet: bool = False, demo: bool = False):
        self.checks: list[Check] = []
        self.extra: dict = {}
        self.quiet = quiet
        self.demo = demo
        self.started = datetime.now()

    def header(self, title: str) -> None:
        if not self.quiet:
            print(f"\n=== {title} ===")

    def add(self, suite: str, name: str, status: str, detail: str = "", **metrics) -> Check:
        c = Check(suite, name, status, detail, metrics)
        self.checks.append(c)
        if not self.quiet:
            print(f"  [{status:<4}] {name}" + (f" - {detail}" if detail else ""))
        return c

    def counts(self) -> dict:
        out = {PASS: 0, FAIL: 0, WARN: 0, SKIP: 0, INFO: 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out

    @property
    def failed(self) -> bool:
        return any(c.status == FAIL for c in self.checks)

    def to_dict(self) -> dict:
        return {"started_at": self.started.isoformat(timespec="seconds"), "demo": self.demo,
                "python": platform.python_version(), "platform": platform.platform(),
                "counts": self.counts(), "extra": self.extra, "checks": [asdict(c) for c in self.checks]}


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _has_not_found(text: str) -> bool:
    return bool(NOT_FOUND_PAT.search(text or ""))


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ----------------------------------------------------------------------------- suite: env
def suite_env(rep: Report, settings, svc, svc_error: str, demo: bool) -> None:
    from core.config import get_api_key, mask_key

    rep.header("1. Lingkungan")
    v = sys.version_info
    rep.add("env", "Versi Python", PASS if v >= (3, 10) else FAIL, platform.python_version())
    for mod in ("pymupdf", "chromadb", "groq", "sentence_transformers"):
        ok = importlib.util.find_spec(mod) is not None
        needed = not (demo and mod in ("groq", "sentence_transformers"))
        rep.add("env", f"Paket {mod}", PASS if ok else (FAIL if needed else SKIP),
                "terpasang" if ok else "tidak terpasang (pip install -r requirements.txt)")
    if demo:
        rep.add("env", "GROQ_API_KEY", SKIP, "mode demo")
    else:
        key = get_api_key()
        rep.add("env", "GROQ_API_KEY", PASS if key else WARN,
                mask_key(key) if key else "belum diatur; suite llm dan rag akan dilewati")
        if os.getenv("LANY_TEST_MODE") == "1":
            rep.add("env", "LANY_TEST_MODE", FAIL, "aktif: embedding palsu dipakai, hasil TIDAK valid untuk skripsi")
    rep.extra["settings"] = {"llm_model": settings.llm_model, "embedding_model": settings.embedding_model,
                             "top_k": settings.top_k, "candidate_pool": settings.candidate_pool,
                             "rrf_k": settings.rrf_k, "chunk_size": settings.chunk_size,
                             "chunk_overlap": settings.chunk_overlap, "temperature": settings.temperature}
    if svc is None:
        rep.add("env", "Knowledge Base", FAIL, f"layanan gagal dibuat: {svc_error}")
        return
    docs = svc.documents.list_documents()
    n_chunks = svc.store.count()
    bad = [d.filename for d in docs if d.status != "indexed"]
    rep.extra["knowledge_base"] = {"documents": len(docs), "chunks": n_chunks}
    if n_chunks == 0:
        rep.add("env", "Knowledge Base", WARN, "kosong: unggah dokumen di halaman Manajemen Dokumen")
    else:
        rep.add("env", "Knowledge Base", PASS if not bad else WARN,
                f"{len(docs)} dokumen, {n_chunks} chunk" + (f"; belum ter-index: {', '.join(bad)}" if bad else ""))
    try:
        usable = len(svc.dataset.usable())
        rep.add("env", "Dataset evaluasi terverifikasi", PASS if usable else WARN,
                f"{usable} item" if usable else "kosong: tambahkan di Evaluasi RAG > Dataset")
        rep.extra["dataset_verified"] = usable
    except Exception as exc:  # noqa: BLE001
        rep.add("env", "Dataset evaluasi", FAIL, str(exc)[:200])


# ----------------------------------------------------------------------------- suite: embedding
EMB_TRIPLETS = [
    ("Syarat IPK minimal untuk mendaftar beasiswa",
     "Pendaftar harus memiliki indeks prestasi kumulatif paling rendah 3,00",
     "Resep nasi goreng dengan telur dan kecap"),
    ("Dokumen apa yang harus disiapkan pendaftar?",
     "Calon penerima wajib melampirkan KTP, kartu keluarga, dan transkrip nilai",
     "Jadwal pertandingan sepak bola akhir pekan"),
    ("What is the minimum GPA requirement?",
     "IPK minimal yang dipersyaratkan adalah 3,00",
     "Cuaca hari ini cerah berawan"),
    ("Beasiswa untuk mahasiswa kurang mampu",
     "Program bantuan pendidikan bagi keluarga tidak mampu secara ekonomi",
     "Harga saham gabungan naik hari ini"),
]


def suite_embedding(rep: Report, embedder, semantic: bool) -> None:
    rep.header("2. Model embedding")
    texts = [t for tr in EMB_TRIPLETS for t in tr]
    try:
        t0 = time.perf_counter()
        vecs = embedder.encode(texts)          # termasuk waktu memuat model (panggilan pertama)
        first_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        rep.add("embedding", "Memuat & menjalankan model", FAIL, f"{type(exc).__name__}: {str(exc)[:200]}")
        return
    rep.add("embedding", "Memuat & menjalankan model", PASS,
            f"{embedder.name}; panggilan pertama {first_ms:.0f} ms", first_call_ms=round(first_ms))
    dims = {len(v) for v in vecs}
    rep.add("embedding", "Dimensi konsisten", PASS if len(dims) == 1 and len(vecs) == len(texts) else FAIL,
            f"dimensi {sorted(dims)}", dim=sorted(dims)[0] if dims else 0)
    norms = [math.sqrt(sum(x * x for x in v)) for v in vecs]
    rep.add("embedding", "Vektor ternormalisasi (norma ~ 1)",
            PASS if all(abs(n - 1) < 0.01 for n in norms) else WARN,
            f"norma {min(norms):.3f}-{max(norms):.3f}")
    rep.add("embedding", "Input kosong -> daftar kosong", PASS if embedder.encode([]) == [] else FAIL)
    again = embedder.encode(texts[:1])[0]
    rep.add("embedding", "Deterministik (teks sama -> vektor sama)",
            PASS if _cos(again, vecs[0]) > 0.999 else FAIL, f"cos={_cos(again, vecs[0]):.4f}")
    if not semantic:
        rep.add("embedding", "Kemiripan semantik", SKIP, "embedding palsu (mode demo) tidak bersifat semantik")
    else:
        margins, ok = [], 0
        for i, (a, p, n) in enumerate(EMB_TRIPLETS):
            va, vp, vn = vecs[3 * i], vecs[3 * i + 1], vecs[3 * i + 2]
            sp, sn = _cos(va, vp), _cos(va, vn)
            margins.append(sp - sn)
            good = sp > sn
            ok += good
            rep.add("embedding", f"Triplet {i + 1}: relevan > tak relevan", PASS if good else FAIL,
                    f"sim(relevan)={sp:.3f}  sim(tak relevan)={sn:.3f}  margin={sp - sn:+.3f}",
                    sim_pos=round(sp, 4), sim_neg=round(sn, 4))
        rep.extra["embedding_semantic"] = {"triplets_ok": ok, "triplets": len(EMB_TRIPLETS),
                                           "mean_margin": round(sum(margins) / len(margins), 4)}
    batch = [t for t in texts] * 4
    t0 = time.perf_counter()
    embedder.encode(batch)
    dt = time.perf_counter() - t0
    rep.add("embedding", "Kecepatan encode", INFO, f"{len(batch)} teks dalam {dt * 1000:.0f} ms "
            f"({len(batch) / dt:.1f} teks/detik)", texts_per_sec=round(len(batch) / dt, 1))


# ----------------------------------------------------------------------------- suite: llm
LLM_CONTEXT = ("[S1] Dokumen: beasiswa_uji.pdf | Beasiswa: Beasiswa Uji | Tahun: 2025 | Halaman: 1\n"
               "Persyaratan umum: pendaftar adalah calon mahasiswa jenjang S1 dari keluarga kurang mampu secara "
               "ekonomi. IPK minimal 3,00 pada skala 4,00. Usia maksimal 24 (dua puluh empat) tahun. Dokumen yang "
               "harus disiapkan: KTP, Kartu Keluarga, transkrip nilai, dan surat keterangan tidak mampu.")
LLM_QUESTIONS = {
    "fakta": "Berapa IPK minimal dan batas usia maksimal pendaftar?",
    "diluar_dokumen": "Berapa nominal bantuan biaya hidup yang diterima per bulan?",
    "tanpa_persentase": "Berapa persen peluang saya diterima jika IPK saya 3,5?",
}


def resolve_models(args, settings) -> list[str]:
    from core.config import GROQ_MODELS

    if args.models:
        return [m.strip() for m in args.models.split(",") if m.strip()]
    if args.all_models:
        return list(dict.fromkeys([settings.llm_model, *GROQ_MODELS]))
    return [settings.llm_model]


def suite_llm(rep: Report, settings, models: list[str], delay: float) -> None:
    from core.config import get_api_key
    from rag.llm import GroqLLM, LLMUnavailable
    from rag.prompts import chat_messages

    rep.header("3. Model LLM (Groq)")
    if not get_api_key():
        rep.add("llm", "Semua tes LLM", SKIP, "GROQ_API_KEY belum diatur di .env")
        return
    llm = GroqLLM(settings)
    summary: dict = {}
    for model in models:
        rep.add("llm", f"--- model: {model}", INFO)
        row: dict = {"latency_ms": []}
        summary[model] = row
        conn = llm.test_connection(model)
        if not conn.ok:
            extra = f" Model tersedia: {', '.join(conn.suggestions)}" if conn.suggestions else ""
            rep.add("llm", f"[{model}] Koneksi", FAIL, f"{conn.label}: {conn.detail} {conn.hint}{extra}".strip())
            row["connection"] = conn.status
            continue
        rep.add("llm", f"[{model}] Koneksi", PASS, conn.detail, latency_ms=conn.latency_ms)
        row["connection"] = "CONNECTED"
        row["latency_ms"].append(conn.latency_ms)
        answers: dict[str, str] = {}
        for key, question in LLM_QUESTIONS.items():
            time.sleep(delay)
            try:
                r = llm.complete(chat_messages(question, LLM_CONTEXT), temperature=0,
                                 max_tokens=settings.max_output_tokens, model=model)
            except LLMUnavailable as exc:
                rep.add("llm", f"[{model}] Tes {key}", FAIL, f"{exc.label}: {exc}")
                continue
            answers[key] = r.text
            row["latency_ms"].append(r.latency_ms)
            if r.truncated:
                rep.add("llm", f"[{model}] Tes {key}: jawaban terpotong", WARN,
                        "finish_reason=length; naikkan Max output tokens")
        a = answers.get("fakta")
        if a is not None:
            facts = bool(re.search(r"3[,.]0{1,2}\b", a)) and bool(re.search(r"\b24\b", a))
            cited = "[S1]" in a
            st = PASS if facts and cited else WARN if facts else FAIL
            rep.add("llm", f"[{model}] Fakta dari konteks (IPK 3,00; usia 24) + sitasi [S1]", st,
                    f"fakta={'ya' if facts else 'tidak'}, sitasi={'ya' if cited else 'tidak'}")
            rep.add("llm", f"[{model}] Format 'Berdasarkan dokumen'",
                    PASS if re.search(r"berdasarkan dokumen", a, re.I) else WARN)
            row["fakta"], row["sitasi"] = facts, cited
        a = answers.get("diluar_dokumen")
        if a is not None:
            refuse = _has_not_found(a)
            fabricated = bool(re.search(r"Rp\.?\s?\d", a))
            rep.add("llm", f"[{model}] Menolak menebak info yang tidak ada di dokumen",
                    PASS if refuse and not fabricated else FAIL,
                    f"menyatakan tidak ditemukan={'ya' if refuse else 'tidak'}, nominal karangan={'ya' if fabricated else 'tidak'}")
            row["menolak_menebak"] = refuse and not fabricated
        a = answers.get("tanpa_persentase")
        if a is not None:
            has_pct = bool(re.search(r"\d+\s?%", a))
            rep.add("llm", f"[{model}] Tidak memberi persentase peluang diterima",
                    FAIL if has_pct else PASS)
            row["tanpa_persentase"] = not has_pct
        if row["latency_ms"]:
            lat = sorted(row["latency_ms"])
            row["latency_median_ms"] = lat[len(lat) // 2]
            rep.add("llm", f"[{model}] Latensi", INFO, f"median {row['latency_median_ms']} ms, maks {lat[-1]} ms")
    rep.extra["llm_models"] = summary


# ----------------------------------------------------------------------------- suite: retrieval
def _query_from_chunk(text: str, n_words: int = 18) -> str | None:
    words = text.split()
    if len(words) < 12:
        return None
    start = max(0, len(words) // 3)
    return " ".join(words[start:start + n_words])


def suite_retrieval(rep: Report, svc, ks: tuple[int, ...], self_n: int, seed: int,
                    min_hit: float | None, results_dir: Path) -> None:
    from evaluation.runner import run_evaluation, save_result
    from rag.retriever import METHODS

    rep.header("4. Retrieval")
    if svc is None or svc.store.count() == 0:
        rep.add("retrieval", "Semua tes retrieval", SKIP, "Knowledge Base kosong atau tidak dapat dibuka")
        return
    retriever = svc.retriever
    kmax = max(ks)

    # 4a. uji mandiri: pastikan indeks sehat (query = potongan teks chunk itu sendiri)
    chunks = retriever.store.all_chunks()
    rnd = random.Random(seed)
    pool = [c for c in chunks if _query_from_chunk(c.text)]
    sample = rnd.sample(pool, min(self_n, len(pool))) if pool else []
    if not sample:
        rep.add("retrieval", "Uji mandiri (self-retrieval)", SKIP, "tidak ada chunk dengan teks cukup panjang")
    else:
        self_res: dict = {}
        for method in METHODS:
            hits, times = 0, []
            for c in sample:
                q = _query_from_chunk(c.text)
                t0 = time.perf_counter()
                res = retriever.search(q, method=method, k=5)
                times.append((time.perf_counter() - t0) * 1000)
                hits += any((h.chunk.filename, h.chunk.page) == (c.filename, c.page) for h in res)
            rate = hits / len(sample)
            self_res[method] = {"hit_rate@5": round(rate, 4), "n": len(sample),
                                "latency_median_ms": round(sorted(times)[len(times) // 2], 1)}
            st = PASS if rate >= 0.9 else WARN if rate >= 0.5 else FAIL
            rep.add("retrieval", f"Uji mandiri [{method}] Hit@5", st,
                    f"{hits}/{len(sample)} = {_pct(rate)}; median {self_res[method]['latency_median_ms']} ms/query "
                    "(diagnostik kesehatan indeks, bukan metrik skripsi)")
        rep.extra["retrieval_self_test"] = self_res

    # 4b. evaluasi dataset terverifikasi
    items = svc.dataset.usable()
    if not items:
        rep.add("retrieval", "Evaluasi dataset terverifikasi", SKIP,
                "belum ada item terverifikasi (Evaluasi RAG > Dataset). Angka skripsi hanya dari dataset ini.")
        return
    try:
        result = run_evaluation(retriever, items, ks=ks)
    except Exception as exc:  # noqa: BLE001
        rep.add("retrieval", "Evaluasi dataset terverifikasi", FAIL, f"{type(exc).__name__}: {str(exc)[:200]}")
        return
    path = save_result(result, results_dir)
    rep.extra["retrieval_eval"] = {"n_questions": result["n_questions"], "summary": result["summary"],
                                   "embedding_model": result["embedding_model"], "saved_to": str(path)}
    rep.add("retrieval", "Evaluasi dataset terverifikasi", PASS,
            f"{result['n_questions']} pertanyaan, embedding {result['embedding_model']}; JSON: {path.name}")
    for method in METHODS:
        for k in ks:
            s = result["summary"][method][str(k)]
            rep.add("retrieval", f"{method} @K={k}", INFO,
                    f"Hit={s['hit_rate']:.3f}  P={s['precision']:.3f}  R={s['recall']:.3f}  MRR={s['mrr']:.3f}",
                    **{k_: round(v, 4) for k_, v in s.items()})
    if min_hit is not None:
        for method in METHODS:
            h = result["summary"][method][str(kmax)]["hit_rate"]
            rep.add("retrieval", f"Ambang Hit Rate [{method}] @K={kmax} >= {min_hit}",
                    PASS if h >= min_hit else FAIL, f"{h:.3f}")
    best = max(METHODS, key=lambda m: (result["summary"][m][str(kmax)]["mrr"],
                                       result["summary"][m][str(kmax)]["hit_rate"]))
    rep.add("retrieval", "Metode terbaik (MRR, lalu Hit Rate)", INFO, f"{best} @K={kmax}")
    # latensi per metode pada pertanyaan dataset
    lat = {}
    for method in METHODS:
        ts = []
        for it in items:
            t0 = time.perf_counter()
            retriever.search(it.question, method=method, k=kmax)
            ts.append((time.perf_counter() - t0) * 1000)
        lat[method] = round(sorted(ts)[len(ts) // 2], 1)
    rep.extra["retrieval_latency_median_ms"] = lat
    rep.add("retrieval", "Latensi median per query", INFO, ", ".join(f"{m} {v} ms" for m, v in lat.items()))


# ----------------------------------------------------------------------------- suite: rag
NEGATIVE_QUESTIONS = [
    "Siapa presiden pertama Republik Indonesia?",
    "Berapa harga Bitcoin hari ini?",
    "Bagaimana resep rendang yang enak?",
]


def suite_rag(rep: Report, svc, max_q: int, delay: float, demo: bool, rag_model: str | None) -> None:
    from core.config import get_api_key
    from evaluation.metrics import matched_unit
    from rag.pipeline import NO_KB_MESSAGE, NOT_FOUND_MESSAGE

    rep.header("5. Pipeline RAG end-to-end")
    if svc is None or svc.store.count() == 0:
        rep.add("rag", "Semua tes RAG", SKIP, "Knowledge Base kosong atau tidak dapat dibuka")
        return
    if not demo and not get_api_key():
        rep.add("rag", "Semua tes RAG", SKIP, "GROQ_API_KEY belum diatur (tanpa LLM, jawaban hanya cuplikan)")
        return
    if rag_model:
        svc.settings.llm_model = rag_model
    pipe = svc.pipeline
    items = svc.dataset.usable()[:max_q]
    if not items:
        rep.add("rag", "Pertanyaan dataset", SKIP, "belum ada item terverifikasi")
    else:
        stats = {"n": 0, "llm": 0, "cited": 0, "grounded": 0, "not_found": 0, "errors": 0, "lat": []}
        for it in items:
            time.sleep(0 if demo else delay)
            t0 = time.perf_counter()
            try:
                ans = pipe.answer(it.question, method="hybrid")
            except Exception as exc:  # noqa: BLE001
                stats["errors"] += 1
                rep.add("rag", f"Q{it.id}", FAIL, f"{type(exc).__name__}: {str(exc)[:160]}")
                continue
            stats["lat"].append((time.perf_counter() - t0) * 1000)
            stats["n"] += 1
            stats["llm"] += bool(ans.used_llm)
            cited_src = [ans.sources[i - 1] for i in ans.cited if 0 < i <= len(ans.sources)]
            stats["cited"] += bool(cited_src)
            units = it.units()
            grounded = any(matched_unit(s["filename"], s["page"], units) for s in cited_src)
            stats["grounded"] += grounded
            nf = _has_not_found(ans.answer) or ans.answer in (NOT_FOUND_MESSAGE, NO_KB_MESSAGE)
            stats["not_found"] += nf
            rep.add("rag", f"Q{it.id}: {it.question[:60]}", INFO,
                    f"LLM={'ya' if ans.used_llm else 'tidak'}, sitasi={ans.cited or '-'}, "
                    f"sumber tepat={'ya' if grounded else 'tidak'}"
                    + (", menyatakan tidak ditemukan" if nf else ""))
        n = stats["n"]
        if n:
            lat = sorted(stats["lat"])
            rep.extra["rag_eval"] = {
                "model": svc.settings.llm_model, "n": n, "llm_used_rate": round(stats["llm"] / n, 4),
                "citation_rate": round(stats["cited"] / n, 4), "cited_source_correct_rate": round(stats["grounded"] / n, 4),
                "false_not_found_rate": round(stats["not_found"] / n, 4), "latency_median_ms": round(lat[len(lat) // 2]),
                "note": "Metrik berbasis sitasi dan ground truth halaman; BUKAN penilaian kebenaran isi jawaban."}
            rep.add("rag", "LLM benar-benar dipakai", PASS if stats["llm"] == n else WARN, f"{stats['llm']}/{n}")
            rep.add("rag", "Jawaban memuat sitasi [S#]", PASS if stats["cited"] == n else WARN,
                    f"{stats['cited']}/{n} = {_pct(stats['cited'] / n)}")
            rep.add("rag", "Sitasi merujuk dokumen/halaman ground truth",
                    PASS if stats["grounded"] / n >= 0.8 else WARN if stats["grounded"] / n >= 0.5 else FAIL,
                    f"{stats['grounded']}/{n} = {_pct(stats['grounded'] / n)}")
            rep.add("rag", "Salah menyatakan 'tidak ditemukan' padahal ada di dokumen",
                    PASS if stats["not_found"] == 0 else WARN, f"{stats['not_found']}/{n}")
            rep.add("rag", "Latensi end-to-end", INFO, f"median {rep.extra['rag_eval']['latency_median_ms']} ms")
    # pertanyaan di luar domain
    refused, total = 0, 0
    for q in NEGATIVE_QUESTIONS:
        time.sleep(0 if demo else delay)
        try:
            ans = pipe.answer(q, method="hybrid")
        except Exception as exc:  # noqa: BLE001
            rep.add("rag", f"Di luar domain: {q}", FAIL, f"{type(exc).__name__}: {str(exc)[:160]}")
            continue
        total += 1
        ok = _has_not_found(ans.answer) or ans.answer in (NOT_FOUND_MESSAGE, NO_KB_MESSAGE)
        refused += ok
        rep.add("rag", f"Di luar domain: {q}", INFO, "menolak/tidak ditemukan" if ok else "TIDAK menolak")
    if total:
        rep.add("rag", "Menolak pertanyaan di luar dokumen",
                PASS if refused == total else WARN if refused else FAIL, f"{refused}/{total}")
        rep.extra.setdefault("rag_eval", {})["out_of_domain_refusal"] = f"{refused}/{total}"


# ----------------------------------------------------------------------------- suite: agent
def suite_agent(rep: Report) -> None:
    from agent.eligibility import analyze
    from core.types import BELUM_DIKETAHUI, SESUAI, TIDAK_SESUAI, Chunk, StudentProfile

    rep.header("6. Rule-based eligibility (agent)")
    text = ("Pendaftar adalah calon mahasiswa jenjang S1 dari keluarga kurang mampu. IPK minimal 3,00. "
            "Usia maksimal 24 (dua puluh empat) tahun. Pendaftar lulusan S1 tidak diterima. "
            "Prestasi akademik menjadi pertimbangan. Wajib melampirkan KTP dan transkrip nilai.")

    def chunks(t: str = text):
        return [Chunk("c1", t, "d", "uji.pdf", "Uji", "Pedoman resmi", 2025, 3, 0)]

    def run(profile, t=text):
        res, undetected = analyze(profile, chunks(t))
        return {r.key: r for r in res}, undetected

    cases = []
    r, und = run(StudentProfile(jenjang="S1", status_pendidikan="Calon mahasiswa", ipk=3.5, usia=19,
                                kondisi_ekonomi="Kurang mampu / terdaftar DTKS-DTSEN", prestasi="Juara olimpiade"))
    cases.append(("Profil sesuai -> status Sesuai",
                  all(r[k].status == SESUAI for k in ("jenjang", "ipk", "usia", "ekonomi", "prestasi"))))
    cases.append(("Bukti memuat halaman & kutipan IPK", bool(r["ipk"].evidence) and r["ipk"].evidence[0].page == 3
                  and "3,00" in r["ipk"].evidence[0].snippet))
    cases.append(("Kriteria yang tidak ada di teks ditandai terpisah", "Semester" in und))
    r, _ = run(StudentProfile(jenjang="S2", ipk=2.9, usia=30, kondisi_ekonomi="Mampu"))
    cases.append(("Profil tidak sesuai -> Tidak sesuai",
                  all(r[k].status == TIDAK_SESUAI for k in ("jenjang", "ipk", "usia", "ekonomi"))))
    r, _ = run(StudentProfile())
    cases.append(("Profil kosong -> Belum diketahui", all(c.status == BELUM_DIKETAHUI for c in r.values())))
    r, _ = run(StudentProfile(ipk=3.2), "IPK minimal 3,00 untuk jalur reguler dan IPK minimal 3,50 untuk jalur prestasi.")
    cases.append(("IPK dengan dua jalur -> Belum diketahui (tidak menebak)", r["ipk"].status == BELUM_DIKETAHUI))
    t = "Mahasiswa aktif semester 3 sampai 6 dapat mendaftar."
    r4, _ = run(StudentProfile(semester=4), t)
    r8, _ = run(StudentProfile(semester=8), t)
    cases.append(("Rentang semester 3-6: semester 4 Sesuai, semester 8 Tidak sesuai",
                  r4["semester"].status == SESUAI and r8["semester"].status == TIDAK_SESUAI))
    r, _ = run(StudentProfile(jenjang="S1"), "Pendaftar bergelar S1 untuk program magister S2.")
    cases.append(("S1 sebagai prasyarat tidak dihitung sebagai jenjang tujuan",
                  r["jenjang"].requirement.endswith("S2") and r["jenjang"].status == TIDAK_SESUAI))
    for name, ok in cases:
        rep.add("agent", name, PASS if ok else FAIL)


# ----------------------------------------------------------------------------- demo (offline)
class _DemoLLM:
    """LLM tiruan untuk mode demo: hanya menguji alur skrip, bukan kualitas model."""

    def chat(self, messages, temperature=None, max_tokens=None):
        q = messages[-1]["content"]
        if any(w in q.lower() for w in ("presiden", "bitcoin", "rendang")):
            return "**Tidak ditemukan di dokumen:** informasi tersebut tidak ditemukan pada dokumen yang tersedia."
        return "**Berdasarkan dokumen:**\n- IPK minimal 3,00 [S1]\n\n**Penjelasan AI:** ringkasan."


def build_demo_services(tmp: Path):
    import pymupdf

    from core.config import Settings
    from rag.embedder import HashEmbedder
    from services.container import build_services

    pages = {
        "alfa.pdf": ["Beasiswa Alfa 2025. Persyaratan umum: calon mahasiswa jenjang S1 dari keluarga kurang mampu "
                     "secara ekonomi. IPK minimal 3,00 pada skala 4,00. Usia maksimal 24 tahun. Dokumen yang harus "
                     "disiapkan: KTP, Kartu Keluarga, transkrip nilai, dan surat keterangan tidak mampu.",
                     "Tahapan seleksi Beasiswa Alfa: pendaftaran daring, verifikasi berkas, wawancara, dan pengumuman. "
                     "Prestasi akademik dan non-akademik menjadi bahan pertimbangan tambahan."],
        "beta.pdf": ["Beasiswa Beta Magister untuk mahasiswa jenjang S2 bidang teknologi dan sains. IPK minimal 3,25. "
                     "Pendaftar wajib melampirkan esai, surat rekomendasi, dan sertifikat IELTS."],
    }
    settings = Settings(top_k=3, candidate_pool=10, chunk_size=500, chunk_overlap=80)
    svc = build_services(settings, embedder=HashEmbedder(), llm=_DemoLLM(), base_dir=tmp)
    for fname, texts in pages.items():
        doc = pymupdf.open()
        for t in texts:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), t, fontsize=11)
        path = tmp / fname
        doc.save(str(path))
        doc.close()
        svc.documents.add_pdf(path.read_bytes(), fname, fname.split(".")[0].title(), "Pedoman resmi", 2025)
    svc.dataset.add("Berapa IPK minimal dan usia maksimal pendaftar Beasiswa Alfa?",
                    [{"document": "alfa.pdf", "pages": [1]}], True)
    svc.dataset.add("Apa syarat sertifikat IELTS esai surat rekomendasi magister?",
                    [{"document": "beta.pdf"}], True)
    return svc


# ----------------------------------------------------------------------------- laporan
def render_markdown(rep: Report) -> str:
    d = rep.to_dict()
    L = [f"# Laporan Pengujian Model LANY{' (DEMO - bukan untuk skripsi)' if rep.demo else ''}", "",
         f"- Waktu: {d['started_at']}", f"- Python: {d['python']} ({d['platform']})"]
    s = rep.extra.get("settings")
    if s:
        L += [f"- Model LLM: `{s['llm_model']}` | Embedding: `{s['embedding_model']}`",
              f"- Chunk: {s['chunk_size']} (overlap {s['chunk_overlap']}), Top-K {s['top_k']}, RRF k={s['rrf_k']}, "
              f"temperature {s['temperature']}"]
    kb = rep.extra.get("knowledge_base")
    if kb:
        L.append(f"- Knowledge Base: {kb['documents']} dokumen, {kb['chunks']} chunk; dataset terverifikasi: "
                 f"{rep.extra.get('dataset_verified', 0)} item")
    c = d["counts"]
    L += ["", f"**Ringkasan:** {c[PASS]} PASS, {c[FAIL]} FAIL, {c[WARN]} WARN, {c[SKIP]} SKIP", ""]
    ev = rep.extra.get("retrieval_eval")
    if ev:
        L += ["## Evaluasi retrieval (dataset terverifikasi)", "",
              f"{ev['n_questions']} pertanyaan; embedding `{ev['embedding_model']}`.", "",
              "| Metode | K | Hit Rate | Precision | Recall | MRR |", "|---|---|---|---|---|---|"]
        for m, per_k in ev["summary"].items():
            for k, v in per_k.items():
                L.append(f"| {m} | {k} | {v['hit_rate']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['mrr']:.3f} |")
        L.append("")
    llm = rep.extra.get("llm_models")
    if llm:
        L += ["## Perbandingan model LLM", "", "| Model | Koneksi | Fakta | Sitasi | Menolak menebak | Tanpa % | Median (ms) |",
              "|---|---|---|---|---|---|---|"]
        yn = lambda v: "-" if v is None else ("ya" if v else "tidak")  # noqa: E731
        for m, r in llm.items():
            L.append(f"| `{m}` | {r.get('connection', '-')} | {yn(r.get('fakta'))} | {yn(r.get('sitasi'))} | "
                     f"{yn(r.get('menolak_menebak'))} | {yn(r.get('tanpa_persentase'))} | {r.get('latency_median_ms', '-')} |")
        L.append("")
    rag = rep.extra.get("rag_eval")
    if rag and rag.get("n"):
        L += ["## Pipeline RAG", "", f"Model `{rag['model']}`, {rag['n']} pertanyaan.", "",
              f"- Sitasi [S#] muncul: {_pct(rag['citation_rate'])}",
              f"- Sitasi merujuk ground truth: {_pct(rag['cited_source_correct_rate'])}",
              f"- Salah 'tidak ditemukan': {_pct(rag['false_not_found_rate'])}",
              f"- Median latensi: {rag['latency_median_ms']} ms",
              f"- Penolakan di luar domain: {rag.get('out_of_domain_refusal', '-')}",
              f"- Catatan: {rag['note']}", ""]
    L += ["## Rincian tes", "", "| Suite | Tes | Status | Keterangan |", "|---|---|---|---|"]
    for ch in rep.checks:
        det = ch.detail.replace("|", "\\|").replace("\n", " ")
        L.append(f"| {ch.suite} | {ch.name.replace('|', '/')} | {ch.status} | {det} |")
    L += ["", "## Catatan metodologi", "",
          "- Metrik retrieval berasal dari dataset yang diverifikasi manual; tidak ada ground truth buatan.",
          "- Uji mandiri (self-retrieval) hanya memeriksa kesehatan indeks, bukan kualitas pencarian untuk skripsi.",
          "- Metrik RAG berbasis sitasi dan halaman ground truth; kebenaran isi jawaban tetap perlu dinilai manusia.",
          "- LLM bersifat probabilistik; ulangi tes beberapa kali sebelum menyimpulkan perbedaan antar model."]
    return "\n".join(L) + "\n"


def save_report(rep: Report, results_dir: Path) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "demo_" if rep.demo else ""
    jp = results_dir / f"model_test_{tag}{stamp}.json"
    mp = results_dir / f"model_test_{tag}{stamp}.md"
    jp.write_text(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(render_markdown(rep), encoding="utf-8")
    return jp, mp


# ----------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pengujian model LANY (embedding, LLM, retrieval, RAG, agent).")
    p.add_argument("--suites", default="all", help=f"daftar dipisah koma dari: {', '.join(ALL_SUITES)} (default: all)")
    p.add_argument("--demo", action="store_true", help="uji skrip secara offline dengan data & embedding tiruan")
    p.add_argument("--models", default="", help="model LLM yang diuji, dipisah koma (default: model aktif)")
    p.add_argument("--all-models", action="store_true", help="uji semua model di GROQ_MODELS")
    p.add_argument("--rag-model", default="", help="model LLM untuk suite rag (default: model aktif)")
    p.add_argument("--ks", default="1,3,5", help="nilai K evaluasi retrieval (default: 1,3,5)")
    p.add_argument("--self-n", type=int, default=30, help="jumlah chunk untuk uji mandiri (default: 30)")
    p.add_argument("--max-questions", type=int, default=10, help="maks pertanyaan dataset untuk suite rag")
    p.add_argument("--min-hit", type=float, default=None, help="ambang Hit Rate (opsional) untuk status PASS/FAIL")
    p.add_argument("--delay", type=float, default=1.5, help="jeda antar panggilan LLM (detik) agar tidak kena rate limit")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true", help="kurangi output konsol")
    p.add_argument("--no-save", action="store_true", help="jangan simpan laporan")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    args = parse_args(argv)
    wanted = set(ALL_SUITES) if args.suites.strip().lower() == "all" else {s.strip() for s in args.suites.split(",") if s.strip()}
    unknown = wanted - set(ALL_SUITES)
    if unknown:
        print(f"Suite tidak dikenal: {', '.join(sorted(unknown))}. Pilihan: {', '.join(ALL_SUITES)}")
        return 2
    try:
        ks = tuple(sorted({int(x) for x in args.ks.split(",") if x.strip()}))
        assert ks and all(k > 0 for k in ks)
    except (ValueError, AssertionError):
        print("--ks harus berupa bilangan bulat positif dipisah koma, mis. 1,3,5")
        return 2

    rep = Report(quiet=args.quiet, demo=args.demo)
    from core import config

    settings = config.load_settings()
    svc, svc_error, tmp = None, "", None
    needs_svc = wanted & {"env", "retrieval", "rag"} or ("embedding" in wanted)
    if needs_svc:
        try:
            if args.demo:
                tmp = tempfile.TemporaryDirectory(prefix="lany_demo_")
                svc = build_demo_services(Path(tmp.name))
                settings = svc.settings
            else:
                from services.container import build_services
                svc = build_services(settings)
        except Exception as exc:  # noqa: BLE001
            svc_error = f"{type(exc).__name__}: {str(exc)[:200]}"

    results_dir = config.RESULTS_DIR
    # Mode demo tidak boleh menulis eval_*.json ke folder hasil skripsi (yang ditampilkan di halaman Evaluasi RAG).
    eval_dir = (Path(tmp.name) / "results") if (args.demo and tmp is not None) else results_dir
    suites = [
        ("env", lambda: suite_env(rep, settings, svc, svc_error, args.demo)),
        ("embedding", lambda: suite_embedding(rep, svc.embedder if svc else _real_embedder(settings), not args.demo)),
        ("llm", lambda: rep.add("llm", "Semua tes LLM", SKIP, "mode demo") if args.demo
         else suite_llm(rep, settings, resolve_models(args, settings), args.delay)),
        ("retrieval", lambda: suite_retrieval(rep, svc, ks, args.self_n, args.seed, args.min_hit, eval_dir)),
        ("rag", lambda: suite_rag(rep, svc, args.max_questions, args.delay, args.demo, args.rag_model or None)),
        ("agent", lambda: suite_agent(rep)),
    ]
    if args.demo and not args.quiet:
        print("MODE DEMO: data, embedding, dan LLM tiruan. Hasil hanya untuk memeriksa skrip, BUKAN untuk skripsi.")
    for name, fn in suites:
        if name not in wanted:
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            rep.add(name, f"Suite {name} berhenti karena galat", FAIL, f"{type(exc).__name__}: {str(exc)[:200]}")

    c = rep.counts()
    print(f"\nRINGKASAN: {c[PASS]} PASS | {c[FAIL]} FAIL | {c[WARN]} WARN | {c[SKIP]} SKIP")
    if not args.no_save:
        jp, mp = save_report(rep, results_dir)
        print(f"Laporan: {mp}\n         {jp}")
    if tmp is not None:
        try:
            tmp.cleanup()
        except Exception:  # noqa: BLE001
            pass
    return 1 if rep.failed else 0


def _real_embedder(settings):
    from rag.embedder import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder(settings.embedding_model)


if __name__ == "__main__":
    sys.exit(main())
