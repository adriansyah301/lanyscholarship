"""Riwayat chat tersimpan di file JSON lokal."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path


class HistoryService:
    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def new_session(self, title: str = "") -> str:
        data = self._load()
        sid = uuid.uuid4().hex[:10]
        now = datetime.now().isoformat(timespec="seconds")
        data[sid] = {"id": sid, "title": title or "Percakapan baru", "created": now, "updated": now, "messages": []}
        self._save(data)
        return sid

    def append(self, session_id: str, role: str, content: str, sources: list[dict] | None = None,
               meta: dict | None = None) -> None:
        data = self._load()
        if session_id not in data:
            return
        s = data[session_id]
        s["messages"].append({"role": role, "content": content, "sources": sources or [],
                              "meta": meta or {}, "time": datetime.now().isoformat(timespec="seconds")})
        s["updated"] = s["messages"][-1]["time"]
        if role == "user" and s["title"] == "Percakapan baru":
            s["title"] = content[:60]
        self._save(data)

    def sessions(self, query: str = "") -> list[dict]:
        """Daftar sesi (terbaru dulu). query mencari pada judul dan isi pesan (huruf besar/kecil diabaikan)."""
        q = query.strip().lower()
        out = []
        for s in self._load().values():
            if q and q not in s["title"].lower() and not any(q in m["content"].lower() for m in s["messages"]):
                continue
            first_user = next((m["content"] for m in s["messages"] if m["role"] == "user"), "")
            out.append({"id": s["id"], "title": s["title"], "created": s["created"], "updated": s["updated"],
                        "n_messages": len(s["messages"]), "preview": first_user[:160]})
        return sorted(out, key=lambda s: s["updated"], reverse=True)

    def get(self, session_id: str) -> dict | None:
        return self._load().get(session_id)

    def delete(self, session_id: str) -> None:
        data = self._load()
        data.pop(session_id, None)
        self._save(data)

    def clear(self) -> None:
        self._save({})

    def export_markdown(self, session_id: str) -> str:
        s = self.get(session_id)
        if not s:
            return ""
        lines = [f"# {s['title']}", f"_Dibuat: {s['created']}_", ""]
        for m in s["messages"]:
            who = "Pengguna" if m["role"] == "user" else "LANY"
            lines += [f"**{who}** ({m['time']})", "", m["content"], ""]
            for src in m.get("sources", []):
                lines.append(f"- Sumber: {src.get('filename')} hlm. {src.get('page')}")
            lines.append("")
        return "\n".join(lines)
