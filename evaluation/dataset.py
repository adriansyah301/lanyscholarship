"""Dataset evaluasi retrieval: pertanyaan + ground truth (dokumen & halaman) terverifikasi."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class EvalItem:
    id: int
    question: str
    ground_truth: list[dict] = field(default_factory=list)  # [{"document": "x.pdf", "pages": [3, 4]}]
    verified: bool = False
    notes: str = ""

    def units(self) -> list[tuple[str, int | None]]:
        out: list[tuple[str, int | None]] = []
        for gt in self.ground_truth:
            doc = gt.get("document", "")
            pages = gt.get("pages") or []
            if not doc:
                continue
            out.extend((doc, int(p)) for p in pages) if pages else out.append((doc, None))
        return out


class EvalDataset:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> list[EvalItem]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [EvalItem(**{k: v for k, v in r.items() if k in EvalItem.__dataclass_fields__}) for r in raw]

    def save(self, items: list[EvalItem]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(i) for i in items], indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, question: str, ground_truth: list[dict], verified: bool = False, notes: str = "") -> EvalItem:
        items = self.load()
        new = EvalItem(id=max([i.id for i in items], default=0) + 1, question=question.strip(),
                       ground_truth=ground_truth, verified=verified, notes=notes)
        items.append(new)
        self.save(items)
        return new

    def delete(self, item_id: int) -> None:
        self.save([i for i in self.load() if i.id != item_id])

    def usable(self) -> list[EvalItem]:
        """Hanya item terverifikasi dengan ground truth yang tidak kosong."""
        return [i for i in self.load() if i.verified and i.units()]
