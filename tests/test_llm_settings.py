import json
from types import SimpleNamespace as NS

import groq
import httpx
import pytest

from core import config
from core.config import Settings
from rag.llm import GroqLLM, LLMUnavailable, is_reasoning_model, llm_complete
from rag.pipeline import RAGPipeline

REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
KEY = "gsk_TESTSECRETKEY1234567890"


def api_err(cls, status, message, headers=None):
    body = {"error": {"message": message}}
    return cls(message, response=httpx.Response(status, request=REQ, headers=headers or {}, json=body), body=body)


def reply(text, finish="stop", reasoning=None):
    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)],
              usage=NS(completion_tokens=7, completion_tokens_details=NS(reasoning_tokens=reasoning)))


class FakeClient:
    def __init__(self, script, models=None):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=NS(create=self._create))
        self.models = NS(list=lambda: NS(data=[NS(id=m) for m in (models or [])]))

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)


def llm_with(client, model="llama-3.3-70b-versatile", **kw):
    return GroqLLM(Settings(llm_model=model, **kw), client_factory=lambda k: client)


def test_success_uses_max_completion_tokens_and_model_params():
    c = FakeClient([reply("halo")])
    r = llm_with(c).complete([{"role": "user", "content": "x"}])
    assert r.text == "halo" and not r.truncated
    kw = c.calls[0]
    assert kw["max_completion_tokens"] == 2048 and "max_tokens" not in kw and "reasoning_effort" not in kw

    c2 = FakeClient([reply("ok")])
    llm_with(c2, "openai/gpt-oss-120b", reasoning_effort="low").complete([{"role": "user", "content": "x"}])
    assert c2.calls[0]["reasoning_effort"] == "low" and is_reasoning_model("openai/gpt-oss-120b")


def test_empty_with_length_retries_with_bigger_budget():
    c = FakeClient([reply("", "length", 2048), reply("jawaban", "stop", 1000)])
    r = llm_with(c, "openai/gpt-oss-120b").complete([{"role": "user", "content": "x"}])
    assert r.text == "jawaban" and r.attempts == 2
    assert [k["max_completion_tokens"] for k in c.calls] == [2048, 4096]


def test_empty_with_length_gives_up_with_clear_error():
    c = FakeClient([reply("", "length")] * 3)
    with pytest.raises(LLMUnavailable) as e:
        llm_with(c, "openai/gpt-oss-120b").complete([{"role": "user", "content": "x"}])
    assert e.value.code == "EMPTY_RESPONSE" and "finish_reason=length" in str(e.value) and "reasoning" in e.value.hint.lower()


def test_truncated_but_nonempty_is_returned_flagged():
    r = llm_with(FakeClient([reply("potongan...", "length")])).complete([{"role": "user", "content": "x"}])
    assert r.truncated and r.text == "potongan..."


def test_plain_empty_response_and_think_tags_stripped():
    with pytest.raises(LLMUnavailable) as e:
        llm_with(FakeClient([reply("   ", "stop")])).complete([{"role": "user", "content": "x"}])
    assert e.value.code == "EMPTY_RESPONSE"
    r = llm_with(FakeClient([reply("<think>mikir</think>Jawaban akhir")])).complete([{"role": "user", "content": "x"}])
    assert r.text == "Jawaban akhir"


def test_unsupported_reasoning_param_retries_without_it():
    err = api_err(groq.BadRequestError, 400, "reasoning_effort is not supported with this model")
    c = FakeClient([err, reply("ok")])
    r = llm_with(c, "openai/gpt-oss-20b").complete([{"role": "user", "content": "x"}])
    assert r.text == "ok" and "reasoning_effort" in c.calls[0] and "reasoning_effort" not in c.calls[1]


@pytest.mark.parametrize("exc,code", [
    (api_err(groq.AuthenticationError, 401, "Invalid API Key"), "INVALID_API_KEY"),
    (api_err(groq.NotFoundError, 404, "The model `x` does not exist"), "MODEL_NOT_AVAILABLE"),
    (api_err(groq.BadRequestError, 400, "The model `x` has been decommissioned"), "MODEL_NOT_AVAILABLE"),
    (api_err(groq.RateLimitError, 429, "Rate limit reached", {"retry-after": "7"}), "RATE_LIMITED"),
    (groq.APITimeoutError(request=REQ), "TIMEOUT"),
    (groq.APIConnectionError(request=REQ), "FAILED"),
    (api_err(groq.InternalServerError, 500, "boom"), "FAILED"),
])
def test_error_mapping(exc, code):
    with pytest.raises(LLMUnavailable) as e:
        llm_with(FakeClient([exc])).complete([{"role": "user", "content": "x"}])
    assert e.value.code == code and e.value.hint is not None
    if code == "RATE_LIMITED":
        assert "7 detik" in str(e.value)


def test_api_key_never_leaks_in_errors():
    for exc in (api_err(groq.AuthenticationError, 401, f"Invalid key {KEY} provided"),
                api_err(groq.BadRequestError, 400, f"bad param for key {KEY}")):
        with pytest.raises(LLMUnavailable) as e:
            llm_with(FakeClient([exc])).complete([{"role": "user", "content": "x"}])
        assert KEY not in str(e.value) and KEY not in e.value.hint
    assert "gsk_***" in str(e.value)


def test_test_connection_states(monkeypatch):
    ok = llm_with(FakeClient([reply("siap")])).test_connection()
    assert ok.ok and ok.label == "CONNECTED" and ok.reply == "siap"

    bad = llm_with(FakeClient([api_err(groq.AuthenticationError, 401, "bad")])).test_connection()
    assert bad.label == "INVALID API KEY" and not bad.ok

    nf = llm_with(FakeClient([api_err(groq.NotFoundError, 404, "model not found")],
                             models=["llama-3.3-70b-versatile", "whisper-large-v3"])).test_connection()
    assert nf.label == "MODEL NOT AVAILABLE" and nf.suggestions == ["llama-3.3-70b-versatile"]

    assert llm_with(FakeClient([reply("", "stop")])).test_connection().label == "EMPTY RESPONSE"
    assert llm_with(FakeClient([groq.APITimeoutError(request=REQ)])).test_connection().label == "TIMEOUT"
    assert llm_with(FakeClient([api_err(groq.RateLimitError, 429, "x")])).test_connection().label == "RATE LIMITED"

    monkeypatch.setenv("GROQ_API_KEY", "")
    none = llm_with(FakeClient([])).test_connection()
    assert none.label == "FAILED" and "GROQ_API_KEY" in none.detail


def test_llm_complete_wraps_plain_chat_llm():
    class Plain:
        def chat(self, messages, temperature=None, max_tokens=None):
            return "teks"
    assert llm_complete(Plain(), []).text == "teks"


def test_pipeline_surfaces_error_code_and_truncation(loaded):
    class Down:
        def complete(self, messages, temperature=None, max_tokens=None):
            raise LLMUnavailable("Model tidak ada", "MODEL_NOT_AVAILABLE", "Pilih model lain")

    a = RAGPipeline(loaded.retriever, Down(), loaded.settings).answer("syarat IPK?")
    assert not a.used_llm and a.error_code == "MODEL_NOT_AVAILABLE" and "MODEL NOT AVAILABLE" in a.notice and "[S1]" in a.answer

    a2 = RAGPipeline(loaded.retriever, llm_with(FakeClient([reply("potong [S1]", "length")])), loaded.settings).answer("syarat IPK?")
    assert a2.used_llm and "terpotong" in a2.notice and a2.cited == [1]


# ------------------------------------------------------------------ settings
def test_settings_precedence_and_overrides_only(tmp_path, monkeypatch):
    f = tmp_path / "settings.json"
    monkeypatch.setenv("LLM_MODEL", "llama-3.1-8b-instant")
    assert config.load_settings(f).llm_model == "llama-3.1-8b-instant"
    assert config.settings_sources(f)["llm_model"] == ".env"

    s = config.load_settings(f)
    s.top_k = 9
    config.save_settings(s, f)
    saved = json.loads(f.read_text())
    assert saved == {"top_k": 9}                       # model tidak 'dibekukan' ke settings.json
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    cur = config.load_settings(f)
    assert cur.llm_model == "openai/gpt-oss-20b" and cur.top_k == 9
    assert config.settings_sources(f)["top_k"] == "settings.json"

    s.llm_model = "llama-3.3-70b-versatile"            # user memilih model lewat UI -> override tersimpan
    config.save_settings(s, f)
    assert json.loads(f.read_text())["llm_model"] == "llama-3.3-70b-versatile"
    assert list((tmp_path / "backups").glob("settings_*.json"))   # backup dibuat


def test_reset_settings_backs_up_and_corrupt_file_ignored(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text(json.dumps({"top_k": 12, "bukan_field": 1}))
    assert config.load_settings(f).top_k == 12
    bak = config.reset_settings(f)
    assert bak and bak.exists() and not f.exists()
    f.write_text("{rusak")
    assert config.load_settings(f).top_k == Settings().top_k and f.read_text() == "{rusak"


def test_mask_and_env_key_cleanup(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", f'"{KEY}"')
    assert config.get_api_key() == KEY
    masked = config.mask_key(KEY)
    assert KEY not in masked and masked.startswith("gsk_")
    monkeypatch.setenv("GROQ_API_KEY", "isi_dengan_api_key")
    assert config.get_api_key() is None


def test_old_sdk_typeerror_retries_without_extras():
    class OldClient(FakeClient):
        def _create(self, **kw):
            self.calls.append(kw)
            if "reasoning_effort" in kw:
                raise TypeError("unexpected keyword argument 'reasoning_effort'")
            return reply("ok")
    c = OldClient([])
    r = llm_with(c, "openai/gpt-oss-120b").complete([{"role": "user", "content": "x"}])
    assert r.text == "ok" and "reasoning_effort" not in c.calls[-1]
