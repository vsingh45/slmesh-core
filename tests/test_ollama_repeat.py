import io
import urllib.error

import pytest

from slmesh.backends.base import BackendError
from slmesh.backends.http import OllamaBackend


def fail(reason):
    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, io.BytesIO(reason))
    return urlopen


def test_a_looping_model_gives_an_empty_reply_and_other_errors_still_raise(monkeypatch):
    messages = [{"role": "user", "content": "x"}]
    monkeypatch.setattr("urllib.request.urlopen", fail(b'{"error":"prediction aborted, token repeat limit reached"}'))
    assert OllamaBackend().chat("m", messages).text == ""
    monkeypatch.setattr("urllib.request.urlopen", fail(b'{"error":"model requires more system memory"}'))
    with pytest.raises(BackendError, match="more system memory"):
        OllamaBackend().chat("m", messages)
