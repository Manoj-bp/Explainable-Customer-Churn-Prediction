from types import SimpleNamespace

from frontend import settings


def test_api_base_url_uses_environment_value(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "https://api.example.com/")
    monkeypatch.setattr(settings, "st", SimpleNamespace(secrets={}))

    assert settings.get_api_base_url() == "https://api.example.com"


def test_api_base_url_uses_streamlit_secret(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.setattr(
        settings,
        "st",
        SimpleNamespace(secrets={"API_BASE_URL": "https://api.example.com/"}),
    )

    assert settings.get_api_base_url() == "https://api.example.com"


def test_api_base_url_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.setattr(settings, "st", SimpleNamespace(secrets={}))

    assert settings.get_api_base_url() == "http://127.0.0.1:8000"
