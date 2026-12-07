import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def get_api_base_url() -> str:
    configured_url = os.getenv("API_BASE_URL", "").strip()
    if not configured_url:
        try:
            configured_url = str(st.secrets["API_BASE_URL"] or "").strip()
        except (KeyError, StreamlitSecretNotFoundError):
            configured_url = ""
    return (configured_url or "http://127.0.0.1:8000").rstrip("/")
