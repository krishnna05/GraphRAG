"""Keep Streamlit secret discovery out of CLI and API processes."""
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from app.config import Settings, load_settings


def ui_settings() -> Settings:
    try:
        return load_settings(secrets=st.secrets)
    except StreamlitSecretNotFoundError:
        return load_settings()
