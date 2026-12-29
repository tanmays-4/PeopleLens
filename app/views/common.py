"""Shared helpers for the app pages."""

import json

import pandas as pd
import streamlit as st

from peoplelens import config

BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#999999"  # Okabe-Ito, colour-blind safe

CAVEAT = (
    "**Read this first.** This is US federal employee survey data (OPM FEVS 2024). It measures "
    "what people *say* about leaving, not who actually left. It shows patterns, not causes. "
    "Groups with fewer than 10 people are never shown."
)


@st.cache_data
def gold(name: str) -> pd.DataFrame:
    return pd.read_parquet(config.GOLD_DIR / f"{name}.parquet")


@st.cache_data
def results() -> dict:
    p = config.RESULTS_JSON
    return json.loads(p.read_text()) if p.exists() else {}


def gold_available() -> bool:
    return (config.GOLD_DIR / "agency_engagement.parquet").exists()
