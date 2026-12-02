"""Frozen common question and routing for the Taiwan decision-model study."""
from research.taiwan_fresh.requests import COMMON as INSTRUCTION, MODEL as DEEPSEEK

QUESTION = "Will this existing credit-card account default on its payment next month?"
ROUTES = {
    "drex": ("nace-ai/drex-max-finance", "deepinfra"),
    "liquid": ("liquid/d1.3-ultra", "liquid"),
    "bison": ("baseten/bison-1", "baseten"),
    "deepseek": (DEEPSEEK, "deepinfra"),
}

