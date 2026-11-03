"""Cheap pre-routing features computed from the raw text (no model calls).

The router must decide *before* spending compute, so it only sees these.
"""
from __future__ import annotations

import re

import numpy as np

URL = re.compile(r"(https?://\S+|\b[\w-]+\.(?:com|net|org|co|io|xyz|top|info|ly|me|app|link)\b\S*)", re.I)
URGENT = re.compile(r"\b(urgent|immediately|now|today|within \d+|expires?|suspended|locked|final notice|act fast)\b", re.I)
MONEY = re.compile(r"\b(pay|payment|fee|refund|prize|won|winner|gift card|bitcoin|crypto|invoice|bank|wire|\$\d)", re.I)
CRED = re.compile(r"\b(password|login|log in|verify|verification|code|ssn|account|otp|pin)\b", re.I)
SHORT = re.compile(r"\b(bit\.ly|tinyurl|t\.co|rb\.gy|is\.gd|cutt\.ly)\b", re.I)

FEATURE_NAMES = ["bias", "has_url", "multi_url", "short_link", "urgent", "money",
                 "credential", "long", "caps_ratio", "digits"]


def featurize(text: str) -> np.ndarray:
    urls = URL.findall(text)
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / max(1, len(letters))
    digits = sum(c.isdigit() for c in text) / max(1, len(text))
    return np.array([
        1.0,
        float(bool(urls)),
        float(len(urls) > 1),
        float(bool(SHORT.search(text))),
        float(bool(URGENT.search(text))),
        float(bool(MONEY.search(text))),
        float(bool(CRED.search(text))),
        float(len(text) > 160),
        min(1.0, caps * 3),
        min(1.0, digits * 10),
    ])
