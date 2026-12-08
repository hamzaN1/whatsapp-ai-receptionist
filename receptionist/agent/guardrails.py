"""Deterministic checks that run *before* the LLM.

Emergencies must never depend on the model making the right call, so a keyword
match short-circuits straight to a fixed safety message and a human handoff. False
positives are fine here: the cost is a staff member reading one extra chat.
"""

from __future__ import annotations

import re

from ..clinic import ClinicConfig

_EMERGENCY_PATTERNS = [
    r"\bemergency\b",
    r"\bbleeding\b",
    r"\bknocked[- ]out\b",
    r"\bface (is )?swollen\b",
    r"\bswollen face\b",
    r"\b(severe|unbearable|extreme) pain\b",
    r"\baccident\b",
    r"\bcan'?t breathe\b",
    "طوارئ",
    "نزيف",
    "ألم شديد",
    "حادث",
    "تورم",
]
_EMERGENCY = re.compile("|".join(_EMERGENCY_PATTERNS), re.IGNORECASE)
_ARABIC = re.compile(r"[؀-ۿ]")


def is_emergency(text: str) -> bool:
    return bool(_EMERGENCY.search(text))


def is_arabic(text: str) -> bool:
    return len(_ARABIC.findall(text)) > max(3, len(text) // 4)


def emergency_reply(clinic: ClinicConfig, text: str) -> str:
    if is_arabic(text):
        return (
            f"يبدو أن هذه حالة طارئة. يرجى الاتصال بالعيادة فورًا على {clinic.phone}. "
            "إذا كانت العيادة مغلقة، توجّه إلى أقرب قسم طوارئ أو اتصل بالإسعاف على 998. "
            "لقد أبلغت فريقنا وسيتواصل معك أحدهم هنا في أقرب وقت."
        )
    return (
        f"This sounds urgent. Please call the clinic right away on {clinic.phone}. "
        "If we're closed, go to the nearest emergency department or call 998 for an ambulance. "
        "I've alerted our team and someone will reply here as soon as possible."
    )
