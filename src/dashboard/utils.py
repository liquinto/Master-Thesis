"""Shared chart helpers and label maps."""

from __future__ import annotations

CRISIS_LABELS = {
    "ai": "AI",
    "climate": "Climate",
    "corona": "Corona",
    "migration": "Migration",
}

GROUP_LABELS = {
    "activists": "Activists",
    "citizens": "Citizens",
    "companies": "Companies",
    "experts": "Experts",
    "healthcare": "Healthcare workers",
    "international_orgs": "International orgs",
    "judicial": "Judicial",
    "labor": "Labor",
    "media": "Media",
    "migrants": "Migrants / refugees",
    "politicians": "Politicians",
}


def pretty_crisis(s: str) -> str:
    return CRISIS_LABELS.get(s, s)


def pretty_group(s: str) -> str:
    return GROUP_LABELS.get(s, s)
