"""Shared test fixtures.

The engine no longer hardcodes personal names or topics; they live in a user's
``ProfileVocabulary`` and are seeded through onboarding. ``personal_vocabulary`` reproduces
the vocabulary the legacy tests used to assume, and ``seed_personal_vocabulary`` installs it
via the normal onboarding path so the scenarios exercise the real mechanism.
"""

from __future__ import annotations

from kokoro.models import AuthContext, OnboardingAnswers, ProfileVocabulary
from kokoro.service import KokoroService


def personal_vocabulary() -> ProfileVocabulary:
    return ProfileVocabulary(
        entity_aliases={
            "shraddha": ["shraddha"],
            "sachin": ["sachin"],
            "kalyani": ["kalyani"],
        },
        tag_rules={
            "plants": ["plant", "plants"],
            "amazon-forest": ["amazon forest", "amazon rainforest"],
            "venus-flytrap": ["venus flytrap"],
            "succulents": ["succulent", "succulents"],
            "walking": ["walk", "walking"],
        },
        synonym_groups=[
            ["food", "foods", "veggie", "vegetable", "vegetables"],
            ["plant", "plants", "succulent", "succulents", "botanical"],
            ["walk", "walking", "walks"],
        ],
    )


async def seed_personal_vocabulary(service: KokoroService, auth: AuthContext) -> None:
    """Install the personal vocabulary through onboarding (the production path)."""
    await service.onboard(
        auth,
        OnboardingAnswers(
            goals=["remember personal context"],
            what_to_store=["Preferences", "People"],
            vocabulary=personal_vocabulary(),
        ),
    )
