"""Interactive risk tolerance assessment questionnaire logic."""

from __future__ import annotations

from typing import Dict, List

import config

QUESTIONNAIRE: List[Dict] = [
    {
        "id": "horizon",
        "question": "1. What is your primary investment time horizon?",
        "options": [
            ("Less than 2 years", 1),
            ("2 to 5 years", 2),
            ("5 to 10 years", 3),
            ("More than 10 years", 4),
        ],
    },
    {
        "id": "drawdown_reaction",
        "question": "2. If your portfolio fell 20% in a market crash, what would you do?",
        "options": [
            ("Sell everything immediately to prevent further loss", 1),
            ("Sell part of the portfolio and move to safer assets", 2),
            ("Hold steady and wait for recovery", 3),
            ("Invest more capital at lower valuations", 4),
        ],
    },
    {
        "id": "goal",
        "question": "3. What is your main investment objective?",
        "options": [
            ("Capital preservation with minimal fluctuations", 1),
            ("Steady inflation-beating income and modest growth", 2),
            ("Balanced long-term wealth creation", 3),
            ("Maximum long-term growth despite high volatility", 4),
        ],
    },
    {
        "id": "experience",
        "question": "4. How familiar are you with equity markets and portfolio volatility?",
        "options": [
            ("Beginner — little or no prior equity investing", 1),
            ("Basic — familiar with SIPs or mutual funds", 2),
            ("Intermediate — actively follow stocks and sectors", 3),
            ("Experienced — comfortable with drawdowns and factor strategies", 4),
        ],
    },
    {
        "id": "liquidity",
        "question": "5. How likely are you to need to withdraw this invested capital unexpectedly?",
        "options": [
            ("Very likely within 1–2 years", 1),
            ("Somewhat likely in 2–4 years", 2),
            ("Unlikely — I have a separate emergency fund", 3),
            ("Very unlikely — funds are fully earmarked long-term", 4),
        ],
    },
]


def score_risk_questionnaire(answers: Dict[str, int]) -> Dict:
    """Classify risk profile from questionnaire answers (range 5 to 20)."""
    total_score = sum(int(answers.get(q["id"], 2)) for q in QUESTIONNAIRE)
    max_score = len(QUESTIONNAIRE) * 4

    if total_score <= 10:
        profile_key = "Conservative"
    elif total_score <= 15:
        profile_key = "Moderate"
    else:
        profile_key = "Aggressive"

    profile = config.RISK_PROFILES[profile_key]
    return {
        "score": total_score,
        "max_score": max_score,
        "profile_key": profile_key,
        "profile": profile,
        "explanation": (
            f"Your questionnaire score is **{total_score}/{max_score}**, classifying you as "
            f"**{profile_key}**. This maps to a recommended maximum single-stock cap of "
            f"**{profile['max_stock_weight']*100:.0f}%**, maximum sector exposure of "
            f"**{profile['max_sector_weight']*100:.0f}%**, minimum **{profile['min_stocks']} stocks**, "
            f"and an indicative volatility cap of **{profile['target_volatility_cap']*100:.0f}%** "
            f"(default strategy: **{profile['default_strategy']}**)."
        ),
    }
