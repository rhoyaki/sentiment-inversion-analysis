"""
Survey Score-Incongruity & Sarcasm Benchmark Schema (v1.0)
----------------------------------------------------------
Single source of truth for the multimodal employee-survey sarcasm and
sentiment-correction benchmark.

Psychometric Architecture:
- 14 validated I/O psychology constructs across 35 quantitative items grounded in
  Job Demands-Resources (JD-R) Theory, Self-Determination Theory (SDT), Fairness
  Heuristic Theory, and voluntary turnover meta-analyses.
- 3 open-ended qualitative prompts spanning positive, negative, and neutral
  expected polarity so models must jointly reason over prompt framing, comment
  text, and multi-construct Likert profiles.

Benchmark Label Taxonomy:
- 4 behavioral quadrants (Congruent Positive, Congruent Negative, Incongruent
  Sarcastic, Incongruent Non-Sarcastic / Hard Negatives).
- 11 fine-grained challenge subtypes designed to stress-test text-only irony
  classifiers, naive score-mismatch heuristics, and multimodal fusion models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Scale Definitions (native 1-5 frequency and 1-6 agreement kept separate)
# ---------------------------------------------------------------------------
SCALES: dict[str, dict[str, Any]] = {
    "freq_5": {
        "name": "5-Point Frequency",
        "min": 1,
        "max": 5,
        "anchors": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Always"},
        "high_values": (4, 5),
        "mid_values": (3,),
        "low_values": (1, 2),
    },
    "agree_6": {
        "name": "6-Point Agreement",
        "min": 1,
        "max": 6,
        "anchors": {
            1: "Strongly Disagree",
            2: "Disagree",
            3: "Slightly Disagree",
            4: "Slightly Agree",
            5: "Agree",
            6: "Strongly Agree",
        },
        "high_values": (5, 6),
        "mid_values": (3, 4),
        "low_values": (1, 2),
    },
}

DEMOGRAPHIC_COLUMNS: list[str] = [
    "response_id",
    "survey_cycle",
    "department",
    "tenure_band",
    "work_mode",
]

# ---------------------------------------------------------------------------
# 2. Qualitative Prompts (positive, negative, and neutral expected polarity)
# ---------------------------------------------------------------------------
QUALITATIVE_PROMPTS: dict[str, dict[str, str]] = {
    "CORE_QUAL_1": {
        "label": "What's Working Well",
        "expected_polarity": "positive",
        "prompt": "What practice, routine, or support is working best for your team right now?",
    },
    "CORE_QUAL_2": {
        "label": "Highest-Impact Blocker",
        "expected_polarity": "negative",
        "prompt": (
            "What is the single highest-impact blocker or change leadership "
            "should address before the next cycle?"
        ),
    },
    "CORE_QUAL_3": {
        "label": "Additional Context",
        "expected_polarity": "neutral",
        "prompt": (
            "Is there any additional context about your day-to-day work experience "
            "this quarter that you would like leadership to know?"
        ),
    },
}

# ---------------------------------------------------------------------------
# 3. 14 Psychometric Constructs & 35 Quantitative Items
# ---------------------------------------------------------------------------
CONSTRUCTS: dict[str, dict[str, Any]] = {
    "work_engagement": {
        "name": "Work Engagement (UWES-3)",
        "short_name": "Work Engagement",
        "module": "Core",
        "scale_type": "freq_5",
        "polarity": "resource",
        "role": "core_predictor",
        "citation": "Schaufeli et al. (2019); Bakker et al. (2023)",
    },
    "burnout_risk": {
        "name": "Burnout Risk (BAT-4)",
        "short_name": "Burnout Risk",
        "module": "Core",
        "scale_type": "freq_5",
        "polarity": "stressor",
        "role": "core_predictor",
        "citation": "Hadzibajramovic et al. (2024); Bakker et al. (2023)",
    },
    "retention_attachment": {
        "name": "Retention & Affective Attachment",
        "short_name": "Retention & Attachment",
        "module": "Core",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "criterion",
        "citation": "Rubenstein et al. (2015, 2018); Weng & McElroy (2012)",
    },
    "workload_scope": {
        "name": "Quantitative Workload & Scope Control",
        "short_name": "Workload & Scope Control",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Bakker et al. (2023) JD-R Workload Model",
    },
    "role_stressors": {
        "name": "Role Ambiguity & Role Conflict",
        "short_name": "Role Stressors",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Bowling et al. (2017)",
    },
    "operational_constraints": {
        "name": "Operational & Tooling Constraints",
        "short_name": "Operational Constraints",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Pindek & Spector (2016a)",
    },
    "workplace_telepressure": {
        "name": "Workplace Telepressure",
        "short_name": "Workplace Telepressure",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Barber & Santuzzi (2015)",
    },
    "psychological_detachment": {
        "name": "Psychological Detachment & Focus",
        "short_name": "Psych. Detachment",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Sonnentag & Fritz (2007); Wendsche & Lohmann-Haislah (2017)",
    },
    "org_support_autonomy": {
        "name": "Perceived Org. Support & Autonomy",
        "short_name": "Org. Support & Autonomy",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Kurtessis et al. (2017); Gajendran et al. (2024); Van den Broeck et al. (2016)",
    },
    "supervisor_feedback": {
        "name": "Supervisor Feedback Environment",
        "short_name": "Manager Feedback",
        "module": "Module 3",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Steelman et al. (2004); Katz et al. (2021); Bakker (2014)",
    },
    "career_growth": {
        "name": "Organizational Career Growth",
        "short_name": "Career Growth",
        "module": "Module 3",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Weng & McElroy (2012); Bakker (2014)",
    },
    "psychological_safety": {
        "name": "Psychological Safety",
        "short_name": "Psychological Safety",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Edmondson & Bransby (2023); Frazier et al. (2017)",
    },
    "work_group_inclusion": {
        "name": "Work Group Inclusion",
        "short_name": "Work Group Inclusion",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Chung et al. (2020); Shore et al. (2011)",
    },
    "perceived_justice": {
        "name": "Perceived Overall Justice (POJ)",
        "short_name": "Perceived Justice",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Ambrose & Schminke (2009)",
    },
}

SURVEY_ITEMS: list[dict[str, str]] = [
    # Core Anchor (9 items)
    {"code": "CORE_ENG_1", "construct_id": "work_engagement", "subfacet": "Vigor",
     "text": "At my work, I feel bursting with energy.",
     "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]"},
    {"code": "CORE_ENG_2", "construct_id": "work_engagement", "subfacet": "Dedication",
     "text": "I am enthusiastic about my job.",
     "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]"},
    {"code": "CORE_ENG_3", "construct_id": "work_engagement", "subfacet": "Absorption",
     "text": "I am immersed in my work.",
     "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]"},
    {"code": "CORE_BAT_1", "construct_id": "burnout_risk", "subfacet": "Exhaustion",
     "text": "At work, I feel physically and mentally exhausted.",
     "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]"},
    {"code": "CORE_BAT_2", "construct_id": "burnout_risk", "subfacet": "Mental Distance",
     "text": "I feel mentally distant or indifferent toward my work tasks.",
     "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]"},
    {"code": "CORE_BAT_3", "construct_id": "burnout_risk", "subfacet": "Cognitive Impairment",
     "text": "At work, I struggle to stay focused and think clearly.",
     "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]"},
    {"code": "CORE_BAT_4", "construct_id": "burnout_risk", "subfacet": "Emotional Impairment",
     "text": "At work, I find it difficult to control my emotional reactions.",
     "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]"},
    {"code": "CORE_RET_1", "construct_id": "retention_attachment", "subfacet": "Retention Intent",
     "text": "I plan to continue building my career with this organization for the foreseeable future.",
     "provenance": "Reframed from Weng & McElroy (2012) [Construct-Aligned Adaptation]"},
    {"code": "CORE_RET_2", "construct_id": "retention_attachment", "subfacet": "Affective Attachment",
     "text": "I feel a strong sense of pride and personal attachment to working at this organization.",
     "provenance": "Weng & McElroy (2012); Rubenstein et al. (2015) [Construct-Aligned Adaptation]"},
    # Module 1: Demands & Operational Friction (6 items)
    {"code": "M1_WLD_1", "construct_id": "workload_scope", "subfacet": "Quantitative Workload",
     "text": "My current workload can be completed sustainably within normal working hours.",
     "provenance": "Bakker et al. (2023) JD-R [Construct-Aligned Adaptation]"},
    {"code": "M1_WLD_2", "construct_id": "workload_scope", "subfacet": "Scope & Focus Control",
     "text": "When new priorities are added mid-cycle, existing work is appropriately deprioritized.",
     "provenance": "JD-R Scope-Creep Diagnostic [Construct-Aligned Adaptation]"},
    {"code": "M1_ROL_1", "construct_id": "role_stressors", "subfacet": "Role Ambiguity",
     "text": "I am not sure what is expected of me at work.",
     "provenance": "Bowling et al. (2017) [Published Verbatim]"},
    {"code": "M1_ROL_2", "construct_id": "role_stressors", "subfacet": "Role Conflict",
     "text": "I have to deal with competing demands at work.",
     "provenance": "Bowling et al. (2017) [Published Verbatim]"},
    {"code": "M1_CON_1", "construct_id": "operational_constraints", "subfacet": "Tooling Constraints",
     "text": "Unreliable tools, system sync errors, or manual double-entry slow down my daily work.",
     "provenance": "Pindek & Spector (2016a) [Construct-Aligned Adaptation]"},
    {"code": "M1_CON_2", "construct_id": "operational_constraints", "subfacet": "Process Constraints",
     "text": "Slow approval workflows or outdated documentation delay my ability to get work done.",
     "provenance": "Pindek & Spector (2016a) [Construct-Aligned Adaptation]"},
    # Module 2: Digital Boundaries, Recovery & Hybrid Support (6 items)
    {"code": "M2_TEL_1", "construct_id": "workplace_telepressure", "subfacet": "Message Preoccupation",
     "text": "I can't stop thinking about a message until I've responded.",
     "provenance": "Barber & Santuzzi (2015) [Published Verbatim]"},
    {"code": "M2_TEL_2", "construct_id": "workplace_telepressure", "subfacet": "Response Urgency",
     "text": "I feel a strong urge to respond immediately to work messages, even outside normal hours.",
     "provenance": "Barber & Santuzzi (2015) [Construct-Aligned Adaptation]"},
    {"code": "M2_DET_1", "construct_id": "psychological_detachment", "subfacet": "Off-Hours Switch-Off",
     "text": "During non-work hours and weekends, I am able to mentally switch off from work.",
     "provenance": "Sonnentag & Fritz (2007) [Construct-Aligned Adaptation]"},
    {"code": "M2_DET_2", "construct_id": "psychological_detachment", "subfacet": "Workday Focus Protection",
     "text": "I get sufficient uninterrupted focus time during the workday to avoid late-evening catch-up.",
     "provenance": "Recovery & Focus Protection [Construct-Aligned Adaptation]"},
    {"code": "M2_POS_1", "construct_id": "org_support_autonomy", "subfacet": "Perceived Org. Support",
     "text": "This organization genuinely cares about my well-being and protects sustainable work boundaries.",
     "provenance": "Kurtessis et al. (2017) [Construct-Aligned Adaptation]"},
    {"code": "M2_AUT_1", "construct_id": "org_support_autonomy", "subfacet": "Work & Schedule Autonomy",
     "text": "I have the autonomy to structure my schedule around deep focus work and personal commitments.",
     "provenance": "Van den Broeck et al. (2016); Gajendran et al. (2024) [Construct-Aligned Adaptation]"},
    # Module 3: Leadership Feedback & Career Architecture (6 items)
    {"code": "M3_FBK_1", "construct_id": "supervisor_feedback", "subfacet": "Feedback Quality",
     "text": "My manager provides specific, actionable feedback that helps me improve my work.",
     "provenance": "Steelman et al. (2004); Katz et al. (2021) [Construct-Aligned Adaptation]"},
    {"code": "M3_FBK_2", "construct_id": "supervisor_feedback", "subfacet": "Blocker Removal",
     "text": "My supervisor uses his/her influence to help me solve problems at work.",
     "provenance": "Bakker (2014) JD-RQ [Published Verbatim]"},
    {"code": "M3_FBK_3", "construct_id": "supervisor_feedback", "subfacet": "Informal Coaching & Recognition",
     "text": "My manager is consistently available for informal coaching and recognizes good work.",
     "provenance": "Katz et al. (2021) [Construct-Aligned Adaptation]"},
    {"code": "M3_GRW_1", "construct_id": "career_growth", "subfacet": "Career Goal Progress",
     "text": "My present job moves me closer to my career goals.",
     "provenance": "Weng & McElroy (2012) [Published Verbatim]"},
    {"code": "M3_GRW_2", "construct_id": "career_growth", "subfacet": "Professional Ability Development",
     "text": "In my work, I have the opportunity to develop my strong points.",
     "provenance": "Bakker (2014) JD-RQ; Weng & McElroy (2012) [Published Verbatim]"},
    {"code": "M3_GRW_3", "construct_id": "career_growth", "subfacet": "Promotion & Mobility Clarity",
     "text": "Criteria for promotions, stretch projects, and internal role mobility are transparent and achievable.",
     "provenance": "Weng & McElroy (2012) Org. Rewards [Construct-Aligned Adaptation]"},
    # Module 4: Psychological Safety, Inclusion & Justice (8 items)
    {"code": "M4_PSY_1", "construct_id": "psychological_safety", "subfacet": "Safe Risk-Voicing",
     "text": "Members of my team can challenge assumptions and bring up tough issues without fear of blame.",
     "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]"},
    {"code": "M4_PSY_2", "construct_id": "psychological_safety", "subfacet": "Error Learning",
     "text": "On this team, mistakes and uncertainty are treated as opportunities to learn rather than held against us.",
     "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]"},
    {"code": "M4_PSY_3", "construct_id": "psychological_safety", "subfacet": "Leader Openness",
     "text": "Leaders on my team actively invite differing viewpoints and listen with openness.",
     "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]"},
    {"code": "M4_INC_1", "construct_id": "work_group_inclusion", "subfacet": "Belongingness",
     "text": "I am treated as a valued member of my work group.",
     "provenance": "Chung et al. (2020) [Published Verbatim]"},
    {"code": "M4_INC_2", "construct_id": "work_group_inclusion", "subfacet": "Uniqueness",
     "text": "I can share a perspective on work issues that is different from my group members.",
     "provenance": "Chung et al. (2020) [Published Verbatim]"},
    {"code": "M4_JUS_1", "construct_id": "perceived_justice", "subfacet": "Overall Treatment Fairness",
     "text": "Overall, I'm treated fairly by my organization.",
     "provenance": "Ambrose & Schminke (2009) [Published Verbatim]"},
    {"code": "M4_JUS_2", "construct_id": "perceived_justice", "subfacet": "Organizational Fairness Trust",
     "text": "In general, I can count on this organization to be fair.",
     "provenance": "Ambrose & Schminke (2009) [Published Verbatim]"},
    {"code": "M4_JUS_3", "construct_id": "perceived_justice", "subfacet": "Day-to-Day Fair Treatment",
     "text": "In general, the treatment I receive around here is fair.",
     "provenance": "Ambrose & Schminke (2009) [Published Verbatim]"},
]

ITEM_BY_CODE: dict[str, dict[str, str]] = {item["code"]: item for item in SURVEY_ITEMS}
ALL_ITEM_CODES: list[str] = [item["code"] for item in SURVEY_ITEMS]
ALL_CONSTRUCT_IDS: list[str] = list(CONSTRUCTS.keys())

# ---------------------------------------------------------------------------
# 4. Sarcasm & Score-Incongruity Benchmark Taxonomy
# ---------------------------------------------------------------------------
BENCHMARK_QUADRANTS: dict[str, dict[str, Any]] = {
    "congruent_positive": {
        "label": "Congruent Positive (Genuine Praise)",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "description": "Positive comment aligned with healthy scores on the referenced construct.",
    },
    "congruent_negative": {
        "label": "Congruent Negative (Literal Complaint)",
        "is_sarcastic": 0,
        "true_sentiment": "negative",
        "description": "Direct, literal criticism aligned with strained scores on the referenced construct.",
    },
    "incongruent_sarcastic": {
        "label": "Incongruent Sarcastic (True Positive)",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "description": (
            "Sarcastic or ironic complaint whose surface wording appears positive, polite, "
            "or deadpan while contradicting strained construct scores and/or prompt context."
        ),
    },
    "incongruent_non_sarcastic": {
        "label": "Incongruent Non-Sarcastic (Hard Negative)",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "description": (
            "Non-sarcastic comment that breaks naive heuristics: genuine praise under global "
            "burnout, sincere optimism despite a current deficit, or hyperbolic genuine praise."
        ),
    },
}

CHALLENGE_SUBTYPES: dict[str, dict[str, Any]] = {
    "literal_praise": {
        "quadrant": "congruent_positive",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "surface_tone": "positive_lexical",
        "stress_test": "Standard positive baseline",
    },
    "literal_complaint": {
        "quadrant": "congruent_negative",
        "is_sarcastic": 0,
        "true_sentiment": "negative",
        "surface_tone": "negative_lexical",
        "stress_test": "Standard negative baseline",
    },
    "exaggerated_praise": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "hyperbolic_praise",
        "stress_test": "Explicit lexical inversion (e.g., 'LOVE 9 PM pings!') — fools VADER completely",
    },
    "deadpan_irony": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "neutral_deadpan",
        "stress_test": "Polite/flat workplace irony with near-zero VADER polarity — defeats positive-sentiment rules",
    },
    "rhetorical_question": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "neutral_deadpan",
        "stress_test": "Ironic workplace rhetorical question (e.g., 'Who needs focus time anyway?')",
    },
    "mock_gratitude": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "positive_lexical",
        "stress_test": "Sarcastic 'thanks' / 'grateful' phrasing masking acute frustration",
    },
    "backhanded_praise_q1": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "positive_lexical",
        "stress_test": "Sarcasm placed inside CORE_QUAL_1 ('What's Working Well?') — defeats prompt-only rules",
    },
    "isolated_stressor_sarcasm": {
        "quadrant": "incongruent_sarcastic",
        "is_sarcastic": 1,
        "true_sentiment": "negative",
        "surface_tone": "positive_lexical",
        "stress_test": (
            "Healthy overall Retention/Engagement/Burnout, but acute strain on ONE specific construct "
            "— tests multi-construct profiles vs. single overall rating"
        ),
    },
    "hard_neg_silver_lining": {
        "quadrant": "incongruent_non_sarcastic",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "surface_tone": "positive_lexical",
        "stress_test": (
            "Globally burned-out respondent genuinely praising a healthy local resource "
            "(e.g., supportive manager or peers) — defeats naive global-strain mismatch rules"
        ),
    },
    "hard_neg_constructive_optimism": {
        "quadrant": "incongruent_non_sarcastic",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "surface_tone": "positive_lexical",
        "stress_test": (
            "Strained target construct paired with sincere forward-looking appreciation "
            "for an in-progress fix — defeats simple construct-threshold rules"
        ),
    },
    "hard_neg_hyperbolic_enthusiasm": {
        "quadrant": "incongruent_non_sarcastic",
        "is_sarcastic": 0,
        "true_sentiment": "positive",
        "surface_tone": "hyperbolic_praise",
        "stress_test": (
            "Genuine enthusiastic praise using emphatic phrasing ('obsessed', '10/10', 'best ever') "
            "— tests false-positive resistance in text-only Twitter irony models"
        ),
    },
}

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
VALID_TRUE_SENTIMENTS: tuple[str, ...] = ("positive", "negative", "neutral")

BENCHMARK_CORE_COLUMNS: list[str] = [
    "comment_id",
    "response_id",
    "split",
    "template_family_id",
    "survey_cycle",
    "department",
    "tenure_band",
    "work_mode",
    "prompt_code",
    "prompt_label",
    "prompt_expected_polarity",
    "prompt_text",
    "comment_text",
    "target_construct",
    "quadrant",
    "challenge_subtype",
    "surface_tone",
    "is_sarcastic",
    "true_sentiment",
    "target_construct_health",
    "global_health_index",
    "health_gap_target_minus_global",
]

EVALUATION_SLICES: dict[str, dict[str, Any]] = {
    "overall": {"description": "All test examples"},
    "deadpan_sarcasm": {
        "description": "Deadpan irony & rhetorical questions (neutral lexical surface)",
        "subtypes": ["deadpan_irony", "rhetorical_question"],
    },
    "q1_positive_prompt_sarcasm": {
        "description": "Sarcasm hidden inside CORE_QUAL_1 ('What's Working Well?')",
        "subtypes": ["backhanded_praise_q1"],
    },
    "isolated_stressor": {
        "description": "Topic-specific sarcasm from otherwise healthy employees",
        "subtypes": ["isolated_stressor_sarcasm"],
    },
    "hard_negatives": {
        "description": "All incongruent non-sarcastic traps (false-positive stress test)",
        "quadrants": ["incongruent_non_sarcastic"],
    },
}


# ---------------------------------------------------------------------------
# 5. Psychometric & Feature-Engineering Utilities
# ---------------------------------------------------------------------------
def get_construct_items(construct_id: str) -> list[str]:
    """Return ordered quantitative item codes belonging to a construct."""
    return [item["code"] for item in SURVEY_ITEMS if item["construct_id"] == construct_id]


def get_item_scale(item_code: str) -> dict[str, Any]:
    """Return scale metadata (min, max, anchors) for an item code."""
    cid = ITEM_BY_CODE[item_code]["construct_id"]
    return SCALES[CONSTRUCTS[cid]["scale_type"]]


def to_health_index(value: float | np.ndarray | pd.Series, scale_type: str, polarity: str) -> Any:
    """
    Convert a native construct mean (1-5 or 1-6) into a directional 0-100
    Health/Favorability Index where 100 = optimal/low-strain and 0 = severe
    deficit/high-strain.
    """
    scale = SCALES[scale_type]
    span = float(scale["max"] - scale["min"])
    if polarity == "stressor":
        return (scale["max"] - value) / span * 100.0
    return (value - scale["min"]) / span * 100.0


def compute_construct_composites(df: pd.DataFrame) -> pd.DataFrame:
    """Compute native-scale construct composite means for all present constructs."""
    composites = pd.DataFrame(index=df.index)
    for cid in ALL_CONSTRUCT_IDS:
        cols = [c for c in get_construct_items(cid) if c in df.columns]
        if cols:
            composites[f"comp_{cid}"] = df[cols].mean(axis=1).round(3)
    return composites


def compute_construct_health_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ML-ready 0-100 polarity-aligned health features for all 14 constructs,
    plus summary profile statistics (global mean, min, max, dispersion, range)
    for multimodal fusion models.
    """
    health = pd.DataFrame(index=df.index)
    health_cols: list[str] = []
    for cid in ALL_CONSTRUCT_IDS:
        cols = [c for c in get_construct_items(cid) if c in df.columns]
        if not cols:
            continue
        meta = CONSTRUCTS[cid]
        raw_mean = df[cols].mean(axis=1)
        col_name = f"health_{cid}"
        health[col_name] = to_health_index(raw_mean, meta["scale_type"], meta["polarity"]).round(2)
        health_cols.append(col_name)

    if health_cols:
        mat = health[health_cols]
        health["global_health_index"] = mat.mean(axis=1).round(2)
        health["min_construct_health"] = mat.min(axis=1).round(2)
        health["max_construct_health"] = mat.max(axis=1).round(2)
        health["health_dispersion_sd"] = mat.std(axis=1, ddof=1).round(2)
        health["health_range"] = (health["max_construct_health"] - health["min_construct_health"]).round(2)

    return health


def format_prompt_response(prompt_code: str, comment_text: str) -> str:
    """Format prompt context + employee comment consistently for encoder/LLM input."""
    meta = QUALITATIVE_PROMPTS.get(prompt_code, {})
    label = meta.get("label", prompt_code)
    prompt = meta.get("prompt", "")
    return f"[PROMPT: {label}] {prompt} [RESPONSE] {comment_text.strip()}"


@dataclass
class BenchmarkValidationReport:
    is_valid: bool
    n_comments: int
    n_respondents: int
    split_counts: dict[str, int]
    sarcasm_rate_pct: float
    respondent_leakage_pairs: int = 0
    template_leakage_pairs: int = 0
    exact_text_leakage_pairs: int = 0
    missing_columns: list[str] = field(default_factory=list)
    invalid_labels: list[str] = field(default_factory=list)
    out_of_range_items: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_benchmark_df(df: pd.DataFrame) -> BenchmarkValidationReport:
    """
    Validate schema completeness, Likert scale integrity, label consistency,
    and strict zero-leakage guarantees across train/val/test splits.
    """
    errors: list[str] = []
    missing_cols = [c for c in BENCHMARK_CORE_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required benchmark columns: {missing_cols}")

    invalid_labels: list[str] = []
    if "quadrant" in df.columns:
        bad_q = set(df["quadrant"].dropna().unique()) - set(BENCHMARK_QUADRANTS.keys())
        if bad_q:
            invalid_labels.append(f"Unknown quadrants: {sorted(bad_q)}")
    if "challenge_subtype" in df.columns:
        bad_st = set(df["challenge_subtype"].dropna().unique()) - set(CHALLENGE_SUBTYPES.keys())
        if bad_st:
            invalid_labels.append(f"Unknown challenge_subtypes: {sorted(bad_st)}")
    if "split" in df.columns:
        bad_sp = set(df["split"].dropna().unique()) - set(VALID_SPLITS)
        if bad_sp:
            invalid_labels.append(f"Unknown splits: {sorted(bad_sp)}")
    if "target_construct" in df.columns:
        bad_tc = set(df["target_construct"].dropna().unique()) - set(ALL_CONSTRUCT_IDS)
        if bad_tc:
            invalid_labels.append(f"Unknown target_constructs: {sorted(bad_tc)}")
    if "is_sarcastic" in df.columns and "quadrant" in df.columns:
        expected_sarc = df["quadrant"].map(lambda q: BENCHMARK_QUADRANTS.get(q, {}).get("is_sarcastic", -1))
        mismatch = int((df["is_sarcastic"] != expected_sarc).sum())
        if mismatch > 0:
            invalid_labels.append(f"{mismatch} rows have is_sarcastic mismatched with quadrant.")
    if invalid_labels:
        errors.extend(invalid_labels)

    out_of_range: dict[str, int] = {}
    for code in ALL_ITEM_CODES:
        if code in df.columns:
            scale = get_item_scale(code)
            s = pd.to_numeric(df[code], errors="coerce").dropna()
            bad = int(((s < scale["min"]) | (s > scale["max"]) | (s % 1 != 0)).sum())
            if bad > 0:
                out_of_range[code] = bad
    if out_of_range:
        errors.append(f"Out-of-range Likert values detected in: {out_of_range}")

    resp_leak = 0
    tmpl_leak = 0
    text_leak = 0
    split_counts: dict[str, int] = {}

    if "split" in df.columns:
        split_counts = {str(k): int(v) for k, v in df["split"].value_counts().items()}
        split_names = [s for s in VALID_SPLITS if s in split_counts]
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                d1, d2 = df[df["split"] == s1], df[df["split"] == s2]
                if "response_id" in df.columns:
                    resp_leak += len(set(d1["response_id"]) & set(d2["response_id"]))
                if "template_family_id" in df.columns:
                    tmpl_leak += len(set(d1["template_family_id"]) & set(d2["template_family_id"]))
                if "comment_text" in df.columns:
                    t1 = set(d1["comment_text"].astype(str).str.strip().str.lower())
                    t2 = set(d2["comment_text"].astype(str).str.strip().str.lower())
                    text_leak += len(t1 & t2)

    if resp_leak > 0:
        errors.append(f"Respondent leakage detected across splits ({resp_leak} overlapping response_ids).")
    if tmpl_leak > 0:
        errors.append(f"Template family leakage detected across splits ({tmpl_leak} overlapping families).")
    if text_leak > 0:
        errors.append(f"Exact comment text leakage detected across splits ({text_leak} overlapping strings).")

    sarc_rate = (
        round(float(df["is_sarcastic"].mean() * 100.0), 2)
        if "is_sarcastic" in df.columns and len(df) > 0
        else 0.0
    )
    n_resp = int(df["response_id"].nunique()) if "response_id" in df.columns else 0

    return BenchmarkValidationReport(
        is_valid=(len(errors) == 0),
        n_comments=int(len(df)),
        n_respondents=n_resp,
        split_counts=split_counts,
        sarcasm_rate_pct=sarc_rate,
        respondent_leakage_pairs=resp_leak,
        template_leakage_pairs=tmpl_leak,
        exact_text_leakage_pairs=text_leak,
        missing_columns=missing_cols,
        invalid_labels=invalid_labels,
        out_of_range_items=out_of_range,
        errors=errors,
    )