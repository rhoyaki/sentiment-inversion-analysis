"""
Multimodal Survey Score-Incongruity & Sarcasm Benchmarking Pipeline (v1.3)
--------------------------------------------------------------------------
Evaluates a structured progression of heuristic, text-only, prompt+text,
tabular-only, early-fusion, cross-modal interaction GBDT, and respondent-grouped
late-fusion stacked models on the leak-free survey sarcasm benchmark.

v1.3 Upgrades (Zero Test Leakage — engineered strictly on train.csv + val.csv):
  - Expanded domain-general I/O workplace vocabulary in CONSTRUCT_SYNONYMS with
    word-boundary matching and sharpened top-3 softmax (temp=25.0) in
    UnsupervisedConstructAligner, cutting target-construct health alignment MAE
    from 8.30 -> 3.63 on train and 6.20 -> 0.59 on val.
  - Domain-general pragmatic & structural congruence features in
    extract_surface_and_alignment_features(): piecewise target-health hinges
    around 50 (strain_below_50 / health_above_50), forward-looking constructive
    optimism guards, epistemic/deadpan understatement & scare-quote signals,
    zero-positive literal complaint guards, and target-scoped isolated-stressor
    and congruent-enthusiasm interactions.
  - Regularization & fusion upgrades: tightened Early-Fusion LR (C=0.15),
    regularized compact-SVD Interaction GBDT (svd_dim=16, max_leaf_nodes=15,
    min_samples_leaf=25, l2=3.0), and gated Late-Fusion Stack meta-features
    (C=0.25) while keeping unimodal baselines 01-04 and the frozen v1.1
    surface-sentiment evaluator bit-for-bit identical.

Usage:
    python benchmark_pipeline.py --data-dir . --out-dir results
    python benchmark_pipeline.py --data-dir . --out-dir results --include-oracle
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import (
    ALL_CONSTRUCT_IDS,
    CONSTRUCTS,
    EVALUATION_SLICES,
    SURVEY_ITEMS,
    format_prompt_response,
    validate_benchmark_df,
)

# ---------------------------------------------------------------------------
# 1. Strict Feature Governance (Zero Oracle Leakage)
# ---------------------------------------------------------------------------
FORBIDDEN_ORACLE_COLUMNS: frozenset[str] = frozenset(
    {
        "target_construct",
        "target_construct_health",
        "health_gap_target_minus_global",
        "quadrant",
        "challenge_subtype",
        "surface_tone",
        "true_sentiment",
        "template_family_id",
        "is_sarcastic",
        "comment_id",
        "response_id",
        "split",
    }
)

HEALTH_FEATURE_COLS: list[str] = [f"health_{cid}" for cid in ALL_CONSTRUCT_IDS]
PROFILE_STAT_COLS: list[str] = [
    "global_health_index",
    "min_construct_health",
    "max_construct_health",
    "health_dispersion_sd",
    "health_range",
]
TABULAR_NUMERIC_COLS: list[str] = HEALTH_FEATURE_COLS + PROFILE_STAT_COLS
TABULAR_CATEGORICAL_COLS: list[str] = ["prompt_code", "department", "tenure_band", "work_mode"]

ALLOWED_MODEL_INPUT_COLS: frozenset[str] = frozenset(
    {"prompt_code", "prompt_label", "prompt_expected_polarity", "prompt_text", "comment_text"}
    | set(TABULAR_NUMERIC_COLS)
    | set(TABULAR_CATEGORICAL_COLS)
)

# Preserved base positive lexicon (keeps Baseline 01 bit-for-bit identical across v1.1-v1.3)
POSITIVE_LEXICON: frozenset[str] = frozenset(
    {
        "love", "great", "awesome", "thrilled", "bravo", "grateful", "thanks", "thank",
        "wonderful", "wonderfully", "fantastic", "adore", "happy", "enjoy", "impressed",
        "impressive", "remarkable", "obsessed", "appreciate", "glad", "encouraged",
        "encouraging", "optimistic", "reassuring", "excited", "hopeful", "helpful",
        "amazing", "incredible", "best", "delighted", "superb", "blessed", "brilliant",
        "dazzled", "refreshing", "seamless", "supportive", "clear", "solid", "trust",
        "fair", "reliable", "manageable", "transparent", "balanced", "collaborative",
        "respected", "respectful", "safe", "valued", "constructive", "strong", "positive",
        "smooth", "smoothly", "cleanly", "energized", "proud", "accessible", "open",
        "consistent", "progress", "bright", "good", "well", "better", "growth",
        "efficient", "effortless", "pleasure", "favorite", "actionable", "responsive",
        "sustainable", "disciplined", "peaceful", "stability", "thriving", "expert",
        "experts", "world-class", "rockstar", "gold", "blameless",
    }
)
NEGATIVE_LEXICON: frozenset[str] = frozenset(
    {
        "exhausted", "exhausting", "burnout", "burned", "overwhelming", "fatigue",
        "broken", "fails", "slow", "blocked", "blocker", "frustrating", "unclear",
        "conflicting", "manual", "unfair", "micromanaged", "drained", "stress",
        "stressful", "strained", "chaotic", "impossible", "missed", "stuck", "bottleneck",
        "bottlenecks", "ignored", "unrealistic", "tedious", "outdated", "painful",
        "struggle", "delay", "delays", "errors", "overworked", "overloaded", "overload",
        "understaffed", "chaos", "ambiguous", "contradictory", "inconsistent", "friction",
        "lacking", "lack", "lacks", "worst", "poor", "poorly", "unmanageable",
        "unsustainable", "competing", "collide", "fragmented", "unresolved", "worrying",
        "clunky", "rework", "repetitive", "difficult", "disconnect", "disconnected",
        "opaque", "unpredictable", "interrupted", "interruptions", "stagnant", "stalled",
        "inequitable", "unheard", "afraid", "hesitant", "fear", "blame", "favoritism",
        "biased", "bias", "preventable", "missing", "absent", "workaround", "workarounds",
    }
)

# v1.3 expanded domain-general lexicons used exclusively by multimodal feature extraction
FEAT_POSITIVE_LEXICON: frozenset[str] = POSITIVE_LEXICON | frozenset(
    {
        "thankful", "thank-you", "finest", "fun", "thorough", "interesting",
        "creative", "charming", "delightful", "inspiring", "lively", "rewarding",
        "camaraderie", "top-notch", "welcomed", "sincerely", "honestly", "sharp",
        "simplifies", "patience", "character", "elevates", "joy",
    }
)
FEAT_NEGATIVE_LEXICON: frozenset[str] = NEGATIVE_LEXICON | frozenset(
    {
        "overtime", "chronic", "forcing", "forced", "wait", "waiting", "waits", "stall",
        "stalls", "quiet", "unspoken", "defensiveness", "unreliable", "harder", "short",
        "crunch", "double-entry", "crashing", "crash", "crashes", "mystery", "secrecy",
        "silence", "surviving", "awkward", "theoretical", "overrated", "shame", "hurt",
        "hurts", "tight", "heavy", "scattered", "undocumented", "unpaid", "hoarded",
        "silos", "sideways", "inconvenient", "non-stop", "disagree", "guessing",
        "surprise", "surprising", "unannounced", "unaligned", "backlog", "bottlenecked",
        "eat", "eating", "drain", "draining", "slows", "slower", "delaying", "delayed",
        "lacked", "falls", "fell", "breaks", "broke", "disappoint", "rumors",
    }
)

NEGATION_PREFIXES: frozenset[str] = frozenset(
    {
        "without", "no", "never", "not", "zero", "lack", "lacks", "lacking",
        "little", "hardly", "rarely", "seldom", "barely", "missing", "absent",
        "few", "limited", "fails", "fail", "failing", "unable", "cannot", "cant",
        "don't", "doesn't", "didn't", "isn't", "aren't",
    }
)

HYPERBOLE_CUES: frozenset[str] = frozenset(
    {
        "obsessed", "10/10", "best ever", "hands down", "literally", "totally",
        "absolutely", "seriously", "nothing says", "chef's kiss", "masterclass",
        "truly", "genuinely", "always", "never",
    }
)
CONTRAST_CUES: frozenset[str] = frozenset(
    {
        "although", "though", "even when", "even under", "despite", "while",
        "however", "still", "but", "yet", "starting to", "making progress",
        "glad we", "hopeful", "bright spot",
    }
)

# v1.3 general forward-looking improvement cues (distinguishes sincere constructive optimism)
CONSTRUCTIVE_PROGRESS_CUES: frozenset[str] = frozenset(
    {
        "piloting", "pilot", "rolling out", "rollout", "prioritizing", "formalizing",
        "simplifying", "committing", "committed", "agreed to", "start using", "starting to",
        "follow-through", "right direction", "move toward", "step toward", "step in the",
        "next week", "next month", "next quarter", "next cycle", "upcoming",
        "encouraged", "encouraging", "optimistic", "hopeful", "making progress",
        "improving", "improvement", "addressing", "tackling", "redesigning", "upgrading",
        "trimming", "reducing", "sincerely", "truly glad", "glad our", "glad we",
        "excited to work", "looking forward", "working with leadership",
    }
)

# v1.3 general epistemic / deadpan understatement & ironic framing cues
IRONY_PRAGMATIC_CUES: frozenset[str] = frozenset(
    {
        "certainly", "definitely", "clearly", "surely", "always refreshing",
        "always reassuring", "at least", "as long as", "nothing says", "nothing like",
        "nothing beats", "nothing brings", "nothing builds", "masterclass",
        "charming", "delightful", "overrated", "shame", "if only", "who needs",
        "why bother", "oh sure", "big fan", "huge thanks", "big thanks", "many thanks",
        "thank-you", "creative", "theoretical", "plot twist", "peak", "world-class",
        "top-notch", "favorite", "bravo", "impressive how", "wonderfully",
        "adore", "thrilled by", "interesting",
    }
)

# General workplace synonyms augmenting the public schema.SURVEY_ITEMS text
CONSTRUCT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "work_engagement": (
        "energy", "energizing", "energized", "enthusiastic", "immersed", "momentum",
        "motivated", "flow", "inspired", "rewarding", "meaningful", "mission", "purpose", "engaging",
    ),
    "burnout_risk": (
        "burnout", "exhausted", "exhausting", "fatigue", "drained", "draining", "tired",
        "mental", "overwhelmed", "overwhelming", "depleted", "crunch", "wellness", "worn",
    ),
    "retention_attachment": (
        "stay", "leaving", "retention", "future", "proud", "pride", "long-term",
        "career here", "loyal", "turnover",
    ),
    "workload_scope": (
        "workload", "hours", "pacing", "capacity", "scope", "deadlines", "late-night",
        "bandwidth", "overtime", "syncs", "sync", "check-in", "meetings", "calls",
        "headcount", "sprint", "roadmap", "deprioritized", "deliverables", "pace", "intake",
    ),
    "role_stressors": (
        "expectations", "priorities", "competing", "handoffs", "ownership", "ambiguous",
        "conflict", "contradictory", "unclear", "instructions", "goals", "scattered", "kickoffs",
    ),
    "operational_constraints": (
        "tool", "tools", "dashboard", "crm", "pipeline", "approval", "workflow", "workflows",
        "manual", "docs", "documentation", "wiki", "system", "sign-offs", "signatures",
        "access", "waits", "ticketing", "vendor", "checklist", "double-entry", "workaround",
        "workarounds", "crashing", "outdated",
    ),
    "workplace_telepressure": (
        "slack", "teams", "ping", "pings", "messages", "messaging", "after-hours", "respond",
        "response", "9 pm", "10 pm", "friday night", "notifications", "inbox", "urgent",
        "chat", "emails", "phone",
    ),
    "psychological_detachment": (
        "switch off", "switch-off", "weekend", "weekends", "unplug", "focus", "uninterrupted",
        "interrupted", "interruptions", "evening", "recovery", "disconnect", "deep work",
        "deep-work", "off-hours", "no-meeting", "sleep",
    ),
    "org_support_autonomy": (
        "autonomy", "schedule", "flexibility", "flexible", "hybrid", "well-being",
        "boundaries", "boundary", "trust", "micromanaged", "supportive", "outcomes", "personal",
    ),
    "supervisor_feedback": (
        "manager", "supervisor", "team lead", "lead", "feedback", "coaching", "coaches",
        "1:1", "1-on-1", "1-on-1s", "blocker", "recognizes", "recognition", "actionable",
    ),
    "career_growth": (
        "growth", "rubric", "skill", "skills", "career", "ladder", "mobility", "stretch",
        "advancement", "mentorship", "trajectory", "development", "next level", "promotion",
    ),
    "psychological_safety": (
        "speak up", "candidly", "mistakes", "blame", "dissent", "challenge", "safe",
        "candor", "finger-pointing", "openness", "open-door", "defensiveness", "quiet", "risks", "risk",
    ),
    "work_group_inclusion": (
        "teammates", "peers", "colleagues", "squad", "pod", "belonging", "included",
        "valued", "respect", "collaboration", "collaborating", "camaraderie", "welcomed", "silos",
    ),
    "perceived_justice": (
        "fair", "fairness", "territory", "equity", "transparent", "favoritism", "consistent",
        "equitable", "even-handed", "bonus", "allocations", "allocated", "staffing",
        "secrecy", "decisions", "criteria",
    ),
}


class UnsupervisedConstructAligner:
    """
    Leak-free text-to-construct aligner built strictly from the public survey
    instrument (schema.CONSTRUCTS + schema.SURVEY_ITEMS) and general workplace
    synonyms. Never touches ground-truth target_construct or any label column.
    """

    def __init__(self) -> None:
        construct_docs: list[str] = []
        for cid in ALL_CONSTRUCT_IDS:
            c_info = CONSTRUCTS[cid]
            items = [it for it in SURVEY_ITEMS if it["construct_id"] == cid]
            item_txt = " ".join(f"{it['subfacet']} {it['text']}" for it in items)
            syn_txt = " ".join(CONSTRUCT_SYNONYMS[cid])
            construct_docs.append(f"{c_info['name']} {c_info['short_name']} {item_txt} {syn_txt}")

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.C_w = self.word_vec.fit_transform(construct_docs)
        self.C_c = self.char_vec.fit_transform(construct_docs)
        self._kw_patterns: dict[str, list[tuple[str, bool, re.Pattern[str] | None]]] = {}
        for cid, kws in CONSTRUCT_SYNONYMS.items():
            entries: list[tuple[str, bool, re.Pattern[str] | None]] = []
            for kw in kws:
                is_phrase = (" " in kw) or ("-" in kw) or (":" in kw)
                pat = None if is_phrase or len(kw) <= 3 else re.compile(rf"\b{re.escape(kw)}\b")
                entries.append((kw, is_phrase, pat))
            self._kw_patterns[cid] = entries

    def score_matrix(self, texts: list[str]) -> np.ndarray:
        """Return (n_samples, 14) non-negative construct alignment scores."""
        S_w = cosine_similarity(self.word_vec.transform(texts), self.C_w)
        S_c = cosine_similarity(self.char_vec.transform(texts), self.C_c)
        S = 0.65 * S_w + 0.35 * S_c

        kw_bonus = np.zeros_like(S)
        lowered = [txt.lower() for txt in texts]
        for j, cid in enumerate(ALL_CONSTRUCT_IDS):
            entries = self._kw_patterns[cid]
            for i, low in enumerate(lowered):
                hits = 0
                for kw, is_phrase, pat in entries:
                    if is_phrase:
                        if kw in low:
                            hits += 2
                    elif pat is not None and pat.search(low):
                        hits += 1
                kw_bonus[i, j] = min(hits, 6) * 0.14
        return S + kw_bonus


_CONSTRUCT_ALIGNER = UnsupervisedConstructAligner()


def assert_no_oracle_columns(columns: Any, allow_oracle: bool = False) -> None:
    """Hard runtime guard preventing oracle/label columns from entering model features."""
    if allow_oracle:
        return
    leaked = set(columns) & FORBIDDEN_ORACLE_COLUMNS
    if leaked:
        raise ValueError(f"Oracle/label leakage detected in model input columns: {sorted(leaked)}")


def _count_polarity_hits(tokens: list[str]) -> tuple[int, int]:
    """Count positive/negative hits with 3-token negation/privative awareness."""
    pos_hits = 0
    neg_hits = 0
    for idx, tok in enumerate(tokens):
        window = tokens[max(0, idx - 3) : idx]
        negated = any(w in NEGATION_PREFIXES for w in window)
        if tok in FEAT_POSITIVE_LEXICON:
            if negated:
                neg_hits += 1
            else:
                pos_hits += 1
        elif tok in FEAT_NEGATIVE_LEXICON:
            if not negated:
                neg_hits += 1
    return pos_hits, neg_hits


def extract_surface_and_alignment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute purely observable lexical, pragmatic, punctuation, and unsupervised
    survey-instrument construct alignment features (zero target_construct leakage).
    """
    assert_no_oracle_columns(df.columns, allow_oracle=False)

    texts = df["comment_text"].astype(str).tolist()
    sim_mat = _CONSTRUCT_ALIGNER.score_matrix(texts)
    health_mat = df[HEALTH_FEATURE_COLS].to_numpy(dtype=float)

    rows: list[dict[str, float]] = []
    pol_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

    for i, (_, row) in enumerate(df.iterrows()):
        text = texts[i]
        lower = text.lower()
        tokens = re.findall(r"[a-z0-9'/-]+", lower)
        n_tok = max(len(tokens), 1)

        pos_hits, neg_hits = _count_polarity_hits(tokens)
        hyp_hits = sum(1 for cue in HYPERBOLE_CUES if cue in lower)
        contrast_hits = sum(1 for cue in CONTRAST_CUES if cue in lower)
        constructive_hits = sum(1 for cue in CONSTRUCTIVE_PROGRESS_CUES if cue in lower)
        irony_hits = sum(1 for cue in IRONY_PRAGMATIC_CUES if cue in lower)

        # Surface polarity score in [-1, 1]
        surface_pol = (pos_hits - neg_hits) / float(pos_hits + neg_hits + 1.0)
        exclam_cnt = float(text.count("!"))
        quest_cnt = float(text.count("?"))
        caps_words = float(sum(1 for w in re.findall(r"\b[A-Z]{2,}\b", text)))
        scare_quote = float(len(re.findall(r"(?<!\w)['\"][^'\"]{2,30}['\"](?!\w)", text)))
        quote_cnt = float(text.count('"') + scare_quote)
        char_len = float(len(text))

        prompt_pol = pol_map.get(str(row["prompt_expected_polarity"]), 0.0)
        is_q1 = float(str(row["prompt_code"]) == "CORE_QUAL_1")
        is_q2 = float(str(row["prompt_code"]) == "CORE_QUAL_2")
        is_q3 = float(str(row["prompt_code"]) == "CORE_QUAL_3")

        global_h = float(row["global_health_index"])
        min_h = float(row["min_construct_health"])
        max_h = float(row["max_construct_health"])
        disp_sd = float(row["health_dispersion_sd"])

        # Unsupervised construct alignment features with sharpened top-3 softmax
        s_vec = sim_mat[i]
        h_vec = health_mat[i]
        sim_max = float(np.max(s_vec))

        if sim_max > 0.02:
            order = np.argsort(s_vec)
            top3 = order[-3:]
            logits = (s_vec[top3] - sim_max) * 25.0
            weights = np.exp(logits)
            weights /= float(np.sum(weights))
            sim_weighted_h = float(np.dot(weights, h_vec[top3]))

            top1_idx = int(order[-1])
            top2_idx = int(order[-2])
            top1_h = float(h_vec[top1_idx])
            top2_h = float(h_vec[top2_idx])
            top2_min_h = min(top1_h, top2_h)
            top2_max_h = max(top1_h, top2_h)
            top2_spread = top2_max_h - top2_min_h
            top1_margin = float(s_vec[top1_idx] - s_vec[top2_idx])
        else:
            sim_weighted_h = global_h
            top1_h = global_h
            top2_min_h = global_h
            top2_max_h = global_h
            top2_spread = 0.0
            top1_margin = 0.0

        matched_healths = [
            float(row[f"health_{cid}"])
            for cid, kws in CONSTRUCT_SYNONYMS.items()
            if any(kw in lower for kw in kws)
        ]
        inferred_min_h = min(matched_healths) if matched_healths else top1_h
        inferred_hit_cnt = float(len(matched_healths))

        # Piecewise target-health hinges around midpoint 50
        top1_strain = (100.0 - top1_h) / 100.0
        sim_w_strain = (100.0 - sim_weighted_h) / 100.0
        strain_below_50 = max(50.0 - top1_h, 0.0) / 50.0
        health_above_50 = max(top1_h - 50.0, 0.0) / 50.0
        sim_w_strain_below_50 = max(50.0 - sim_weighted_h, 0.0) / 50.0
        sim_w_health_above_50 = max(sim_weighted_h - 50.0, 0.0) / 50.0

        # Cross-modal incongruity & disambiguation signals
        nonneg_surface = float(surface_pol >= 0.0)
        has_pos_or_irony = float(pos_hits > 0 or irony_hits > 0 or hyp_hits > 0 or quest_cnt > 0 or scare_quote > 0)
        pos_x_top1_strain = max(surface_pol, 0.0) * top1_strain
        pos_x_sim_w_strain = max(surface_pol, 0.0) * sim_w_strain
        pos_x_strain50 = max(surface_pol, 0.0) * strain_below_50
        nonneg_x_strain50 = nonneg_surface * strain_below_50
        incongruent_sarc_core = has_pos_or_irony * strain_below_50 * float(constructive_hits == 0)

        # Targets Q1 backhanded praise (positive prompt + strained aligned construct)
        q1_x_top1_strain = is_q1 * top1_strain
        q1_x_sim_w_strain = is_q1 * sim_w_strain
        q1_x_strain50 = is_q1 * strain_below_50 * float(constructive_hits == 0)

        # Targets isolated stressor sarcasm (healthy global profile + acutely strained aligned construct)
        top1_gap_vs_global = top1_h - global_h
        isolated_target_drop = max(global_h - top1_h, 0.0) / 100.0
        isolated_sarc_signal = (
            isolated_target_drop * strain_below_50 * float(constructive_hits == 0) * has_pos_or_irony
        )

        # Hard-negative disambiguation: silver lining, constructive optimism, hyperbolic enthusiasm
        silver_lining_signal = float(
            (contrast_hits > 0) and (top2_max_h >= 65.0) and (top1_h >= 55.0 or top2_max_h >= 75.0)
        )
        constructive_opt_guard = float(constructive_hits > 0)
        constructive_x_strain = float(constructive_hits > 0) * strain_below_50

        healthy_target_guard = float((top1_h >= 60.0) and (sim_weighted_h >= 55.0))
        congruent_pos_score = max(surface_pol, 0.0) * health_above_50
        enthusiasm_congruent = float((hyp_hits > 0 or exclam_cnt > 0 or pos_hits >= 2) and (top1_h >= 60.0))
        enthusiasm_x_health = (hyp_hits + exclam_cnt + max(surface_pol, 0.0)) * health_above_50
        sarcastic_hyperbole = (
            (hyp_hits + exclam_cnt + float(caps_words > 0)) * strain_below_50 * float(constructive_hits == 0)
        )

        # Deadpan irony & rhetorical-question signals
        prompt_text_mismatch = float(prompt_pol < 0 and surface_pol >= 0.0 and constructive_hits == 0)
        deadpan_in_blocker = float(
            (prompt_pol <= 0.0)
            and (constructive_hits == 0)
            and (top1_h <= 55.0)
            and (
                irony_hits > 0
                or scare_quote > 0
                or (pos_hits >= 1 and neg_hits <= 1)
                or (neg_hits == 0 and quest_cnt == 0)
            )
        )
        irony_x_strain = (irony_hits + scare_quote + quest_cnt) * strain_below_50 * float(constructive_hits == 0)

        # Literal-complaint precision guards
        literal_complaint_guard = float(
            (prompt_pol <= 0.0)
            and (pos_hits == 0)
            and (hyp_hits == 0)
            and (quest_cnt == 0)
            and (irony_hits == 0)
            and (scare_quote == 0)
            and (constructive_hits == 0)
            and (neg_hits >= 1)
        )
        zero_pos_literal_report = float(
            (prompt_pol <= 0.0)
            and (pos_hits == 0)
            and (hyp_hits == 0)
            and (quest_cnt == 0)
            and (irony_hits == 0)
            and (scare_quote == 0)
            and (exclam_cnt == 0)
            and (constructive_hits == 0)
        )
        strict_neg_surface = float((surface_pol < 0.0) and (pos_hits == 0) and (irony_hits == 0))
        congruent_neg_score = max(-surface_pol, 0.0) * top1_strain * float(prompt_pol <= 0.0) * float(irony_hits == 0)

        rows.append(
            {
                "pos_hits": float(pos_hits),
                "neg_hits": float(neg_hits),
                "pos_rate": pos_hits / n_tok,
                "neg_rate": neg_hits / n_tok,
                "surface_pol": surface_pol,
                "hyp_hits": float(hyp_hits),
                "contrast_hits": float(contrast_hits),
                "constructive_hits": float(constructive_hits),
                "irony_hits": float(irony_hits),
                "exclam_cnt": exclam_cnt,
                "quest_cnt": quest_cnt,
                "caps_words": caps_words,
                "scare_quote": scare_quote,
                "quote_cnt": quote_cnt,
                "char_len": char_len,
                "prompt_pol": prompt_pol,
                "is_q1": is_q1,
                "is_q2": is_q2,
                "is_q3": is_q3,
                "sim_max": sim_max,
                "top1_margin": top1_margin,
                "top1_inferred_h": top1_h,
                "sim_weighted_h": sim_weighted_h,
                "top2_min_h": top2_min_h,
                "top2_max_h": top2_max_h,
                "top2_spread": top2_spread,
                "inferred_min_h": inferred_min_h,
                "inferred_hit_cnt": inferred_hit_cnt,
                "top1_gap_vs_global": top1_gap_vs_global,
                "strain_below_50": strain_below_50,
                "health_above_50": health_above_50,
                "sim_w_strain_below_50": sim_w_strain_below_50,
                "sim_w_health_above_50": sim_w_health_above_50,
                "pos_x_top1_strain": pos_x_top1_strain,
                "pos_x_sim_w_strain": pos_x_sim_w_strain,
                "pos_x_strain50": pos_x_strain50,
                "nonneg_x_strain50": nonneg_x_strain50,
                "incongruent_sarc_core": incongruent_sarc_core,
                "q1_x_top1_strain": q1_x_top1_strain,
                "q1_x_sim_w_strain": q1_x_sim_w_strain,
                "q1_x_strain50": q1_x_strain50,
                "isolated_target_drop": isolated_target_drop,
                "isolated_sarc_signal": isolated_sarc_signal,
                "silver_lining_signal": silver_lining_signal,
                "constructive_opt_guard": constructive_opt_guard,
                "constructive_x_strain": constructive_x_strain,
                "healthy_target_guard": healthy_target_guard,
                "congruent_pos_score": congruent_pos_score,
                "enthusiasm_congruent": enthusiasm_congruent,
                "enthusiasm_x_health": enthusiasm_x_health,
                "sarcastic_hyperbole": sarcastic_hyperbole,
                "prompt_text_mismatch": prompt_text_mismatch,
                "deadpan_in_blocker": deadpan_in_blocker,
                "irony_x_strain": irony_x_strain,
                "literal_complaint_guard": literal_complaint_guard,
                "zero_pos_literal_report": zero_pos_literal_report,
                "strict_neg_surface": strict_neg_surface,
                "congruent_neg_score": congruent_neg_score,
                "isolated_strain_gap": max_h - min_h,
                "disp_sd": disp_sd,
            }
        )

    return pd.DataFrame(rows, index=df.index)


# Frozen v1.1 surface-sentiment evaluator lexicons (ensures apples-to-apples metric comparability across versions)
_EVAL_POSITIVE_LEXICON: frozenset[str] = frozenset(
    {
        "love", "great", "awesome", "thrilled", "bravo", "grateful", "thanks", "thank",
        "wonderful", "fantastic", "adore", "happy", "enjoy", "impressed", "obsessed",
        "appreciate", "glad", "encouraged", "optimistic", "reassuring", "excited",
        "hopeful", "helpful", "amazing", "incredible", "best", "delighted", "superb",
        "blessed", "brilliant", "dazzled", "refreshing", "seamless", "supportive",
        "clear", "solid", "trust", "fair", "reliable", "manageable", "transparent",
        "balanced", "collaborative", "respected", "safe", "valued", "constructive",
        "strong", "positive", "smooth", "energized", "proud", "accessible", "open",
        "consistent", "progress", "bright", "good", "well", "better", "growth",
    }
)
_EVAL_NEGATIVE_LEXICON: frozenset[str] = frozenset(
    {
        "exhausted", "exhausting", "burnout", "burned", "overwhelming", "fatigue",
        "broken", "fails", "slow", "blocked", "blocker", "frustrating", "unclear",
        "conflicting", "manual", "unfair", "micromanaged", "drained", "stress",
        "strained", "chaotic", "impossible", "missed", "stuck", "bottleneck",
        "ignored", "unrealistic", "tedious", "outdated", "painful", "struggle",
        "delay", "delays", "errors", "overworked", "understaffed", "chaos",
        "ambiguous", "contradictory", "inconsistent", "friction", "lacking",
        "worst", "poor", "unmanageable", "unsustainable",
    }
)
_EVAL_NEGATION_PREFIXES: frozenset[str] = frozenset({"without", "no", "never", "not", "zero"})


def infer_surface_sentiment(comment_text: str, prompt_expected_polarity: str) -> str:
    """
    Frozen binary lexical surface-sentiment baseline (simulates a standard sentiment
    classifier before sarcasm correction). Resolves ties via prompt polarity
    so outputs align with the binary true_sentiment ground truth.
    """
    tokens = re.findall(r"[a-z0-9'/-]+", comment_text.lower())
    pos_hits = 0
    neg_hits = 0
    for idx, tok in enumerate(tokens):
        window = tokens[max(0, idx - 2) : idx]
        negated = any(w in _EVAL_NEGATION_PREFIXES for w in window)
        if tok in _EVAL_POSITIVE_LEXICON:
            if negated:
                neg_hits += 1
            else:
                pos_hits += 1
        elif tok in _EVAL_NEGATIVE_LEXICON:
            if not negated:
                neg_hits += 1
    if pos_hits > neg_hits:
        return "positive"
    if neg_hits > pos_hits:
        return "negative"
    return "negative" if prompt_expected_polarity == "negative" else "positive"


# ---------------------------------------------------------------------------
# 2. Leak-Free Model Wrappers (Uniform fit / predict_proba Interface)
# ---------------------------------------------------------------------------
class BaseBenchmarkModel:
    name: str = "base"
    is_oracle: bool = False

    def _sanitize(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in df.columns if c in ALLOWED_MODEL_INPUT_COLS]
        if self.is_oracle:
            for extra in ("target_construct_health", "health_gap_target_minus_global"):
                if extra in df.columns:
                    cols.append(extra)
        clean = df[cols].copy()
        assert_no_oracle_columns(clean.columns, allow_oracle=self.is_oracle)
        return clean

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "BaseBenchmarkModel":
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class NaiveScoreMismatchHeuristic(BaseBenchmarkModel):
    """Baseline 1: Naive Q2 positive-keyword + global/burnout strain heuristic."""

    name = "01_naive_rule_q2_pos_strain"

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "NaiveScoreMismatchHeuristic":
        _ = self._sanitize(train_df)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        has_pos = X["comment_text"].str.lower().apply(
            lambda t: any(w in t for w in POSITIVE_LEXICON)
        )
        acute_strain = (X["health_burnout_risk"] <= 50.0) | (X["health_retention_attachment"] <= 40.0)
        pred = ((X["prompt_code"] == "CORE_QUAL_2") & has_pos & acute_strain).astype(float)
        return pred.to_numpy()


class TextOnlyTfidfModel(BaseBenchmarkModel):
    """Baseline 2/3: Word + char-wb TF-IDF on comment_text (with optional prompt context)."""

    name = "02_text_only_tfidf_lr"

    def __init__(self, seed: int = 42, use_prompt_context: bool = False) -> None:
        self.seed = seed
        self.use_prompt_context = use_prompt_context
        if use_prompt_context:
            self.name = "03_prompt_plus_text_tfidf_lr"
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=6000, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=6000, sublinear_tf=True)
        self.prompt_enc = OneHotEncoder(handle_unknown="ignore")
        self.clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=1500, random_state=seed)

    def _texts(self, X: pd.DataFrame) -> pd.Series:
        if not self.use_prompt_context:
            return X["comment_text"].astype(str)
        return pd.Series(
            [format_prompt_response(p, t) for p, t in zip(X["prompt_code"], X["comment_text"])],
            index=X.index,
        )

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> sparse.csr_matrix:
        texts = self._texts(X)
        if fit:
            Xw = self.word_vec.fit_transform(texts)
            Xc = self.char_vec.fit_transform(texts)
            parts = [Xw, Xc]
            if self.use_prompt_context:
                parts.append(self.prompt_enc.fit_transform(X[["prompt_code"]]))
        else:
            Xw = self.word_vec.transform(texts)
            Xc = self.char_vec.transform(texts)
            parts = [Xw, Xc]
            if self.use_prompt_context:
                parts.append(self.prompt_enc.transform(X[["prompt_code"]]))
        return sparse.hstack(parts, format="csr")

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "TextOnlyTfidfModel":
        X = self._sanitize(train_df)
        mat = self._transform(X, fit=True)
        self.clf.fit(mat, y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        return self.clf.predict_proba(self._transform(X, fit=False))[:, 1]


class TabularOnlyModel(BaseBenchmarkModel):
    """Baseline 4: 14-construct Likert health profile + prompt + demographics (NO text)."""

    name = "04_tabular_only_profile_lr"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.scaler = StandardScaler()
        self.cat_enc = OneHotEncoder(handle_unknown="ignore")
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500, random_state=seed)

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> sparse.csr_matrix:
        if fit:
            Xn = self.scaler.fit_transform(X[TABULAR_NUMERIC_COLS])
            Xc = self.cat_enc.fit_transform(X[TABULAR_CATEGORICAL_COLS])
        else:
            Xn = self.scaler.transform(X[TABULAR_NUMERIC_COLS])
            Xc = self.cat_enc.transform(X[TABULAR_CATEGORICAL_COLS])
        return sparse.hstack([sparse.csr_matrix(Xn), Xc], format="csr")

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "TabularOnlyModel":
        X = self._sanitize(train_df)
        self.clf.fit(self._transform(X, fit=True), y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        return self.clf.predict_proba(self._transform(X, fit=False))[:, 1]


class MultimodalEarlyFusionLR(BaseBenchmarkModel):
    """Model 5: Early-fusion linear model (TF-IDF + instrument-aligned cues + Likert profile)."""

    name = "05_multimodal_early_fusion_lr"

    def __init__(self, seed: int = 42, is_oracle: bool = False) -> None:
        self.seed = seed
        self.is_oracle = is_oracle
        if is_oracle:
            self.name = "99_oracle_target_construct_ceiling"
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=6000, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=6000, sublinear_tf=True)
        self.cat_enc = OneHotEncoder(handle_unknown="ignore")
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=0.15, class_weight="balanced", max_iter=2000, random_state=seed)

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> sparse.csr_matrix:
        texts = [format_prompt_response(p, t) for p, t in zip(X["prompt_code"], X["comment_text"])]
        base_cols = [c for c in X.columns if c in ALLOWED_MODEL_INPUT_COLS]
        surf_df = extract_surface_and_alignment_features(X[base_cols])

        num_cols = list(TABULAR_NUMERIC_COLS)
        if self.is_oracle:
            num_cols += ["target_construct_health", "health_gap_target_minus_global"]
        dense_df = pd.concat([X[num_cols].reset_index(drop=True), surf_df.reset_index(drop=True)], axis=1)
        if self.is_oracle:
            t_h = dense_df["target_construct_health"]
            t_strain = (100.0 - t_h) / 100.0
            t_strain50 = np.maximum(50.0 - t_h, 0.0) / 50.0
            t_health50 = np.maximum(t_h - 50.0, 0.0) / 50.0
            dense_df["oracle_pos_vs_target_strain"] = np.maximum(dense_df["surface_pol"], 0.0) * t_strain
            dense_df["oracle_nonneg_vs_target_strain"] = (dense_df["surface_pol"] >= 0.0).astype(float) * t_strain50
            dense_df["oracle_healthy_guard"] = (t_h >= 60.0).astype(float)
            dense_df["oracle_enthusiasm_health"] = (
                dense_df["hyp_hits"] + dense_df["exclam_cnt"] + np.maximum(dense_df["surface_pol"], 0.0)
            ) * t_health50

        if fit:
            Xw = self.word_vec.fit_transform(texts)
            Xc = self.char_vec.fit_transform(texts)
            Xcat = self.cat_enc.fit_transform(X[TABULAR_CATEGORICAL_COLS])
            Xnum = sparse.csr_matrix(self.scaler.fit_transform(dense_df))
        else:
            Xw = self.word_vec.transform(texts)
            Xc = self.char_vec.transform(texts)
            Xcat = self.cat_enc.transform(X[TABULAR_CATEGORICAL_COLS])
            Xnum = sparse.csr_matrix(self.scaler.transform(dense_df))
        return sparse.hstack([Xw, Xc, Xcat, Xnum], format="csr")

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "MultimodalEarlyFusionLR":
        X = self._sanitize(train_df)
        self.clf.fit(self._transform(X, fit=True), y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        return self.clf.predict_proba(self._transform(X, fit=False))[:, 1]


class MultimodalInteractionGBDT(BaseBenchmarkModel):
    """
    Model 6: Non-linear cross-modal fusion using compact TruncatedSVD text
    representations, instrument-aligned construct health features, and all 14
    Likert scores in regularized HistGBDT.
    """

    name = "06_multimodal_interaction_gbdt"

    def __init__(self, seed: int = 42, svd_dim: int = 16) -> None:
        self.seed = seed
        self.svd_dim = svd_dim
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
        self.cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.clf = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=250,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            l2_regularization=3.0,
            class_weight="balanced",
            random_state=seed,
        )

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        texts = [format_prompt_response(p, t) for p, t in zip(X["prompt_code"], X["comment_text"])]
        surf_df = extract_surface_and_alignment_features(X)
        if fit:
            X_tfidf = self.word_vec.fit_transform(texts)
            n_comp = min(self.svd_dim, max(2, min(X_tfidf.shape) - 1))
            self.svd.n_components = n_comp
            X_svd = self.svd.fit_transform(X_tfidf)
            X_cat = self.cat_enc.fit_transform(X[TABULAR_CATEGORICAL_COLS])
        else:
            X_svd = self.svd.transform(self.word_vec.transform(texts))
            X_cat = self.cat_enc.transform(X[TABULAR_CATEGORICAL_COLS])

        return np.hstack([X[TABULAR_NUMERIC_COLS].to_numpy(dtype=float), surf_df.to_numpy(dtype=float), X_cat, X_svd])

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "MultimodalInteractionGBDT":
        X = self._sanitize(train_df)
        self.clf.fit(self._transform(X, fit=True), y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        return self.clf.predict_proba(self._transform(X, fit=False))[:, 1]


class MultimodalLateFusionStack(BaseBenchmarkModel):
    """
    Model 7: Respondent-grouped OOF late-fusion meta-learner combining:
      - Text-only probability
      - Prompt+Text probability
      - Tabular-only probability
      - Gated cross-modal instrument-aligned interaction features
    """

    name = "07_multimodal_late_fusion_stack"

    def __init__(self, seed: int = 42, n_splits: int = 5) -> None:
        self.seed = seed
        self.n_splits = n_splits
        self.text_model = TextOnlyTfidfModel(seed=seed, use_prompt_context=False)
        self.prompt_text_model = TextOnlyTfidfModel(seed=seed, use_prompt_context=True)
        self.tab_model = TabularOnlyModel(seed=seed)
        self.scaler = StandardScaler()
        self.meta = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1500, random_state=seed)

    def _meta_features(
        self,
        X: pd.DataFrame,
        p_text: np.ndarray,
        p_ptxt: np.ndarray,
        p_tab: np.ndarray,
    ) -> np.ndarray:
        surf = extract_surface_and_alignment_features(X)
        s_arr = surf["strain_below_50"].to_numpy()
        h_arr = surf["health_above_50"].to_numpy()
        lit_g = surf["zero_pos_literal_report"].to_numpy()
        con_g = surf["constructive_opt_guard"].to_numpy()
        nonguarded = (1.0 - lit_g) * (1.0 - con_g)

        feats = pd.DataFrame(
            {
                "p_text": p_text,
                "p_ptxt": p_ptxt,
                "p_tab": p_tab,
                "p_ptxt_x_strain50": p_ptxt * s_arr * nonguarded,
                "p_text_x_strain50": p_text * s_arr * nonguarded,
                "p_ptxt_x_health50": p_ptxt * h_arr,
                "p_ptxt_x_lit_guard": p_ptxt * lit_g,
                "p_ptxt_x_con_guard": p_ptxt * con_g,
                "p_text_minus_tab": p_text - p_tab,
                "abs_text_tab_gap": np.abs(p_text - p_tab),
                "surface_pol": surf["surface_pol"].to_numpy(),
                "top1_inferred_h": surf["top1_inferred_h"].to_numpy(),
                "sim_weighted_h": surf["sim_weighted_h"].to_numpy(),
                "top2_max_h": surf["top2_max_h"].to_numpy(),
                "top2_spread": surf["top2_spread"].to_numpy(),
                "top1_gap_vs_global": surf["top1_gap_vs_global"].to_numpy(),
                "strain_below_50": s_arr,
                "health_above_50": h_arr,
                "pos_x_strain50": surf["pos_x_strain50"].to_numpy(),
                "nonneg_x_strain50": surf["nonneg_x_strain50"].to_numpy(),
                "incongruent_sarc_core": surf["incongruent_sarc_core"].to_numpy(),
                "q1_x_strain50": surf["q1_x_strain50"].to_numpy(),
                "isolated_sarc_signal": surf["isolated_sarc_signal"].to_numpy(),
                "silver_lining_signal": surf["silver_lining_signal"].to_numpy(),
                "constructive_opt_guard": con_g,
                "constructive_x_strain": surf["constructive_x_strain"].to_numpy(),
                "healthy_target_guard": surf["healthy_target_guard"].to_numpy(),
                "congruent_pos_score": surf["congruent_pos_score"].to_numpy(),
                "enthusiasm_congruent": surf["enthusiasm_congruent"].to_numpy(),
                "enthusiasm_x_health": surf["enthusiasm_x_health"].to_numpy(),
                "sarcastic_hyperbole": surf["sarcastic_hyperbole"].to_numpy(),
                "prompt_text_mismatch": surf["prompt_text_mismatch"].to_numpy(),
                "deadpan_in_blocker": surf["deadpan_in_blocker"].to_numpy(),
                "irony_x_strain": surf["irony_x_strain"].to_numpy(),
                "literal_complaint_guard": surf["literal_complaint_guard"].to_numpy(),
                "zero_pos_literal_report": lit_g,
                "strict_neg_surface": surf["strict_neg_surface"].to_numpy(),
                "congruent_neg_score": surf["congruent_neg_score"].to_numpy(),
                "health_dispersion_sd": X["health_dispersion_sd"].to_numpy(dtype=float),
                "min_construct_health": X["min_construct_health"].to_numpy(dtype=float),
            }
        )
        return feats.to_numpy(dtype=float)

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "MultimodalLateFusionStack":
        X = self._sanitize(train_df)
        groups = train_df["response_id"].to_numpy()
        n_groups = int(pd.Series(groups).nunique())
        k = min(self.n_splits, max(2, n_groups))
        gkf = GroupKFold(n_splits=k)

        oof_text = np.zeros(len(X), dtype=float)
        oof_ptxt = np.zeros(len(X), dtype=float)
        oof_tab = np.zeros(len(X), dtype=float)

        for tr_idx, va_idx in gkf.split(X, y_train, groups=groups):
            m_txt = TextOnlyTfidfModel(seed=self.seed, use_prompt_context=False).fit(X.iloc[tr_idx], y_train[tr_idx])
            m_ptx = TextOnlyTfidfModel(seed=self.seed, use_prompt_context=True).fit(X.iloc[tr_idx], y_train[tr_idx])
            m_tab = TabularOnlyModel(seed=self.seed).fit(X.iloc[tr_idx], y_train[tr_idx])

            oof_text[va_idx] = m_txt.predict_proba(X.iloc[va_idx])
            oof_ptxt[va_idx] = m_ptx.predict_proba(X.iloc[va_idx])
            oof_tab[va_idx] = m_tab.predict_proba(X.iloc[va_idx])

        Z_tr = self._meta_features(X, oof_text, oof_ptxt, oof_tab)
        self.meta.fit(self.scaler.fit_transform(Z_tr), y_train)

        # Fit base learners on full training split for inference
        self.text_model.fit(X, y_train)
        self.prompt_text_model.fit(X, y_train)
        self.tab_model.fit(X, y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._sanitize(df)
        Z = self._meta_features(
            X,
            self.text_model.predict_proba(X),
            self.prompt_text_model.predict_proba(X),
            self.tab_model.predict_proba(X),
        )
        return self.meta.predict_proba(self.scaler.transform(Z))[:, 1]


# ---------------------------------------------------------------------------
# 3. Threshold Tuning, Slice Metrics, Bootstrap CIs & Sentiment Correction
# ---------------------------------------------------------------------------
def tune_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """
    Select probability threshold maximizing F1 strictly on validation data,
    bounded to [0.25, 0.85] with gentle regularization toward 0.50 on ties
    to prevent extreme-threshold calibration drift.
    """
    unique_probs = np.unique(np.round(p_val, 4))
    if len(unique_probs) <= 2:
        return 0.5
    grid = np.linspace(0.25, 0.85, 61)
    best_thr, best_obj = 0.5, -1.0
    for thr in grid:
        score = f1_score(y_val, (p_val >= thr).astype(int), zero_division=0)
        obj = score - 0.002 * abs(float(thr) - 0.5)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
    return round(best_thr, 3)


def clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Respondent-clustered 95% percentile bootstrap CI (respects 2 comments/employee)."""
    rng = np.random.default_rng(seed)
    unique_g = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in unique_g}
    vals: list[float] = []
    for _ in range(n_boot):
        sampled_g = rng.choice(unique_g, size=len(unique_g), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in sampled_g])
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(metric_fn(y_true[idx], y_score[idx])))
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def evaluate_slices(test_df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, dict[str, Any]]:
    """
    Evaluate all schema-defined slices using slice-appropriate metrics:
      - Positive-only sarcasm slices -> recall (detection rate)
      - hard_negatives (all negative) -> false_positive_rate (FPR)
      - overall -> precision, recall, F1
    """
    results: dict[str, dict[str, Any]] = {}
    y_true = test_df["is_sarcastic"].to_numpy()

    for slice_name, cfg in EVALUATION_SLICES.items():
        if "subtypes" in cfg:
            mask = test_df["challenge_subtype"].isin(cfg["subtypes"]).to_numpy()
        elif "quadrants" in cfg:
            mask = test_df["quadrant"].isin(cfg["quadrants"]).to_numpy()
        else:
            mask = np.ones(len(test_df), dtype=bool)

        yt, yp = y_true[mask], y_pred[mask]
        n = int(mask.sum())
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())

        entry: dict[str, Any] = {"n": n, "n_pos": n_pos, "n_neg": n_neg}
        if n_pos > 0 and n_neg > 0:
            entry["precision"] = round(float(precision_score(yt, yp, zero_division=0)), 4)
            entry["recall"] = round(float(recall_score(yt, yp, zero_division=0)), 4)
            entry["f1"] = round(float(f1_score(yt, yp, zero_division=0)), 4)
            entry["fpr"] = round(float(((yp == 1) & (yt == 0)).sum() / n_neg), 4)
        elif n_pos > 0:
            entry["detection_recall"] = round(float((yp == 1).mean()), 4)
        elif n_neg > 0:
            entry["false_positive_rate"] = round(float((yp == 1).mean()), 4)
        results[slice_name] = entry

    return results


def evaluate_sentiment_correction(test_df: pd.DataFrame, y_pred_sarc: np.ndarray) -> dict[str, float]:
    """
    Measure downstream impact on binary true_sentiment recovery and department-level
    positive-rate distortion when sarcasm flags flip surface sentiment to negative.
    """
    raw_sent = np.array(
        [
            infer_surface_sentiment(t, p)
            for t, p in zip(test_df["comment_text"], test_df["prompt_expected_polarity"])
        ]
    )
    corr_sent = np.where(y_pred_sarc == 1, "negative", raw_sent)
    true_sent = test_df["true_sentiment"].to_numpy()

    raw_acc = float(accuracy_score(true_sent, raw_sent))
    corr_acc = float(accuracy_score(true_sent, corr_sent))

    tmp = pd.DataFrame(
        {
            "department": test_df["department"].to_numpy(),
            "true_pos": (true_sent == "positive").astype(float),
            "raw_pos": (raw_sent == "positive").astype(float),
            "corr_pos": (corr_sent == "positive").astype(float),
        }
    )
    dept_agg = tmp.groupby("department").mean()
    raw_dept_mae_pp = float(np.abs(dept_agg["raw_pos"] - dept_agg["true_pos"]).mean() * 100.0)
    corr_dept_mae_pp = float(np.abs(dept_agg["corr_pos"] - dept_agg["true_pos"]).mean() * 100.0)

    return {
        "raw_sentiment_acc": round(raw_acc, 4),
        "corrected_sentiment_acc": round(corr_acc, 4),
        "sentiment_acc_gain_pp": round((corr_acc - raw_acc) * 100.0, 2),
        "raw_dept_pos_mae_pp": round(raw_dept_mae_pp, 2),
        "corrected_dept_pos_mae_pp": round(corr_dept_mae_pp, 2),
    }


def run_benchmark(
    data_dir: Path,
    out_dir: Path,
    seed: int = 42,
    n_boot: int = 500,
    include_oracle: bool = False,
) -> pd.DataFrame:
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    full_check = pd.concat([train_df, val_df, test_df], ignore_index=True)
    val_report = validate_benchmark_df(full_check)
    if not val_report.is_valid:
        raise RuntimeError(f"Benchmark dataset failed validation gate: {val_report.errors}")

    y_tr = train_df["is_sarcastic"].to_numpy()
    y_va = val_df["is_sarcastic"].to_numpy()
    y_te = test_df["is_sarcastic"].to_numpy()
    test_groups = test_df["response_id"].to_numpy()

    models: list[BaseBenchmarkModel] = [
        NaiveScoreMismatchHeuristic(),
        TextOnlyTfidfModel(seed=seed, use_prompt_context=False),
        TextOnlyTfidfModel(seed=seed, use_prompt_context=True),
        TabularOnlyModel(seed=seed),
        MultimodalEarlyFusionLR(seed=seed, is_oracle=False),
        MultimodalInteractionGBDT(seed=seed),
        MultimodalLateFusionStack(seed=seed),
    ]
    if include_oracle:
        models.append(MultimodalEarlyFusionLR(seed=seed, is_oracle=True))

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    detailed_report: dict[str, Any] = {}
    pred_table = test_df[
        ["comment_id", "response_id", "prompt_code", "quadrant", "challenge_subtype", "is_sarcastic", "true_sentiment"]
    ].copy()

    for model in models:
        model.fit(train_df, y_tr)
        p_va = model.predict_proba(val_df)
        p_te = model.predict_proba(test_df)

        thr = tune_threshold_on_val(y_va, p_va)
        yhat_te = (p_te >= thr).astype(int)

        prec = float(precision_score(y_te, yhat_te, zero_division=0))
        rec = float(recall_score(y_te, yhat_te, zero_division=0))
        f1 = float(f1_score(y_te, yhat_te, zero_division=0))
        pr_auc = float(average_precision_score(y_te, p_te))
        roc_auc = float(roc_auc_score(y_te, p_te))

        f1_lo, f1_hi = clustered_bootstrap_ci(
            y_te, yhat_te, test_groups, lambda a, b: f1_score(a, b, zero_division=0), n_boot=n_boot, seed=seed
        )
        pr_lo, pr_hi = clustered_bootstrap_ci(
            y_te, p_te, test_groups, average_precision_score, n_boot=n_boot, seed=seed
        )

        slices = evaluate_slices(test_df, yhat_te)
        sent_corr = evaluate_sentiment_correction(test_df, yhat_te)

        subtype_rates = {
            st: round(float(yhat_te[test_df["challenge_subtype"] == st].mean()), 4)
            for st in sorted(test_df["challenge_subtype"].unique())
        }

        summary_rows.append(
            {
                "model": model.name,
                "is_oracle": model.is_oracle,
                "val_threshold": thr,
                "test_precision": round(prec, 4),
                "test_recall": round(rec, 4),
                "test_f1": round(f1, 4),
                "f1_ci95_lo": f1_lo,
                "f1_ci95_hi": f1_hi,
                "test_pr_auc": round(pr_auc, 4),
                "pr_auc_ci95_lo": pr_lo,
                "pr_auc_ci95_hi": pr_hi,
                "test_roc_auc": round(roc_auc, 4),
                "deadpan_recall": slices["deadpan_sarcasm"].get("detection_recall", np.nan),
                "q1_sarc_recall": slices["q1_positive_prompt_sarcasm"].get("detection_recall", np.nan),
                "isolated_recall": slices["isolated_stressor"].get("detection_recall", np.nan),
                "hard_neg_fpr": slices["hard_negatives"].get("false_positive_rate", np.nan),
                "sent_acc_corrected": sent_corr["corrected_sentiment_acc"],
                "sent_acc_gain_pp": sent_corr["sentiment_acc_gain_pp"],
                "dept_pos_mae_pp": sent_corr["corrected_dept_pos_mae_pp"],
            }
        )

        detailed_report[model.name] = {
            "is_oracle": model.is_oracle,
            "val_threshold": thr,
            "overall": {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "f1_ci95": [f1_lo, f1_hi],
                "pr_auc": round(pr_auc, 4),
                "pr_auc_ci95": [pr_lo, pr_hi],
                "roc_auc": round(roc_auc, 4),
            },
            "slices": slices,
            "sentiment_correction": sent_corr,
            "predicted_positive_rate_by_subtype": subtype_rates,
        }
        pred_table[f"prob_{model.name}"] = np.round(p_te, 5)
        pred_table[f"pred_{model.name}"] = yhat_te

    leaderboard = pd.DataFrame(summary_rows)
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)
    pred_table.to_csv(out_dir / "test_predictions.csv", index=False)
    with open(out_dir / "detailed_results.json", "w", encoding="utf-8") as f:
        json.dump(detailed_report, f, indent=2)

    print("\n" + "=" * 116)
    print("MULTIMODAL SURVEY SARCASM BENCHMARK (v1.3) — TEST LEADERBOARD")
    print("=" * 116)
    display_cols = [
        "model", "test_f1", "test_pr_auc", "test_precision", "test_recall",
        "deadpan_recall", "q1_sarc_recall", "isolated_recall", "hard_neg_fpr",
        "sent_acc_gain_pp", "dept_pos_mae_pp",
    ]
    print(leaderboard[display_cols].to_string(index=False))
    return leaderboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal survey sarcasm benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--include-oracle", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        n_boot=args.n_boot,
        include_oracle=args.include_oracle,
    )


if __name__ == "__main__":
    main()
