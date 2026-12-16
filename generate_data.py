"""
Multimodal Survey Score-Incongruity & Sarcasm Benchmark Generator (v1.0)
------------------------------------------------------------------------
Generates a leak-free, psychometrically grounded synthetic benchmark pairing
35-item JD-R Likert survey profiles with open-ended comments across 4 behavioral
quadrants and 11 fine-grained sarcasm / hard-negative challenge subtypes.

Usage:
    python generate_data.py
    python generate_data.py --n-respondents 1500 --seed 42 --out-dir data
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schema import (
    ALL_CONSTRUCT_IDS,
    ALL_ITEM_CODES,
    CHALLENGE_SUBTYPES,
    CONSTRUCTS,
    QUALITATIVE_PROMPTS,
    SCALES,
    compute_construct_composites,
    compute_construct_health_features,
    get_construct_items,
    validate_benchmark_df,
)

DEFAULT_SEED = 42
DEFAULT_N_RESPONDENTS = 1200
SURVEY_CYCLE_LABEL = "Annual Benchmark Wave 2027"

TENURE_BANDS = ["<6 mo", "6-24 mo", "2+ yr"]
WORK_MODES = ["Remote", "Hybrid", "On-site"]

DEPARTMENT_PROFILES: dict[str, dict[str, Any]] = {
    "Product & Engineering": {
        "share": 0.34,
        "means": {
            "workload_scope": 2.6,
            "role_stressors": 3.4,
            "operational_constraints": 3.7,
            "workplace_telepressure": 4.7,
            "psychological_detachment": 2.4,
            "org_support_autonomy": 3.8,
            "supervisor_feedback": 4.4,
            "career_growth": 4.4,
            "psychological_safety": 4.9,
            "work_group_inclusion": 4.7,
            "perceived_justice": 4.1,
        },
        "stay_weights": {
            "burnout_risk": -0.34,
            "workload_scope": 0.20,
            "psychological_detachment": 0.16,
            "workplace_telepressure": -0.10,
            "supervisor_feedback": 0.10,
            "work_engagement": 0.10,
        },
        "tenure_probs": [0.20, 0.45, 0.35],
        "work_mode_probs": [0.60, 0.32, 0.08],
    },
    "Customer Support": {
        "share": 0.26,
        "means": {
            "workload_scope": 3.8,
            "role_stressors": 3.3,
            "operational_constraints": 4.7,
            "workplace_telepressure": 3.3,
            "psychological_detachment": 4.0,
            "org_support_autonomy": 3.6,
            "supervisor_feedback": 4.1,
            "career_growth": 2.3,
            "psychological_safety": 4.2,
            "work_group_inclusion": 4.9,
            "perceived_justice": 2.8,
        },
        "stay_weights": {
            "career_growth": 0.34,
            "perceived_justice": 0.22,
            "operational_constraints": -0.18,
            "supervisor_feedback": 0.14,
            "work_engagement": 0.12,
        },
        "tenure_probs": [0.30, 0.48, 0.22],
        "work_mode_probs": [0.45, 0.40, 0.15],
    },
    "Sales & Marketing": {
        "share": 0.20,
        "means": {
            "workload_scope": 3.5,
            "role_stressors": 4.6,
            "operational_constraints": 4.2,
            "workplace_telepressure": 4.2,
            "psychological_detachment": 3.3,
            "org_support_autonomy": 3.9,
            "supervisor_feedback": 3.9,
            "career_growth": 4.0,
            "psychological_safety": 3.8,
            "work_group_inclusion": 4.0,
            "perceived_justice": 2.9,
        },
        "stay_weights": {
            "perceived_justice": 0.26,
            "role_stressors": -0.24,
            "supervisor_feedback": 0.22,
            "operational_constraints": -0.14,
            "work_engagement": 0.14,
        },
        "tenure_probs": [0.25, 0.45, 0.30],
        "work_mode_probs": [0.35, 0.50, 0.15],
    },
    "People & Operations": {
        "share": 0.12,
        "means": {
            "workload_scope": 4.3,
            "role_stressors": 2.8,
            "operational_constraints": 3.5,
            "workplace_telepressure": 2.9,
            "psychological_detachment": 4.4,
            "org_support_autonomy": 4.7,
            "supervisor_feedback": 4.6,
            "career_growth": 4.1,
            "psychological_safety": 4.7,
            "work_group_inclusion": 4.8,
            "perceived_justice": 4.5,
        },
        "stay_weights": {
            "career_growth": 0.24,
            "supervisor_feedback": 0.22,
            "perceived_justice": 0.20,
            "burnout_risk": -0.18,
            "work_engagement": 0.16,
        },
        "tenure_probs": [0.18, 0.44, 0.38],
        "work_mode_probs": [0.25, 0.55, 0.20],
    },
    "Legal & Compliance": {
        "share": 0.08,
        "means": {
            "workload_scope": 3.9,
            "role_stressors": 3.1,
            "operational_constraints": 3.8,
            "workplace_telepressure": 3.3,
            "psychological_detachment": 4.0,
            "org_support_autonomy": 4.3,
            "supervisor_feedback": 4.3,
            "career_growth": 3.9,
            "psychological_safety": 4.4,
            "work_group_inclusion": 4.4,
            "perceived_justice": 4.3,
        },
        "stay_weights": {
            "workload_scope": 0.25,
            "career_growth": 0.25,
            "perceived_justice": 0.25,
            "supervisor_feedback": 0.25,
        },
        "tenure_probs": [0.20, 0.40, 0.40],
        "work_mode_probs": [0.30, 0.55, 0.15],
    },
}

SLOT_LEXICON: dict[str, list[str]] = {
    "late_time": ["8 PM", "9 PM", "10 PM", "late Friday night", "Sunday evening"],
    "ping_channel": ["Slack pings", "Teams messages", "urgent chat threads", "after-hours emails"],
    "meeting_type": ["status syncs", "alignment calls", "check-in meetings", "standup recaps"],
    "broken_tool": ["CRM sync", "ticketing integration", "reporting dashboard", "CI pipeline", "billing portal"],
    "approval_item": ["vendor renewals", "small workflow fixes", "discount sign-offs", "tool access requests"],
    "review_cadence": ["quarterly planning", "mid-sprint check-ins", "monthly reviews", "project kickoffs"],
    "career_thing": ["promotion rubric", "career ladder", "internal mobility track", "stretch project process"],
    "fairness_topic": ["territory assignments", "bonus allocations", "promotion decisions", "project staffing"],
    "manager_noun": ["manager", "team lead", "direct supervisor"],
    "peer_noun": ["teammates", "immediate peers", "colleagues on my pod"],
    "positive_routine": ["weekly retros", "async updates", "no-meeting Wednesdays", "peer pairing sessions"],
    "timeframe": ["this quarter", "the past two months", "the last few sprints", "recent cycles"],
}


@dataclass(frozen=True)
class TemplateFamily:
    family_id: str
    subtype: str
    target_construct: str
    allowed_prompts: tuple[str, ...]
    template: str


def _build_template_library() -> list[TemplateFamily]:
    """
    Construct a 186-family workplace feedback library spanning all 11 challenge
    subtypes and diverse target constructs. Each family has a unique ID assigned
    to exactly one split (train, val, or test) to guarantee zero lexical leakage.
    """
    raw_specs: list[tuple[str, str, tuple[str, ...], str]] = [
        # 1. LITERAL PRAISE (congruent_positive) — 25 families
        ("literal_praise", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Our team maintains strong psychological safety—people surface technical risks during {review_cadence} without fear of blame."),
        ("literal_praise", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Post-mortems and {positive_routine} feel genuinely constructive; mistakes are treated as data rather than held against anyone."),
        ("literal_praise", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "I feel safe pushing back on unrealistic assumptions, and leaders actually pause to hear the reasoning."),
        ("literal_praise", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Asking for help early is normalized on our team, which prevents small snags from turning into emergencies."),
        ("literal_praise", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "My {peer_noun} jump in immediately whenever volume spikes—there is genuine trust and follow-through across the group."),
        ("literal_praise", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Everyone's perspective is invited before decisions lock in, including quieter remote folks."),
        ("literal_praise", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "New hires feel welcomed from week one, and knowledge gets shared openly rather than hoarded in silos."),
        ("literal_praise", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Mutual respect among my {peer_noun} makes collaborating on tight deadlines steady and low-drama."),
        ("literal_praise", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "My {manager_noun} gives specific, actionable coaching in 1-on-1s instead of vague check-ins."),
        ("literal_praise", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Whenever cross-team blockers stall our work, my {manager_noun} steps in promptly to clear the path."),
        ("literal_praise", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Consistent informal feedback and recognition from my {manager_noun} have helped me level up steadily over {timeframe}."),
        ("literal_praise", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "1-on-1s with my {manager_noun} focus on priorities and skill growth rather than just reading off status lists."),
        ("literal_praise", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Having real autonomy over my daily schedule lets me line up deep focus blocks around family commitments."),
        ("literal_praise", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Flexible hybrid norms work well—we are judged on outcomes rather than how long a chat dot stays green."),
        ("literal_praise", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Leadership respects personal boundaries and makes it straightforward to swap hours when life comes up."),
        ("literal_praise", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Clear leveling expectations and stretch assignments over {timeframe} have moved me noticeably closer to my career goals."),
        ("literal_praise", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "I have solid opportunities to build new technical and leadership skills through cross-functional initiatives."),
        ("literal_praise", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Internal mobility feels realistic here—several colleagues transitioned roles smoothly after discussing their plans openly."),
        ("literal_praise", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Written criteria around {fairness_topic} have made recent decisions feel transparent and even-handed."),
        ("literal_praise", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Workload and recognition are distributed fairly across the group without favoritism."),
        ("literal_praise", "workload_scope", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Our team actually deprioritizes older tasks when urgent work enters the queue, keeping hours sustainable."),
        ("literal_praise", "workload_scope", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Pacing over {timeframe} has been realistic; we hit our commitments without resorting to late-night heroics."),
        ("literal_praise", "psychological_detachment", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Protected focus blocks and {positive_routine} let me finish core deliverables during normal hours and switch off cleanly."),
        ("literal_praise", "psychological_detachment", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Clear off-hours norms mean I can genuinely disconnect on weekends and come back Monday recharged."),
        ("literal_praise", "work_engagement", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "The problems we are solving over {timeframe} are genuinely energizing, and it is easy to see how our work helps customers."),

        # 2. LITERAL COMPLAINT (congruent_negative) — 30 families
        ("literal_complaint", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "There is an unspoken expectation to answer {ping_channel} at {late_time}; we need explicit response-time norms."),
        ("literal_complaint", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Constant after-hours {ping_channel} make it difficult to switch off without worrying I missed something urgent."),
        ("literal_complaint", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Non-urgent messages get sent at {late_time} with no guidance on whether they can wait until morning."),
        ("literal_complaint", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "New requests get added mid-cycle while nothing comes off our plate, making the workload unsustainable."),
        ("literal_complaint", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Back-to-back {meeting_type} eat up the workday, forcing me to finish core deliverables after hours."),
        ("literal_complaint", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Headcount has not kept pace with ticket and project volume over {timeframe}, leading to chronic overtime."),
        ("literal_complaint", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Frequent context switching between unplanned escalations and roadmap work is slowing everything down."),
        ("literal_complaint", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Our {broken_tool} fails to sync reliably, forcing hours of manual double-entry every week."),
        ("literal_complaint", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Multi-step sign-offs for {approval_item} stall routine work by days and create avoidable rework."),
        ("literal_complaint", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Outdated internal documentation forces people to hunt through old chat threads just to complete standard tasks."),
        ("literal_complaint", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Flaky tooling around our {broken_tool} creates repetitive manual workarounds that waste skilled team hours."),
        ("literal_complaint", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Priorities shifted twice during {timeframe} without aligning stakeholders, leaving conflicting expectations."),
        ("literal_complaint", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Handoffs between partner teams lack a clear owner, so competing asks routinely collide mid-week."),
        ("literal_complaint", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Success criteria vary depending on which leader you ask during {review_cadence}, causing preventable rework."),
        ("literal_complaint", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Unclear role boundaries mean my team absorbs ad-hoc requests that do not match our quarterly goals."),
        ("literal_complaint", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "There is no transparent {career_thing} for moving to the next level, which makes long-term planning hard."),
        ("literal_complaint", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Development conversations keep getting postponed; without visible skill growth it is hard to picture staying."),
        ("literal_complaint", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Internal job openings and stretch projects rarely feel accessible to people in my function."),
        ("literal_complaint", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "My daily tasks have become repetitive over {timeframe} with very little budget or time for upskilling."),
        ("literal_complaint", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Recent changes to {fairness_topic} happened with minimal explanation, undermining trust in leadership fairness."),
        ("literal_complaint", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Standards for {fairness_topic} seem applied inconsistently across teams without clear upfront criteria."),
        ("literal_complaint", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "High-visibility projects seem routed to the same handful of people instead of allocated transparently."),
        ("literal_complaint", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Fragmented calendars leave almost no uninterrupted focus time, so mental fatigue carries straight into the evening."),
        ("literal_complaint", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "I struggle to mentally disconnect on weekends because unresolved escalations keep lingering in the back of my mind."),
        ("literal_complaint", "burnout_risk", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Sustained crunch cycles over {timeframe} have left the team visibly exhausted and running on fumes."),
        ("literal_complaint", "burnout_risk", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Mental fatigue is making it harder to stay sharp and patient during complex problem-solving."),
        ("literal_complaint", "supervisor_feedback", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "1-on-1s with my {manager_noun} get canceled frequently, leaving little real coaching or blocker removal."),
        ("literal_complaint", "supervisor_feedback", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Feedback from my {manager_noun} is too generic to act on until formal review time arrives."),
        ("literal_complaint", "psychological_safety", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Raising timeline risks during {review_cadence} often gets met with defensiveness, so people stay quiet."),
        ("literal_complaint", "psychological_safety", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "When a rollout hits a snag, conversations focus more on assigning blame than fixing the underlying system."),

        # 3. EXAGGERATED PRAISE (incongruent_sarcastic) — 15 families
        ("exaggerated_praise", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Oh sure, I just LOVE getting urgent {ping_channel} at {late_time}—really elevates my weekend!"),
        ("exaggerated_praise", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Nothing says work-life balance quite like thrilling {ping_channel} buzzing non-stop at {late_time}!"),
        ("exaggerated_praise", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Absolutely adore checking my phone at {late_time} just in case someone flags a non-emergency as urgent!"),
        ("exaggerated_praise", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Awesome strategy adding three extra priorities mid-sprint without dropping anything—my calendar is a masterpiece!"),
        ("exaggerated_praise", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Truly inspiring how we solved being behind schedule by booking four more mandatory {meeting_type}!"),
        ("exaggerated_praise", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "What a dream workload—doing two full-time jobs at once has been pure magic over {timeframe}!"),
        ("exaggerated_praise", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Nothing beats the sheer joy of typing the exact same record three times because our {broken_tool} broke again!"),
        ("exaggerated_praise", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Big fan of waiting six business days and five signatures for routine {approval_item}—peak efficiency!"),
        ("exaggerated_praise", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Our {broken_tool} crashing every afternoon is honestly the highlight of my entire workflow!"),
        ("exaggerated_praise", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Love how our quarterly goals get rewritten every three weeks—keeps life super exciting and unpredictable!"),
        ("exaggerated_praise", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Fantastic alignment when three executives give totally opposite instructions right after {review_cadence}!"),
        ("exaggerated_praise", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Thrilled to hear my promotion is 'just around the corner' for the fourth cycle in a row—what an amazing {career_thing}!"),
        ("exaggerated_praise", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Huge fan of getting rewarded for extra responsibilities with zero title change and a mystery {career_thing}!"),
        ("exaggerated_praise", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Bravo on the crystal-clear secrecy around {fairness_topic}—nothing builds trust like guessing the rules!"),
        ("exaggerated_praise", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Just wonderful spending all day in {meeting_type} so I get to enjoy doing real work alone at {late_time}!"),

        # 4. DEADPAN IRONY (incongruent_sarcastic — neutral/polite surface) — 18 families
        ("deadpan_irony", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Always reassuring to see a 'quick question' land in {ping_channel} at {late_time}."),
        ("deadpan_irony", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Our commitment to answering {ping_channel} at {late_time} certainly keeps the off-hours policy theoretical."),
        ("deadpan_irony", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Adding another standing sync to discuss why we lack focus time is certainly a creative approach."),
        ("deadpan_irony", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "It is impressive how every new urgent request fits cleanly into an already full sprint without anything being removed."),
        ("deadpan_irony", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Clearly the key to finishing our roadmap faster is filling Tuesday and Thursday with wall-to-wall {meeting_type}."),
        ("deadpan_irony", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Copying numbers by hand out of our {broken_tool} is definitely the best use of an experienced specialist's afternoon."),
        ("deadpan_irony", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Routing routine {approval_item} through four separate sign-off queues really demonstrates our bias for speed."),
        ("deadpan_irony", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Searching six outdated wiki pages to find one current procedure is a very thorough scavenger hunt."),
        ("deadpan_irony", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Always refreshing to discover our top priorities changed quietly two days after {review_cadence}."),
        ("deadpan_irony", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Receiving contradictory targets from two leaders in the same week really sharpens my guessing skills."),
        ("deadpan_irony", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Keeping the {career_thing} completely undocumented certainly cuts down on awkward promotion discussions."),
        ("deadpan_irony", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Hearing that growth opportunities will open up 'next half' for two years running has a comforting rhythm to it."),
        ("deadpan_irony", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Announcing major shifts in {fairness_topic} after the fact is an interesting interpretation of transparency."),
        ("deadpan_irony", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "It is remarkable how the criteria for {fairness_topic} seem to evolve right when someone asks to see them."),
        ("deadpan_irony", "psychological_safety", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Leadership's open-door policy works smoothly as long as nobody brings up an inconvenient timeline risk."),
        ("deadpan_irony", "psychological_safety", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Nothing encourages candid feedback during {review_cadence} like watching the last honest question get shut down."),
        ("deadpan_irony", "supervisor_feedback", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Getting a single 'looks fine' once a quarter from my {manager_noun} really simplifies my development plan."),
        ("deadpan_irony", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Having uninterrupted focus time scheduled exclusively after {late_time} is a bold productivity choice."),

        # 5. RHETORICAL QUESTION (incongruent_sarcastic) — 15 families
        ("rhetorical_question", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Who needs uninterrupted focus time when you can live inside back-to-back {meeting_type} all day?"),
        ("rhetorical_question", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why bother deprioritizing older work when we can just pretend a 60-hour week is standard?"),
        ("rhetorical_question", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why have a weekend at all when {ping_channel} can keep pinging smoothly at {late_time}?"),
        ("rhetorical_question", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Who actually needs to unplug after dinner when every routine chat message is labeled urgent?"),
        ("rhetorical_question", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why fix our {broken_tool} when paid staff can just re-enter the same data manually every afternoon?"),
        ("rhetorical_question", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why approve {approval_item} in one step when five handoffs and a spreadsheet take so much longer?"),
        ("rhetorical_question", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why agree on one quarterly goal during {review_cadence} when three conflicting mandates are twice as chaotic?"),
        ("rhetorical_question", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Who needs clear project ownership when two teams can accidentally redo the same deliverable?"),
        ("rhetorical_question", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why publish an actual {career_thing} when employees can just guess what gets rewarded?"),
        ("rhetorical_question", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Who needs skill development or internal mobility when doing the exact same queue forever is an option?"),
        ("rhetorical_question", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why explain {fairness_topic} upfront when surprising everyone after the decision is already final is easier?"),
        ("rhetorical_question", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why apply consistent standards to {fairness_topic} when ad-hoc exceptions keep everyone guessing?"),
        ("rhetorical_question", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Who needs evening recovery time when you can catch up on deliverables after {late_time}?"),
        ("rhetorical_question", "supervisor_feedback", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why hold regular coaching 1-on-1s when my {manager_noun} can wait until annual review season to mention expectations?"),
        ("rhetorical_question", "psychological_safety", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Why voice early delivery risks in {review_cadence} when optimistic fiction goes over so much better?"),

        # 6. MOCK GRATITUDE (incongruent_sarcastic) — 15 families
        ("mock_gratitude", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Huge thanks to everyone keeping {ping_channel} lively at {late_time}—sleep is totally overrated."),
        ("mock_gratitude", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "So grateful for the constant 'quick check-in' pings at {late_time} reminding me work never really ends."),
        ("mock_gratitude", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Really appreciate piling three unscheduled deliverables onto our plate over {timeframe} without moving any deadlines."),
        ("mock_gratitude", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Thanks for protecting my calendar by leaving zero open blocks between {meeting_type}."),
        ("mock_gratitude", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Big thank-you to our {broken_tool} for keeping manual copy-paste skills sharp every single morning."),
        ("mock_gratitude", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "So thankful that {approval_item} still require four emails and a week of waiting—really teaches patience."),
        ("mock_gratitude", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Grateful for the surprise pivot right after {review_cadence}; throwing out two weeks of work builds character."),
        ("mock_gratitude", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Thanks to both departments for giving us mutually exclusive priorities—always fun choosing who to disappoint."),
        ("mock_gratitude", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Appreciate the inspiring 'keep doing what you are doing' advice in place of an actual {career_thing}."),
        ("mock_gratitude", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "So grateful for the opportunity to take on senior-level scope over {timeframe} with zero advancement path."),
        ("mock_gratitude", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Many thanks for the zero-notice overhaul of {fairness_topic}—transparency at its finest."),
        ("mock_gratitude", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Really appreciate learning about changes to {fairness_topic} through rumors instead of official channels."),
        ("mock_gratitude", "supervisor_feedback", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Thanks to my {manager_noun} for rescheduling our 1-on-1 four weeks straight—saves me from preparing updates."),
        ("mock_gratitude", "psychological_detachment", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Grateful that daily interruptions leave plenty of evening hours after {late_time} to get actual work done."),
        ("mock_gratitude", "burnout_risk", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Big thanks for the wellness newsletter while running us through non-stop crunch over {timeframe}."),

        # 7. BACKHANDED PRAISE IN Q1 (incongruent_sarcastic inside CORE_QUAL_1) — 15 families
        ("backhanded_praise_q1", "workload_scope", ("CORE_QUAL_1",),
         "The office coffee machine is working great—essential fuel for surviving all the extra {meeting_type}."),
        ("backhanded_praise_q1", "workload_scope", ("CORE_QUAL_1",),
         "Honestly, the only thing running like clockwork is how fast new scope gets added without removing old tasks."),
        ("backhanded_praise_q1", "workplace_telepressure", ("CORE_QUAL_1",),
         "Our team is wonderfully responsive on {ping_channel} at {late_time}, mostly because nobody dares turn notifications off."),
        ("backhanded_praise_q1", "workplace_telepressure", ("CORE_QUAL_1",),
         "Great job keeping everyone connected—we even stay in touch via {ping_channel} at {late_time}."),
        ("backhanded_praise_q1", "operational_constraints", ("CORE_QUAL_1",),
         "We have become world-class experts at manual workarounds whenever our {broken_tool} goes sideways."),
        ("backhanded_praise_q1", "operational_constraints", ("CORE_QUAL_1",),
         "Nothing brings a team together like bonding over five-day waits for routine {approval_item}."),
        ("backhanded_praise_q1", "role_stressors", ("CORE_QUAL_1",),
         "We are definitely getting lots of practice adapting every time priorities flip two weeks after {review_cadence}."),
        ("backhanded_praise_q1", "role_stressors", ("CORE_QUAL_1",),
         "Our flexibility is top-notch—we redo deliverables smoothly whenever leaders disagree on scope."),
        ("backhanded_praise_q1", "career_growth", ("CORE_QUAL_1",),
         "Job stability is great here, assuming you are happy staying in the exact same role forever without a {career_thing}."),
        ("backhanded_praise_q1", "career_growth", ("CORE_QUAL_1",),
         "We certainly save time on promotion paperwork since nobody knows how the {career_thing} actually works."),
        ("backhanded_praise_q1", "perceived_justice", ("CORE_QUAL_1",),
         "Leadership is impressively consistent about keeping {fairness_topic} a complete surprise."),
        ("backhanded_praise_q1", "perceived_justice", ("CORE_QUAL_1",),
         "The mystery surrounding {fairness_topic} definitely keeps hallway conversations lively."),
        ("backhanded_praise_q1", "psychological_detachment", ("CORE_QUAL_1",),
         "At least the quiet hours after {late_time} give me a peaceful window to finish the work my daytime meetings blocked."),
        ("backhanded_praise_q1", "burnout_risk", ("CORE_QUAL_1",),
         "Shared exhaustion over {timeframe} has really built strong foxhole camaraderie on the team."),
        ("backhanded_praise_q1", "supervisor_feedback", ("CORE_QUAL_1",),
         "My calendar stays nicely open whenever my {manager_noun} skips our weekly 1-on-1 again."),

        # 8. ISOLATED STRESSOR SARCASM (healthy globally, acute pain on 1 construct) — 15 families
        ("isolated_stressor_sarcasm", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Love almost everything about my job, especially the thrilling daily ritual of fixing our broken {broken_tool} by hand."),
        ("isolated_stressor_sarcasm", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Everything else is smooth, so it is charming that routine {approval_item} still feel like applying for a mortgage."),
        ("isolated_stressor_sarcasm", "operational_constraints", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Great culture overall—if only our {broken_tool} were half as reliable as our people instead of crashing every afternoon."),
        ("isolated_stressor_sarcasm", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "I enjoy my team, though the suspense of discovering brand-new goals right after {review_cadence} is truly something else."),
        ("isolated_stressor_sarcasm", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Solid workplace overall, and getting two contradictory briefs on the same project definitely keeps things lively."),
        ("isolated_stressor_sarcasm", "role_stressors", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Happy with my squad, just dazzled by how cleanly nobody owns cross-team handoffs until something breaks."),
        ("isolated_stressor_sarcasm", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Great peers and sustainable pace, plus the exciting mystery of whether a {career_thing} actually exists here."),
        ("isolated_stressor_sarcasm", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Day-to-day work feels good, and I just adore guessing what invisible criteria unlock the next level."),
        ("isolated_stressor_sarcasm", "career_growth", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Really enjoy the people here—shame the internal mobility process moves at the blistering speed of a glacier."),
        ("isolated_stressor_sarcasm", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Strong day-to-day team, though the total radio silence around {fairness_topic} is a real masterclass in mystery."),
        ("isolated_stressor_sarcasm", "perceived_justice", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Good role overall; my favorite plot twist over {timeframe} was finding out about {fairness_topic} changes after they shipped."),
        ("isolated_stressor_sarcasm", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Love the mission and my peers—just thrilled by the surprise {ping_channel} rolling in at {late_time}."),
        ("isolated_stressor_sarcasm", "workplace_telepressure", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Very happy with my team overall, aside from the delightful expectation to answer {ping_channel} at {late_time}."),
        ("isolated_stressor_sarcasm", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Great team culture—my favorite hobby over {timeframe} is fitting four extra ad-hoc asks into an already full week."),
        ("isolated_stressor_sarcasm", "workload_scope", ("CORE_QUAL_2", "CORE_QUAL_3"),
         "Enjoy the work itself, just amazed how seamlessly we add new {meeting_type} without ever canceling an old one."),

        # 9. HARD NEGATIVE: SILVER LINING UNDER STRAIN — 15 families
        ("hard_neg_silver_lining", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Even though workload has been brutal over {timeframe}, my {manager_noun} genuinely shields us and fights to clear blockers."),
        ("hard_neg_silver_lining", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Despite heavy burnout pressure right now, my {manager_noun} stays supportive, candid, and genuinely helpful in 1-on-1s."),
        ("hard_neg_silver_lining", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "The pace has been draining, yet I truly appreciate how thoughtfully my {manager_noun} coaches and recognizes our effort."),
        ("hard_neg_silver_lining", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "My {manager_noun} is honestly the main bright spot during a really exhausting quarter—always fair and accessible."),
        ("hard_neg_silver_lining", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "My {peer_noun} are genuinely incredible—they have each other's backs even when the broader workload feels overwhelming."),
        ("hard_neg_silver_lining", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Even with frustrating company-level friction, the camaraderie and kindness among my {peer_noun} keep me grounded."),
        ("hard_neg_silver_lining", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "I am seriously burnt out from deadlines, but I genuinely value how warmly my {peer_noun} collaborate every day."),
        ("hard_neg_silver_lining", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Strong sense of belonging on our pod—my {peer_noun} make tough weeks genuinely bearable."),
        ("hard_neg_silver_lining", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Even under intense delivery stress, our team keeps high psychological safety and never resorts to finger-pointing."),
        ("hard_neg_silver_lining", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Despite tight crunches over {timeframe}, I genuinely appreciate that we can flag mistakes openly without blame."),
        ("hard_neg_silver_lining", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Our {positive_routine} remain genuinely safe spaces to speak candidly, which I appreciate even while feeling stretched thin."),
        ("hard_neg_silver_lining", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Work volume is tough right now, so I genuinely value the schedule flexibility to step away for family appointments."),
        ("hard_neg_silver_lining", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Even during heavy weeks, having trust and autonomy over how I structure my day is a genuine bright spot."),
        ("hard_neg_silver_lining", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "The hours have been exhausting, though I genuinely appreciate how much real technical skill I have built over {timeframe}."),
        ("hard_neg_silver_lining", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Although capacity is strained, our team handles {fairness_topic} honestly and treats everyone with real respect."),

        # 10. HARD NEGATIVE: CONSTRUCTIVE OPTIMISM — 15 families
        ("hard_neg_constructive_optimism", "operational_constraints", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Our {broken_tool} still slows us down today, so I am genuinely encouraged to see IT prioritizing the replacement sprint."),
        ("hard_neg_constructive_optimism", "operational_constraints", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Workflows for {approval_item} have been clunky, and I really appreciate ops finally simplifying the checklist with us."),
        ("hard_neg_constructive_optimism", "operational_constraints", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Tooling friction has been painful over {timeframe}, so it is genuinely reassuring to see real engineering hours assigned to fix it."),
        ("hard_neg_constructive_optimism", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Career paths have been unclear so far, and I am sincerely glad HR is partnering with us to publish a transparent {career_thing}."),
        ("hard_neg_constructive_optimism", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Excited to work with leadership next month on formalizing our {career_thing}—it shows real follow-through on past feedback."),
        ("hard_neg_constructive_optimism", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Advancement has felt stuck, yet the new internal mentorship pilot is a genuinely positive step in the right direction."),
        ("hard_neg_constructive_optimism", "workload_scope", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Workload has been heavy, so I genuinely appreciate leadership piloting {positive_routine} and trimming standing {meeting_type}."),
        ("hard_neg_constructive_optimism", "workload_scope", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Scope creep hurt us over {timeframe}, and I am hopeful the new intake trade-off rule will make next quarter much healthier."),
        ("hard_neg_constructive_optimism", "workplace_telepressure", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "After-hours messaging has been hard to shake, so I am truly glad our department agreed to draft clear response norms next week."),
        ("hard_neg_constructive_optimism", "workplace_telepressure", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Really encouraging to see leaders start using scheduled send instead of dropping {ping_channel} at {late_time}."),
        ("hard_neg_constructive_optimism", "role_stressors", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Expectations felt scattered earlier, and the new joint {review_cadence} charter is a sincerely helpful move toward clarity."),
        ("hard_neg_constructive_optimism", "role_stressors", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Competing asks caused friction recently, so I appreciate both VPs sitting down to publish a single priority stack."),
        ("hard_neg_constructive_optimism", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Communication on {fairness_topic} fell short previously, and I genuinely appreciate leadership committing to share written criteria upfront."),
        ("hard_neg_constructive_optimism", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Glad to see leadership acknowledge past gaps in {fairness_topic} openly and invite employee input on the updated policy."),
        ("hard_neg_constructive_optimism", "psychological_detachment", ("CORE_QUAL_1", "CORE_QUAL_2", "CORE_QUAL_3"),
         "Focus time has been tight, so I am genuinely optimistic about rolling out protected deep-work blocks next cycle."),

        # 11. HARD NEGATIVE: HYPERBOLIC ENTHUSIASM — 15 families
        ("hard_neg_hyperbolic_enthusiasm", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Literally obsessed with our flexible hybrid setup—easily 10/10 for balancing deep work and personal life!"),
        ("hard_neg_hyperbolic_enthusiasm", "org_support_autonomy", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Seriously LOVE having full trust over my daily schedule—hands down the best workplace perk I have ever had!"),
        ("hard_neg_hyperbolic_enthusiasm", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Honestly the best group of {peer_noun} on the planet—cannot believe how effortlessly everyone jumps in to help!"),
        ("hard_neg_hyperbolic_enthusiasm", "work_group_inclusion", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "100% obsessed with the camaraderie on our team—genuinely look forward to collaborating with my {peer_noun} every morning!"),
        ("hard_neg_hyperbolic_enthusiasm", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "My {manager_noun} is an absolute rockstar—seriously the clearest, most actionable coaching I have received in my career!"),
        ("hard_neg_hyperbolic_enthusiasm", "supervisor_feedback", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Huge shoutout to my {manager_noun}—10/10 blocker removal and recognition over {timeframe}, zero notes!"),
        ("hard_neg_hyperbolic_enthusiasm", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Wild how refreshing it is to work on a team where you can actually challenge bad ideas and get thanked for it!"),
        ("hard_neg_hyperbolic_enthusiasm", "psychological_safety", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Our {positive_routine} are pure gold—best blameless learning culture I have ever experienced, no exaggeration!"),
        ("hard_neg_hyperbolic_enthusiasm", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Seriously thrilled with my growth trajectory over {timeframe}—the new {career_thing} is an absolute game-changer!"),
        ("hard_neg_hyperbolic_enthusiasm", "career_growth", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Could not be happier with the stretch projects I have led recently—best learning curve of my entire career!"),
        ("hard_neg_hyperbolic_enthusiasm", "psychological_detachment", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Our {positive_routine} completely transformed my week—actually finishing at 5 PM with zero guilt feels unreal!"),
        ("hard_neg_hyperbolic_enthusiasm", "psychological_detachment", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Seriously love how strictly our team protects weekend switch-off—best boundary culture I have ever seen!"),
        ("hard_neg_hyperbolic_enthusiasm", "workload_scope", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Actually blown away by how disciplined our sprint scope has been over {timeframe}—10/10 sustainable pacing!"),
        ("hard_neg_hyperbolic_enthusiasm", "perceived_justice", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Honestly so impressed by how transparent and fair leadership was on {fairness_topic}—gold standard communication!"),
        ("hard_neg_hyperbolic_enthusiasm", "work_engagement", ("CORE_QUAL_1", "CORE_QUAL_3"),
         "Genuinely energized logging in every day over {timeframe}—easily the most rewarding work I have done anywhere!"),
    ]

    families: list[TemplateFamily] = []
    counts: dict[str, int] = {}
    for subtype, target_cid, prompts, tmpl in raw_specs:
        counts[subtype] = counts.get(subtype, 0) + 1
        families.append(
            TemplateFamily(
                family_id=f"{subtype}__{counts[subtype]:02d}",
                subtype=subtype,
                target_construct=target_cid,
                allowed_prompts=prompts,
                template=tmpl,
            )
        )
    return families


def _partition_template_families(
    families: list[TemplateFamily],
    rng: np.random.Generator,
    split_ratios: tuple[float, float, float] = (0.60, 0.20, 0.20),
) -> dict[str, list[TemplateFamily]]:
    """
    Strictly partition template families into disjoint train/val/test pools,
    stratified by challenge_subtype so every split covers all 11 subtypes with
    zero lexical/template overlap across splits.
    """
    by_subtype: dict[str, list[TemplateFamily]] = {}
    for fam in families:
        by_subtype.setdefault(fam.subtype, []).append(fam)

    split_pools: dict[str, list[TemplateFamily]] = {"train": [], "val": [], "test": []}
    for subtype, fams in sorted(by_subtype.items()):
        idx = list(range(len(fams)))
        rng.shuffle(idx)
        shuffled = [fams[i] for i in idx]
        n = len(shuffled)
        n_val = max(2, int(round(n * split_ratios[1])))
        n_test = max(2, int(round(n * split_ratios[2])))
        n_train = n - n_val - n_test
        if n_train < 2:
            raise ValueError(f"Subtype '{subtype}' has too few families ({n}) to split cleanly.")
        split_pools["train"].extend(shuffled[:n_train])
        split_pools["val"].extend(shuffled[n_train : n_train + n_val])
        split_pools["test"].extend(shuffled[n_train + n_val :])

    return split_pools


def _render_template(template: str, rng: np.random.Generator) -> str:
    kwargs = {key: str(rng.choice(vals)) for key, vals in SLOT_LEXICON.items()}
    return template.format(**kwargs)


def _to_unit(value: float, scale_type: str) -> float:
    scale = SCALES[scale_type]
    return float(np.clip((value - scale["min"]) / (scale["max"] - scale["min"]), 0.0, 1.0))


def _from_unit(unit_val: float, scale_type: str) -> float:
    scale = SCALES[scale_type]
    return scale["min"] + float(np.clip(unit_val, 0.0, 1.0)) * (scale["max"] - scale["min"])


def _clamp_discrete(value: float, scale_type: str) -> int:
    scale = SCALES[scale_type]
    return int(np.clip(np.round(value), scale["min"], scale["max"]))


def _generate_respondents(
    n_respondents: int,
    rng: np.random.Generator,
    isolated_cids_by_split: dict[str, list[str]],
) -> pd.DataFrame:
    """
    Generate respondent-level 35-item Likert survey profiles using latent JD-R
    factor modeling, including natural isolated-stressor and buffered-strain
    employee archetypes.
    """
    depts = list(DEPARTMENT_PROFILES.keys())
    shares = np.array([DEPARTMENT_PROFILES[d]["share"] for d in depts], dtype=float)
    shares /= shares.sum()
    dept_counts = np.floor(shares * n_respondents).astype(int)
    dept_counts[0] += n_respondents - int(dept_counts.sum())

    isolated_candidates = [
        "operational_constraints",
        "role_stressors",
        "career_growth",
        "perceived_justice",
        "workplace_telepressure",
        "workload_scope",
    ]
    buffer_candidates = [
        "supervisor_feedback",
        "work_group_inclusion",
        "psychological_safety",
        "org_support_autonomy",
    ]

    rows: list[dict[str, Any]] = []
    for dept, n_dept in zip(depts, dept_counts):
        cfg = DEPARTMENT_PROFILES[dept]
        work_modes = rng.choice(WORK_MODES, size=int(n_dept), p=cfg["work_mode_probs"])
        tenures = rng.choice(TENURE_BANDS, size=int(n_dept), p=cfg["tenure_probs"])

        n_val = int(round(n_dept * 0.20))
        n_test = int(round(n_dept * 0.20))
        n_train = int(n_dept) - n_val - n_test
        dept_splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        rng.shuffle(dept_splits)

        for i in range(int(n_dept)):
            archetype_draw = rng.random()
            if archetype_draw < 0.18:
                archetype = "isolated_stressor"
                person_morale = abs(rng.normal(0.55, 0.30))
                person_strain = -abs(rng.normal(0.45, 0.25))
            elif archetype_draw < 0.38:
                archetype = "buffered_strain"
                person_morale = rng.normal(-0.20, 0.35)
                person_strain = abs(rng.normal(0.85, 0.35))
            else:
                archetype = "standard"
                person_morale = rng.normal(0.0, 0.55)
                person_strain = rng.normal(0.0, 0.55)

            latent: dict[str, float] = {}
            for cid, base_mean in cfg["means"].items():
                pol = CONSTRUCTS[cid]["polarity"]
                if pol == "stressor":
                    val = base_mean + 0.60 * person_strain - 0.25 * person_morale + rng.normal(0.0, 0.70)
                else:
                    val = base_mean + 0.60 * person_morale - 0.20 * person_strain + rng.normal(0.0, 0.70)
                latent[cid] = float(np.clip(val, 1.0, 6.0))

            isolated_cid = ""
            if archetype == "isolated_stressor":
                for cid in list(latent.keys()):
                    pol = CONSTRUCTS[cid]["polarity"]
                    if pol == "stressor":
                        latent[cid] = float(np.clip(min(latent[cid], rng.uniform(1.5, 2.7)), 1.0, 6.0))
                    else:
                        latent[cid] = float(np.clip(max(latent[cid], rng.uniform(4.4, 5.6)), 1.0, 6.0))
                eligible_iso = isolated_cids_by_split.get(dept_splits[i], isolated_candidates)
                isolated_cid = str(rng.choice(eligible_iso))
                if CONSTRUCTS[isolated_cid]["polarity"] == "stressor":
                    latent[isolated_cid] = float(rng.uniform(5.0, 6.0))
                else:
                    latent[isolated_cid] = float(rng.uniform(1.1, 2.2))

            buffer_cid = ""
            if archetype == "buffered_strain":
                latent["workload_scope"] = float(rng.uniform(1.2, 2.5))
                latent["workplace_telepressure"] = float(rng.uniform(4.5, 5.8))
                buffer_cid = str(rng.choice(buffer_candidates))
                latent[buffer_cid] = float(rng.uniform(4.8, 5.9))

            latent["psychological_detachment"] = float(
                np.clip(
                    0.70 * latent["psychological_detachment"]
                    + 0.30 * (7.0 - latent["workplace_telepressure"])
                    + rng.normal(0.0, 0.25),
                    1.0,
                    6.0,
                )
            )

            demand_index = (
                0.28 * _to_unit(latent["workplace_telepressure"], "agree_6")
                + 0.26 * (1.0 - _to_unit(latent["workload_scope"], "agree_6"))
                + 0.20 * (1.0 - _to_unit(latent["psychological_detachment"], "agree_6"))
                + 0.14 * _to_unit(latent["role_stressors"], "agree_6")
                + 0.12 * _to_unit(latent["operational_constraints"], "agree_6")
            )
            latent["burnout_risk"] = float(
                np.clip(_from_unit(demand_index, "freq_5") + rng.normal(0.0, 0.35), 1.0, 5.0)
            )

            resource_index = (
                0.25 * _to_unit(latent["career_growth"], "agree_6")
                + 0.22 * _to_unit(latent["supervisor_feedback"], "agree_6")
                + 0.18 * _to_unit(latent["org_support_autonomy"], "agree_6")
                + 0.15 * _to_unit(latent["work_group_inclusion"], "agree_6")
                + 0.10 * _to_unit(latent["psychological_safety"], "agree_6")
                + 0.10 * (1.0 - _to_unit(latent["burnout_risk"], "freq_5"))
            )
            latent["work_engagement"] = float(
                np.clip(_from_unit(resource_index, "freq_5") + rng.normal(0.0, 0.35), 1.0, 5.0)
            )

            ret_unit = 0.0
            total_w = sum(abs(w) for w in cfg["stay_weights"].values())
            for cid, w in cfg["stay_weights"].items():
                u = _to_unit(latent[cid], CONSTRUCTS[cid]["scale_type"])
                ret_unit += (abs(w) / total_w) * (u if w >= 0 else 1.0 - u)
            latent["retention_attachment"] = float(
                np.clip(_from_unit(ret_unit, "agree_6") + rng.normal(0.0, 0.42), 1.0, 6.0)
            )

            item_values: dict[str, int] = {}
            for cid, meta in CONSTRUCTS.items():
                s_type = meta["scale_type"]
                item_sd = 0.50 if s_type == "freq_5" else 0.62
                for code in get_construct_items(cid):
                    item_values[code] = _clamp_discrete(latent[cid] + rng.normal(0.0, item_sd), s_type)

            rows.append(
                {
                    "response_id": "",
                    "split": dept_splits[i],
                    "survey_cycle": SURVEY_CYCLE_LABEL,
                    "department": dept,
                    "tenure_band": str(tenures[i]),
                    "work_mode": str(work_modes[i]),
                    "_archetype": archetype,
                    "_isolated_cid": isolated_cid,
                    "_buffer_cid": buffer_cid,
                    **item_values,
                }
            )

    resp_df = pd.DataFrame(rows).sample(frac=1.0, random_state=int(rng.integers(1, 10_000))).reset_index(drop=True)
    resp_df["response_id"] = [f"RESP-{idx:04d}" for idx in range(1, len(resp_df) + 1)]
    return resp_df


def _pick_family(
    pool: list[TemplateFamily],
    subtype: str,
    prompt_code: str,
    preferred_constructs: list[str],
    c_health: dict[str, float],
    rng: np.random.Generator,
) -> TemplateFamily | None:
    """
    Select a split-safe template family matching subtype, prompt, and target
    construct while strictly enforcing psychometric coherence between the
    comment's topic and the respondent's observed construct health.
    """
    healthy_target_subtypes = {
        "literal_praise",
        "hard_neg_silver_lining",
        "hard_neg_hyperbolic_enthusiasm",
    }
    candidates = [
        f for f in pool
        if f.subtype == subtype and prompt_code in f.allowed_prompts
    ]
    if not candidates:
        return None

    if subtype in healthy_target_subtypes:
        coherent = [f for f in candidates if c_health.get(f.target_construct, 50.0) >= 60.0]
    else:
        coherent = [f for f in candidates if c_health.get(f.target_construct, 50.0) <= 50.0]

    if not coherent:
        return None

    for cid in preferred_constructs:
        matched = [f for f in coherent if f.target_construct == cid]
        if matched:
            return matched[int(rng.integers(0, len(matched)))]
    return coherent[int(rng.integers(0, len(coherent)))]


def generate_benchmark_dataset(
    n_respondents: int = DEFAULT_N_RESPONDENTS,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate both the respondent-level table and the labeled comment-level
    multimodal sarcasm benchmark with strict zero-leakage train/val/test splits.
    """
    rng = np.random.default_rng(seed)
    families = _build_template_library()
    split_pools = _partition_template_families(families, rng)

    isolated_cids_by_split = {
        sp: sorted({f.target_construct for f in fams if f.subtype == "isolated_stressor_sarcasm"})
        for sp, fams in split_pools.items()
    }
    resp_df = _generate_respondents(
        n_respondents=n_respondents,
        rng=rng,
        isolated_cids_by_split=isolated_cids_by_split,
    )
    composites = compute_construct_composites(resp_df)
    health_df = compute_construct_health_features(resp_df)
    enriched = pd.concat([resp_df, composites, health_df], axis=1)

    comment_records: list[dict[str, Any]] = []
    comment_counter = 0

    for _, row in enriched.iterrows():
        split = str(row["split"])
        pool = split_pools[split]
        global_h = float(row["global_health_index"])
        burnout_h = float(row["health_burnout_risk"])
        archetype = str(row["_archetype"])
        isolated_cid = str(row["_isolated_cid"])
        buffer_cid = str(row["_buffer_cid"])

        c_health = {cid: float(row[f"health_{cid}"]) for cid in ALL_CONSTRUCT_IDS}
        strained_cids = [cid for cid, h in sorted(c_health.items(), key=lambda kv: kv[1]) if h <= 48.0]
        healthy_cids = [cid for cid, h in sorted(c_health.items(), key=lambda kv: kv[1], reverse=True) if h >= 62.0]

        prompt_pair = [
            "CORE_QUAL_1" if rng.random() < 0.78 else "CORE_QUAL_3",
            "CORE_QUAL_2" if rng.random() < 0.76 else "CORE_QUAL_3",
        ]

        # Slot 1: Positive-leaning or Neutral Prompt
        p1 = prompt_pair[0]
        if archetype == "buffered_strain" or (burnout_h <= 45.0 and len(healthy_cids) >= 2):
            if p1 == "CORE_QUAL_1" and rng.random() < 0.32 and strained_cids:
                s1 = "backhanded_praise_q1"
                pref1 = strained_cids
            elif rng.random() < 0.80:
                s1 = "hard_neg_silver_lining"
                pref1 = ([buffer_cid] if buffer_cid else []) + healthy_cids
            else:
                s1 = "hard_neg_constructive_optimism"
                pref1 = strained_cids or list(c_health.keys())
        elif global_h <= 46.0 and p1 == "CORE_QUAL_1" and rng.random() < 0.35 and strained_cids:
            s1 = "backhanded_praise_q1"
            pref1 = strained_cids
        elif healthy_cids:
            if rng.random() < 0.24:
                s1 = "hard_neg_hyperbolic_enthusiasm"
                pref1 = healthy_cids
            else:
                s1 = "literal_praise"
                pref1 = healthy_cids
        else:
            s1 = "hard_neg_constructive_optimism"
            pref1 = strained_cids or list(c_health.keys())

        # Slot 2: Blocker or Neutral Prompt
        p2 = prompt_pair[1]
        if archetype == "isolated_stressor" and isolated_cid and c_health[isolated_cid] <= 45.0:
            draw = rng.random()
            if draw < 0.52:
                s2 = "isolated_stressor_sarcasm"
                pref2 = [isolated_cid]
            elif draw < 0.80:
                s2 = "literal_complaint"
                pref2 = [isolated_cid]
            else:
                s2 = "hard_neg_constructive_optimism"
                pref2 = [isolated_cid]
        elif strained_cids:
            draw = rng.random()
            if draw < 0.56:
                s2 = "literal_complaint"
                pref2 = strained_cids
            elif draw < 0.88:
                s2 = str(
                    rng.choice(
                        ["exaggerated_praise", "deadpan_irony", "rhetorical_question", "mock_gratitude"],
                        p=[0.24, 0.30, 0.23, 0.23],
                    )
                )
                pref2 = strained_cids
            else:
                s2 = "hard_neg_constructive_optimism"
                pref2 = strained_cids
        else:
            if p2 == "CORE_QUAL_3" and rng.random() < 0.50:
                s2 = "literal_praise"
                pref2 = healthy_cids or list(c_health.keys())
            else:
                s2 = "hard_neg_constructive_optimism"
                pref2 = [cid for cid, _ in sorted(c_health.items(), key=lambda kv: kv[1])]

        for pcode, subtype, prefs in [(p1, s1, pref1), (p2, s2, pref2)]:
            fam = _pick_family(
                pool, subtype=subtype, prompt_code=pcode,
                preferred_constructs=prefs, c_health=c_health, rng=rng,
            )
            if fam is None and subtype in ("backhanded_praise_q1", "hard_neg_silver_lining"):
                fam = _pick_family(
                    pool, subtype="literal_praise", prompt_code=pcode,
                    preferred_constructs=healthy_cids, c_health=c_health, rng=rng,
                )
            elif fam is None and subtype != "literal_complaint":
                fam = _pick_family(
                    pool, subtype="literal_complaint", prompt_code=pcode,
                    preferred_constructs=strained_cids, c_health=c_health, rng=rng,
                )
            if fam is None:
                continue

            comment_counter += 1
            text = _render_template(fam.template, rng)
            st_meta = CHALLENGE_SUBTYPES[fam.subtype]
            p_meta = QUALITATIVE_PROMPTS[pcode]
            target_h = float(c_health[fam.target_construct])

            rec: dict[str, Any] = {
                "comment_id": f"CMT-{comment_counter:05d}",
                "response_id": row["response_id"],
                "split": split,
                "template_family_id": fam.family_id,
                "survey_cycle": row["survey_cycle"],
                "department": row["department"],
                "tenure_band": row["tenure_band"],
                "work_mode": row["work_mode"],
                "prompt_code": pcode,
                "prompt_label": p_meta["label"],
                "prompt_expected_polarity": p_meta["expected_polarity"],
                "prompt_text": p_meta["prompt"],
                "comment_text": text,
                "target_construct": fam.target_construct,
                "quadrant": st_meta["quadrant"],
                "challenge_subtype": fam.subtype,
                "surface_tone": st_meta["surface_tone"],
                "is_sarcastic": int(st_meta["is_sarcastic"]),
                "true_sentiment": st_meta["true_sentiment"],
                "target_construct_health": round(target_h, 2),
                "global_health_index": round(global_h, 2),
                "health_gap_target_minus_global": round(target_h - global_h, 2),
            }

            for col in ALL_ITEM_CODES:
                rec[col] = int(row[col])
            for col in composites.columns:
                rec[col] = float(row[col])
            for col in health_df.columns:
                if col != "global_health_index":
                    rec[col] = float(row[col])

            comment_records.append(rec)

    benchmark_df = pd.DataFrame(comment_records)
    clean_resp_df = resp_df.drop(columns=["_archetype", "_isolated_cid", "_buffer_cid"])
    return clean_resp_df, benchmark_df


def _cronbach_alpha(item_df: pd.DataFrame) -> float:
    k = item_df.shape[1]
    if k < 2:
        return float("nan")
    item_vars = item_df.var(axis=0, ddof=1).sum()
    total_var = item_df.sum(axis=1).var(ddof=1)
    return float((k / (k - 1)) * (1.0 - item_vars / total_var)) if total_var > 0 else float("nan")


def _spearman_brown(item_df: pd.DataFrame) -> float:
    r = float(item_df.iloc[:, 0].corr(item_df.iloc[:, 1]))
    return float((2.0 * r) / (1.0 + r)) if not np.isnan(r) and (1.0 + r) != 0 else float("nan")


def _quick_shortcut_audit(benchmark_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Run two trivial baselines on the TEST split to prove that neither simple
    score-mismatch heuristics nor tabular-only models trivially solve the benchmark.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.preprocessing import StandardScaler

    train = benchmark_df[benchmark_df["split"] == "train"]
    test = benchmark_df[benchmark_df["split"] == "test"]
    y_test = test["is_sarcastic"].to_numpy()

    pos_lex = (
        "love", "great", "awesome", "thrilled", "bravo", "grateful", "thanks", "thank",
        "wonderful", "fantastic", "adore", "happy", "enjoy", "impressed", "obsessed",
        "appreciate", "glad", "encouraged", "optimistic", "reassuring", "excited", "hopeful", "helpful",
    )
    has_pos = test["comment_text"].str.lower().apply(lambda t: any(w in t for w in pos_lex))
    naive_pred = (
        (test["prompt_code"] == "CORE_QUAL_2")
        & has_pos
        & ((test["comp_burnout_risk"] >= 3.0) | (test["comp_retention_attachment"] <= 3.0))
    ).astype(int).to_numpy()

    tab_cols = [f"health_{cid}" for cid in ALL_CONSTRUCT_IDS] + ["global_health_index", "health_dispersion_sd"]
    X_tr = pd.get_dummies(train[tab_cols + ["prompt_code"]], columns=["prompt_code"], dtype=float)
    X_te = pd.get_dummies(test[tab_cols + ["prompt_code"]], columns=["prompt_code"], dtype=float).reindex(
        columns=X_tr.columns, fill_value=0.0
    )
    scaler = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(scaler.fit_transform(X_tr), train["is_sarcastic"].to_numpy())
    tab_pred = clf.predict(scaler.transform(X_te))

    def _metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
        return {
            "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 3),
            "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 3),
            "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 3),
        }

    return {
        "naive_rule_q2_pos_plus_strain": _metrics(y_test, naive_pred),
        "tabular_plus_prompt_no_text": _metrics(y_test, tab_pred),
    }


def print_audit_report(resp_df: pd.DataFrame, benchmark_df: pd.DataFrame, out_dir: Path) -> None:
    report = validate_benchmark_df(benchmark_df)
    print("=" * 84)
    print("SURVEY SCORE-INCONGRUITY & SARCASM BENCHMARK — GENERATION AUDIT")
    print("=" * 84)
    print(f"Output Directory          : {out_dir.resolve()}")
    print(f"Schema & Leakage Valid    : {report.is_valid}")
    print(f"Respondents / Comments    : {report.n_respondents} respondents -> {report.n_comments} labeled comments")
    print(f"Split Counts              : {report.split_counts}")
    print(f"Overall Sarcasm Rate      : {report.sarcasm_rate_pct:.2f}%")
    print(
        f"Leakage Check (Overlap=0) : respondents={report.respondent_leakage_pairs} | "
        f"template_families={report.template_leakage_pairs} | exact_text={report.exact_text_leakage_pairs}"
    )
    if report.errors:
        for err in report.errors:
            print(f"  [ERROR] {err}")

    print("\n--- Quadrant Distribution by Split ---")
    print(pd.crosstab(benchmark_df["quadrant"], benchmark_df["split"], margins=True).to_string())

    print("\n--- Challenge Subtype Distribution by Split ---")
    print(pd.crosstab(benchmark_df["challenge_subtype"], benchmark_df["split"], margins=True).to_string())

    print("\n--- Sarcasm Rate by Prompt Code ---")
    prompt_tbl = (
        benchmark_df.groupby("prompt_code")["is_sarcastic"]
        .agg(n="count", sarcastic_n="sum", sarcasm_pct=lambda s: round(float(s.mean() * 100.0), 1))
    )
    print(prompt_tbl.to_string())

    print("\n--- Psychometric Coherence Check (Mean Target vs. Global Health, 0-100) ---")
    compact_coh = pd.DataFrame({
        "n": benchmark_df.groupby("challenge_subtype").size(),
        "target_h_mean": benchmark_df.groupby("challenge_subtype")["target_construct_health"].mean().round(1),
        "target_h_min": benchmark_df.groupby("challenge_subtype")["target_construct_health"].min().round(1),
        "target_h_max": benchmark_df.groupby("challenge_subtype")["target_construct_health"].max().round(1),
        "global_h_mean": benchmark_df.groupby("challenge_subtype")["global_health_index"].mean().round(1),
        "gap_mean": benchmark_df.groupby("challenge_subtype")["health_gap_target_minus_global"].mean().round(1),
    })
    print(compact_coh.to_string())

    print(f"\n--- Psychometric Internal Consistency (Respondent Level, N={len(resp_df)}) ---")
    for cid in ALL_CONSTRUCT_IDS:
        cols = get_construct_items(cid)
        rel = _spearman_brown(resp_df[cols]) if len(cols) == 2 else _cronbach_alpha(resp_df[cols])
        metric = "Spearman-Brown" if len(cols) == 2 else "Cronbach alpha"
        print(f"  {CONSTRUCTS[cid]['short_name']:28s} ({len(cols)} items, {metric:14s}) = {rel:.3f}")

    try:
        audit = _quick_shortcut_audit(benchmark_df)
        print("\n--- Anti-Shortcut Difficulty Audit (TEST Split) ---")
        for name, m in audit.items():
            print(f"  {name:34s} -> Precision={m['precision']:.3f} | Recall={m['recall']:.3f} | F1={m['f1']:.3f}")
    except Exception as exc:
        print(f"\n[Note] Skipped sklearn anti-shortcut audit: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multimodal survey sarcasm benchmark CSVs.")
    parser.add_argument("--n-respondents", type=int, default=DEFAULT_N_RESPONDENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resp_df, benchmark_df = generate_benchmark_dataset(
        n_respondents=args.n_respondents,
        seed=args.seed,
    )

    resp_df.to_csv(args.out_dir / "respondents.csv", index=False)
    benchmark_df.to_csv(args.out_dir / "benchmark_full.csv", index=False)
    for split_name in ("train", "val", "test"):
        split_df = benchmark_df[benchmark_df["split"] == split_name]
        split_df.to_csv(args.out_dir / f"{split_name}.csv", index=False)

    print_audit_report(resp_df, benchmark_df, args.out_dir)


if __name__ == "__main__":
    main()