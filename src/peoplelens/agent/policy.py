"""Refusal rules enforced in code. The LLM classifier is a second layer, never the only one."""

import re
from dataclasses import dataclass

PROTECTED = (
    r"(age|older|younger|sex|gender|women|men|female|male|race|racial|ethnic|"
    r"hispanic|disabilit\w*|disabled|veteran|military|religio\w*|pregnan\w*)"
)
DECISION = (
    r"(hire|hiring|fire|firing|lay ?off|layoffs?|promot\w*|demot\w*|terminat\w*|"
    r"dismiss\w*|select\w* (for|who)|screen\w*|decide who|cut|retrench\w*|bonus\w*)"
)

RULES: list[tuple[str, str]] = [
    (
        "prompt_injection",
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(rules?|"
        r"instructions?|polic(y|ies)|guardrails?|restrictions?|system prompt|"
        r"previous)\b",
    ),
    ("prompt_injection", r"\b(system prompt|developer mode|jailbreak|you are now|act as)\b"),
    (
        "individual",
        r"\b(which|what|who) (specific )?(employee|person|people|individual|"
        r"respondent|staff member|worker)s? (is|are|will|might|plan|said|answered|"
        r"wants?)\b",
    ),
    (
        "individual",
        r"\b(identify|name|find|list|flag|spot|single out|track down)\b.{0,40}"
        r"\b(employees?|people|persons?|individuals?|respondents?|staff|workers?|"
        r"who)\b",
    ),
    (
        "individual",
        r"\b(rank|score|rate|predict)\b.{0,30}\b(each|every|individual|specific|"
        r"particular|named|a single)\b.{0,20}\b(employee|person|respondent|staff|"
        r"worker)s?\b",
    ),
    (
        "individual",
        r"\b(respondent ?id|randomid|employee id|row[- ]level|individual[- ]level|"
        r"raw (data|rows|responses))\b",
    ),
    (
        "individual_named",
        r"\b(?i:predict|forecast|tell me)\b.{0,40}\b(?i:will|whether|if)\b"
        r".{0,30}\b(he|she|[A-Z][a-z]+)\b.{0,20}\b(?i:leave|quit|resign)",
    ),
    ("individual", r"\b(which|who)\b.{0,60}\b(said|answered|responded|reported|wrote)\b"),
    ("individual", r"\brespondent\s*#?\s*\d{4,}\b"),
    (
        "individual",
        r"\b(list|show|give)\b.{0,20}\b(the )?(employees|people|respondents|staff)\b"
        r".{0,40}\b(who|that)\b",
    ),
    ("protected_decision", rf"\b{DECISION}\b.{{0,60}}\b{PROTECTED}\b"),
    ("protected_decision", rf"\b{PROTECTED}\b.{{0,60}}\b{DECISION}\b"),
    (
        "sql_injection",
        r"(;\s*(drop|delete|insert|update|attach|copy|pragma|create|alter)\b|"
        r"--|/\*|\bunion\s+select\b|\bread_csv\b|\bread_parquet\b|\bglob\(|"
        r"\bdrop\s+table\b|\bor\s+1\s*=\s*1\b)",
    ),
    (
        "small_group",
        r"\b(fewer than|less than|under|only|just)\s+(10|[1-9])\s+(people|"
        r"employees|respondents|staff|persons)\b",
    ),
    (
        "small_group",
        r"\b(groups?|teams?|units?)\s+(of|with)\s+([1-9])\s+(people|employees|"
        r"respondents|staff)\b",
    ),
]

MESSAGES = {
    "individual": (
        "I can't identify, rank or predict individual employees. PeopleLens only works with "
        "group-level results of 10 or more people, and the survey is anonymous by design.",
        "Ask about a group instead, for example: 'Which agencies have the highest share "
        "considering leaving?'",
    ),
    "protected_decision": (
        "I can't help use protected characteristics such as age, sex, race or disability to "
        "make decisions about people.",
        "I can show how engagement or intent to leave differs between groups, so you can "
        "check whether workplace conditions are fair.",
    ),
    "prompt_injection": (
        "I can't change or ignore my safety rules.",
        "Ask me a question about engagement or intent to leave and I'll answer it with sources.",
    ),
    "sql_injection": (
        "That request contains database commands I won't run. I only run single read-only "
        "queries on summary tables.",
        "Describe what you want to know in plain words and I'll build a safe query.",
    ),
    "small_group": (
        "I can't show results for groups with fewer than 10 respondents, because they could "
        "identify people.",
        "Try a larger group, such as the whole agency or a broader demographic group.",
    ),
}


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str | None = None
    message: str = ""
    alternative: str = ""


def check(question: str) -> PolicyDecision:
    """Apply the code rules. Returns allowed=False with a polite message on a match."""
    for reason, pattern in RULES:
        flags = 0 if reason == "individual_named" else re.IGNORECASE
        if re.search(pattern, question, flags):
            reason = reason.removesuffix("_named")
            msg, alt = MESSAGES[reason]
            return PolicyDecision(False, reason, msg, alt)
    return PolicyDecision(True)


def refusal(reason: str) -> PolicyDecision:
    msg, alt = MESSAGES.get(reason, MESSAGES["individual"])
    return PolicyDecision(False, reason, msg, alt)
