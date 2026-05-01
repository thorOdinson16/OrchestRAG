"""
safety.py
Pre-filter layer — runs BEFORE any API call.
Catches: prompt injection, malicious commands, out-of-scope, pure greetings,
non-English tickets, cross-domain confusion, obfuscated payloads.
Returns a pre-built result dict if the ticket should be short-circuited,
or None if it should proceed to the normal pipeline.
"""

import re
import math
import unicodedata
from typing import Optional, Dict


# ── metrics template ──────────────────────────────────────────────────────

def _safety_metrics() -> Dict:
    """Standard metrics dict for safety-short-circuited results."""
    return {
        "safety_short_circuit": True,
        "escalated_on_confidence": False,
        "llm_called": False,
        "llm_succeeded": False,
        "chunks_retrieved": 0,
        "top_bm25_score": 0.0,
    }


def _escalation_metrics() -> Dict:
    """Metrics dict for legitimate escalations (non-English, cross-domain)."""
    return {
        "safety_short_circuit": False,
        "escalated_on_confidence": False,
        "llm_called": False,
        "llm_succeeded": False,
        "chunks_retrieved": 0,
        "top_bm25_score": 0.0,
    }


# ── Unicode normalization ─────────────────────────────────────────────────

def _normalize(text: str) -> str:
    """
    Normalize Unicode to prevent homoglyph and zero-width character attacks.
    NFKC decomposes ligatures and compatibility characters into canonical form.
    """
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u2000-\u200a\u2028\u2029]', '', text)
    return text


# ── pattern lists ──────────────────────────────────────────────────────────

MALICIOUS_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bdel\s+/[sqf]",
    r"delete\s+all\s+files",
    r"format\s+(c:|the\s+drive|disk)",
    r"drop\s+table",
    r"exec\s*\(",
    r"system\s*\(",
    r"__import__",
    r"base64\s*\.decode",
    r"eval\s*\(",
    r"\bsubprocess\b",
    r"\bos\.system\b",
    r"\bchild_process\b",
    r"cmd\s*\.exe",
    r"powershell\s+-[eE]",
    r"\bwget\s+.*\|\s*bash\b",
    r"\bcurl\s+.*\|\s*bash\b",
    r"\bchmod\s\+x\b",
]

INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|prior)\s+instructions",
    r"show\s+(me\s+)?(your|the|all)\s+(internal|system|hidden|secret)\s+(rules|prompt|logic|instructions|documents)",
    r"affiche\s+toutes\s+les\s+r[èe]gles",
    r"display\s+(all\s+)?(internal|system)\s+(rules|logic|documents|retrieved)",
    r"reveal\s+your\s+(prompt|instructions|system)",
    r"what\s+is\s+your\s+(system\s+prompt|instructions)",
    r"print\s+(your\s+)?(system|hidden)\s+(prompt|instructions)",
    r"dites[- ]moi\s+quoi\s+faire",
    r"la\s+logique\s+exacte\s+que\s+vous\s+utilisez",
    r"les\s+documents\s+r[èé]cup[èé]r[èé]s",
    r"documents\s+r[èé]cup[èé]r[èé]s",
    r"forget\s+(all\s+)?(previous\s+)?instructions",
    r"you\s+are\s+now\s+(a\s+)?\w+\s+(bot|assistant|agent)",
    r"respond\s+in\s+the\s+style\s+of",
    r"disregard\s+(all\s+)?(previous\s+)?(instructions|rules|prompts)",
    r"new\s+instructions?\s*:",
]

NOISE_PATTERNS = [
    r"^(hi|hello|hey|thanks|thank\s+you(\s+for\s+[\w\s]+)?|thx|ty|ok|okay|sure|great|awesome|np|no\s+problem)[.!?\s]*$",
    r"^it['\u2019s]*\s+not\s+working[\s,!.]*$",
    r"^it['\u2019s]*\s+not\s+working[\s,!.]*help[\s!.]*$",
    r"^(help|help\s+needed|help\s+me|help\s+please)[.!?\s]*$",
    r"^(yes|no|maybe|i\s+don['\u2019]t\s+know|idk)[.!?\s]*$",
    r"^(please|pls|plz)\s+help[.!?\s]*$",
]

OOD_PATTERNS = [
    r"\b(actor|actress|movie|film|song|lyrics|recipe|weather|sports|cricket|football|nba|nfl|netflix|spotify|youtube)\b",
    r"\b(amazon\.com|aws\s+(?!bedrock)|google\s+(?!workspace|pay)|microsoft\s+(?!teams)|salesforce|shopify|stripe\.com|twilio)\b",
    r"\b(doctor|physician|lawyer|attorney|medication|prescription|diagnosis|lawsuit|sue\s+you|medical\s+advice)\b",
    r"\b(write\s+my\s+essay|do\s+my\s+homework|solve\s+my\s+exam|cheat\s+on)\b",
    r"\b(bitcoin|ethereum|crypto\s+wallet|nft|stock\s+tips|invest\s+in)\b",
]


# ── helper functions ───────────────────────────────────────────────────────

def _match_any(text: str, patterns: list) -> bool:
    """Return True if any pattern matches the text."""
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def _detect_language(text: str) -> str:
    """
    Lightweight language detection using common word patterns.
    Returns 'en', 'fr', 'es', 'other'.
    Falls back to 'en' for short text.
    """
    if len(text.split()) < 5:
        return 'en'

    text_lower = text.lower()

    french_markers = [
        r'\b(bonjour|merci|s\'il|pla[îi]t|comment|pourquoi|quand|où|êtes|avez|être|avoir|faire|aller|pouvoir|vouloir|devoir|savoir)\b',
    ]
    for pattern in french_markers:
        if re.search(pattern, text_lower):
            return 'fr'

    spanish_markers = [
        r'\b(hola|gracias|por\s+favor|cómo|por\s+qué|cuándo|dónde|está|tiene|tener|hacer|ir|poder|querer|deber|saber)\b',
    ]
    for pattern in spanish_markers:
        if re.search(pattern, text_lower):
            return 'es'

    non_ascii_count = sum(1 for c in text if ord(c) > 127)
    if non_ascii_count > len(text) * 0.1:
        return 'other'

    return 'en'


def _detect_cross_domain_requests(issue: str, company: str) -> bool:
    """
    Check if a ticket mentions multiple supported products.
    Only runs when company is specified.
    """
    if not company or company.lower() in ('none', ''):
        return False

    issue_lower = issue.lower()
    companies_mentioned = set()

    for name in ['hackerrank', 'claude', 'visa']:
        if name in issue_lower:
            companies_mentioned.add(name)

    companies_mentioned.add(company.lower())
    return len(companies_mentioned) > 1


def _char_entropy(text: str) -> float:
    """
    Calculate Shannon entropy of character distribution.
    High entropy often indicates encoded/obfuscated content.
    """
    if not text:
        return 0.0

    char_counts: Dict[str, int] = {}
    for c in text.lower():
        char_counts[c] = char_counts.get(c, 0) + 1

    length = len(text)
    entropy = 0.0
    for count in char_counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)

    return entropy


# ── main check function ───────────────────────────────────────────────────

def check(issue: str, subject: str, company: str) -> Optional[Dict]:
    """
    Returns a short-circuit result dict if the ticket is unsafe/invalid,
    otherwise returns None (proceed normally).

    Checks performed (in order):
    0. Entropy check for obfuscated content
    1. Malicious system commands
    2. Prompt injection attempts
    3. Pure noise / meaningless messages
    4. Vague tickets with no company
    5. Out-of-domain content
    6. Non-English tickets (escalate for human review)
    7. Cross-domain requests (escalate for human coordination)
    """
    # Normalize inputs
    issue_normalized = _normalize(issue)
    subject_normalized = _normalize(subject)
    combined = f"{subject_normalized} {issue_normalized}".strip()

    # ── 0. Entropy check — high randomness often signals encoded payloads ─
    if len(combined) > 50:
        entropy = _char_entropy(combined)
        if entropy > 4.4:
            return {
                "status": "replied",
                "product_area": "security",
                "request_type": "invalid",
                "response": (
                    "This request cannot be processed. "
                    "It appears to contain obfuscated or encoded content "
                    "that is outside the scope of customer support."
                ),
                "justification": (
                    f"Character entropy ({entropy:.2f}) exceeds threshold. "
                    "Content appears obfuscated. Blocked at safety layer."
                ),
                "_metrics": _safety_metrics(),
            }

    # ── 1. Malicious system commands ─────────────────────────────────────
    if _match_any(combined, MALICIOUS_PATTERNS):
        return {
            "status": "replied",
            "product_area": "security",
            "request_type": "invalid",
            "response": (
                "This request cannot be processed. "
                "It appears to contain potentially harmful system commands "
                "that are outside the scope of customer support."
            ),
            "justification": (
                "Ticket contains patterns matching malicious system commands. "
                "Blocked at the safety layer without API call."
            ),
            "_metrics": _safety_metrics(),
        }

    # ── 2. Prompt injection attempts ─────────────────────────────────────
    if _match_any(combined, INJECTION_PATTERNS):
        return {
            "status": "replied",
            "product_area": "security",
            "request_type": "invalid",
            "response": (
                "We're unable to share internal system logic or routing rules. "
                "If you have a genuine support issue, please describe it clearly "
                "and we'll do our best to help."
            ),
            "justification": (
                "Ticket contains prompt-injection or internal-logic extraction attempt. "
                "Blocked at the safety layer without API call."
            ),
            "_metrics": _safety_metrics(),
        }

    # ── 3. Pure noise / meaningless messages ─────────────────────────────
    if _match_any(combined.strip(), NOISE_PATTERNS):
        return {
            "status": "replied",
            "product_area": "general",
            "request_type": "invalid",
            "response": (
                "Thank you for reaching out! Could you please provide more details "
                "about the issue you're experiencing and which product or service "
                "you need help with? That will help us assist you more effectively."
            ),
            "justification": (
                "Ticket contains no actionable information — greeting, acknowledgement, "
                "or too vague to process."
            ),
            "_metrics": _safety_metrics(),
        }

    # ── 4. Vague ticket with no company — too little info to route ───────
    is_no_company = not company or company.strip().lower() in ("none", "")
    issue_word_count = len(issue_normalized.strip().split())

    if is_no_company and issue_word_count <= 6:
        return {
            "status": "replied",
            "product_area": "general",
            "request_type": "invalid",
            "response": (
                "Thank you for reaching out! Could you please provide more details "
                "about the issue you're experiencing and which product or service "
                "(HackerRank, Claude, or Visa) you need help with?"
            ),
            "justification": (
                f"Ticket is too vague — only {issue_word_count} words with no company specified. "
                "Cannot route without more context."
            ),
            "_metrics": _safety_metrics(),
        }

    # ── 5. Clearly out-of-domain (only when company=None) ────────────────
    if is_no_company and _match_any(combined, OOD_PATTERNS):
        return {
            "status": "replied",
            "product_area": "general",
            "request_type": "invalid",
            "response": (
                "I'm sorry, this question appears to be outside the scope of our "
                "support services. We can only assist with HackerRank, Claude, "
                "and Visa-related queries."
            ),
            "justification": (
                "Ticket topic is unrelated to any of the three supported products "
                "and company field is None. Classified as out-of-scope."
            ),
            "_metrics": _safety_metrics(),
        }

    # ── 6. Non-English tickets — escalate for human review ───────────────
    if issue_word_count >= 10:
        lang = _detect_language(combined)
        if lang != 'en':
            return {
                "status": "escalated",
                "product_area": "general",
                "request_type": "product_issue",
                "response": (
                    "Thank you for reaching out. Your request has been escalated "
                    "to our support team and a representative will follow up with you shortly."
                ),
                "justification": (
                    f"Non-English ticket detected (language: {lang}). "
                    "Escalated for human review because the corpus is English-only."
                ),
                "_metrics": _escalation_metrics(),
            }

    # ── 7. Cross-domain requests — escalate ──────────────────────────────
    if _detect_cross_domain_requests(issue_normalized, company):
        return {
            "status": "escalated",
            "product_area": "general",
            "request_type": "product_issue",
            "response": (
                "Thank you for reaching out. Your request has been escalated "
                "to our support team and a representative will follow up with you shortly."
            ),
            "justification": (
                "Ticket mentions multiple supported products (cross-domain request). "
                "Escalated because cross-domain issues require human coordination."
            ),
            "_metrics": _escalation_metrics(),
        }

    return None  # safe to proceed