"""
preprocess.py
-------------
Shared text-cleaning utilities used by BOTH the training scripts and the
inference router. Keeping this logic in one place guarantees that a ticket
is cleaned exactly the same way at prediction time as it was at training
time (a very common source of silent accuracy loss if you skip it).

Design choices (and why):
- We keep it simple and transparent (regex-based) rather than a heavy NLP
  pipeline, because TF-IDF + linear models work best with light, predictable
  cleaning. Aggressive stemming/lemmatization tends to hurt interpretability
  without a meaningful accuracy gain for this kind of dataset.
- We deliberately do NOT remove numbers, since ticket text often contains
  meaningful identifiers (error codes, amounts) that correlate with category
  and priority.
"""

import re

# Placeholder tokens the dataset uses for redacted customer info, e.g. "<n>"
_PLACEHOLDER_PATTERN = re.compile(r"<[^>]+>")
# Collapse the literal "\n" sequences (present as text, not real newlines)
_LITERAL_NEWLINE_PATTERN = re.compile(r"\\n|\r\n|\r|\n")
# URLs and emails (rarely informative for category/priority, mostly noise)
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
# Anything that isn't a letter, digit, or basic punctuation
_NON_ALPHANUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s.,!?']")
# Multiple whitespace -> single space
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single raw string (subject or body) for modeling.

    Steps: drop redacted placeholders/URLs/emails, unescape literal newlines,
    strip unusual characters, lowercase, and collapse whitespace.
    """
    if not isinstance(text, str):
        return ""

    text = _PLACEHOLDER_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub(" ", text)
    text = _EMAIL_PATTERN.sub(" ", text)
    text = _LITERAL_NEWLINE_PATTERN.sub(" ", text)
    text = _NON_ALPHANUM_PATTERN.sub(" ", text)
    text = text.lower()
    text = _MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


def build_ticket_text(subject: str, body: str) -> str:
    """Combine subject + body into the single text field the models use.

    The subject is repeated twice: subjects are short and dense with
    category signal (e.g. "Billing Issue", "Password Reset"), so giving it
    a little extra weight relative to the much longer body improves the
    TF-IDF signal without needing a custom weighting scheme.
    """
    subject_clean = clean_text(subject)
    body_clean = clean_text(body)
    return f"{subject_clean} {subject_clean} {body_clean}".strip()
