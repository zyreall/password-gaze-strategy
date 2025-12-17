"""Password abstraction and rule-based strategy scoring.

This module provides functions to:
- Abstract password strings into non-reversible feature vectors
- Compute rule-based soft scores for the 4 strategy classes

Hard constraints:
- Never returns raw password strings or any substring
- All outputs are deterministic
- Features are non-reversible (cannot reconstruct password)
"""

from __future__ import annotations

from typing import Dict
import numpy as np


def abstract_password(pw: str) -> Dict[str, int | bool]:
    """Extract abstract features from password string.

    Returns a dictionary with only abstract features:
    - pw_len_total: total length
    - pw_n_lower: count of lowercase letters
    - pw_n_upper: count of uppercase letters
    - pw_n_digit: count of digits
    - pw_n_special: count of special characters
    - pw_char_type_count: number of distinct character types (1-4)
    - pw_has_mixed_case: boolean, True if both upper and lower present
    - pw_starts_with_letter: boolean, True if first char is letter
    - pw_ends_with_digit: boolean, True if last char is digit
    - pw_max_run_digit: maximum consecutive digit run length
    - pw_max_run_alpha: maximum consecutive alphabetic run length
    - pw_max_run_special: maximum consecutive special char run length

    Args:
        pw: Password string (will be discarded immediately after feature extraction)

    Returns:
        Dictionary of abstract features (no raw password or substrings)
    """
    if not pw:
        pw = ""

    pw_len_total = len(pw)

    # Character type counts
    pw_n_lower = sum(1 for c in pw if c.islower())
    pw_n_upper = sum(1 for c in pw if c.isupper())
    pw_n_digit = sum(1 for c in pw if c.isdigit())
    pw_n_special = sum(1 for c in pw if not (c.isalnum() or c.isspace()))

    # Count distinct character types (lower, upper, digit, special)
    has_lower = pw_n_lower > 0
    has_upper = pw_n_upper > 0
    has_digit = pw_n_digit > 0
    has_special = pw_n_special > 0
    pw_char_type_count = sum([has_lower, has_upper, has_digit, has_special])

    # Mixed case
    pw_has_mixed_case = has_lower and has_upper

    # Positional features
    pw_starts_with_letter = len(pw) > 0 and pw[0].isalpha()
    pw_ends_with_digit = len(pw) > 0 and pw[-1].isdigit()

    # Maximum run lengths
    pw_max_run_digit = _max_run_length(pw, lambda c: c.isdigit())
    pw_max_run_alpha = _max_run_length(pw, lambda c: c.isalpha())
    pw_max_run_special = _max_run_length(pw, lambda c: not (c.isalnum() or c.isspace()))

    return {
        "pw_len_total": pw_len_total,
        "pw_n_lower": pw_n_lower,
        "pw_n_upper": pw_n_upper,
        "pw_n_digit": pw_n_digit,
        "pw_n_special": pw_n_special,
        "pw_char_type_count": pw_char_type_count,
        "pw_has_mixed_case": pw_has_mixed_case,
        "pw_starts_with_letter": pw_starts_with_letter,
        "pw_ends_with_digit": pw_ends_with_digit,
        "pw_max_run_digit": pw_max_run_digit,
        "pw_max_run_alpha": pw_max_run_alpha,
        "pw_max_run_special": pw_max_run_special,
    }


def _max_run_length(s: str, predicate) -> int:
    """Compute maximum consecutive run length for characters matching predicate."""
    if not s:
        return 0

    max_run = 0
    current_run = 0

    for c in s:
        if predicate(c):
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0

    return max_run


def password_strategy_soft_scores(features: Dict[str, int | bool]) -> Dict[str, float]:
    """Compute rule-based soft scores for 4 strategy classes.

    Returns a dictionary with:
    - focused: probability-like score
    - exploratory: probability-like score
    - hesitant: probability-like score
    - effortful: probability-like score
    - raw_scores: dict with raw scores before softmax (for debugging)

    Scoring rules (deterministic):
    - effortful: increases with char_type_count==4, mixed_case, n_special>0, len>=10
    - exploratory: increases with char_type_count>=3, len>=8, low max_run_digit
    - hesitant: increases with ends_with_digit, max_run_digit>=3, char_type_count<=2
    - focused: increases when len short OR char_type_count low OR no special

    Args:
        features: Dictionary from abstract_password()

    Returns:
        Dictionary with probabilities and raw scores
    """
    # Extract features
    pw_len_total = features["pw_len_total"]
    pw_n_special = features["pw_n_special"]
    pw_char_type_count = features["pw_char_type_count"]
    pw_has_mixed_case = features["pw_has_mixed_case"]
    pw_ends_with_digit = features["pw_ends_with_digit"]
    pw_max_run_digit = features["pw_max_run_digit"]

    # Initialize raw scores (non-negative)
    s_eff = 0.0  # effortful
    s_exp = 0.0  # exploratory
    s_hes = 0.0  # hesitant
    s_foc = 0.0  # focused

    # Effortful scoring
    if pw_char_type_count == 4:
        s_eff += 3.0
    if pw_has_mixed_case:
        s_eff += 2.0
    if pw_n_special > 0:
        s_eff += 2.0
    if pw_len_total >= 10:
        s_eff += 2.0

    # Exploratory scoring
    if pw_char_type_count >= 3:
        s_exp += 2.5
    if pw_len_total >= 8:
        s_exp += 2.0
    if pw_max_run_digit <= 2:
        s_exp += 1.5

    # Hesitant scoring
    if pw_ends_with_digit:
        s_hes += 2.0
    if pw_max_run_digit >= 3:
        s_hes += 2.5
    if pw_char_type_count <= 2:
        s_hes += 1.5

    # Focused scoring
    if pw_len_total < 8:
        s_foc += 2.0
    if pw_char_type_count <= 2:
        s_foc += 2.0
    if pw_n_special == 0:
        s_foc += 1.5

    # Ensure all scores are non-negative
    raw_scores = {
        "effortful": max(0.0, s_eff),
        "exploratory": max(0.0, s_exp),
        "hesitant": max(0.0, s_hes),
        "focused": max(0.0, s_foc),
    }

    # Convert to probabilities via softmax (stable implementation)
    scores_array = np.array([
        raw_scores["focused"],
        raw_scores["exploratory"],
        raw_scores["hesitant"],
        raw_scores["effortful"],
    ])

    # Stable softmax: subtract max to prevent overflow
    scores_shifted = scores_array - np.max(scores_array)
    exp_scores = np.exp(scores_shifted)
    probs = exp_scores / np.sum(exp_scores)

    return {
        "focused": float(probs[0]),
        "exploratory": float(probs[1]),
        "hesitant": float(probs[2]),
        "effortful": float(probs[3]),
        "raw_scores": raw_scores,
    }



