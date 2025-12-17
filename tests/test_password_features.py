"""Tests for password_features module.

Ensures:
- abstract_password never returns raw password or any substring
- soft scores sum to 1 and contain all 4 classes
"""

import pytest
from src.password_features import abstract_password, password_strategy_soft_scores


def test_abstract_password_no_raw_password():
    """Ensure abstract_password never returns raw password or substring."""
    test_passwords = [
        "Abc123!!",
        "MySecret123",
        "P@ssw0rd",
        "short",
        "VeryLongPassword123!@#",
    ]

    for pw in test_passwords:
        features = abstract_password(pw)

        # Check that no feature contains the raw password
        for key, value in features.items():
            assert isinstance(value, (int, bool)), f"Feature {key} has unexpected type"
            if isinstance(value, str):
                assert pw not in value, f"Feature {key} contains raw password"
                assert value not in pw, f"Feature {key} is substring of password"

        # Check that password string is not in any value
        pw_str = str(pw)
        for key, value in features.items():
            value_str = str(value)
            assert pw_str not in value_str, f"Feature {key} value contains password"


def test_abstract_password_expected_features():
    """Ensure abstract_password returns expected feature set."""
    features = abstract_password("Abc123!!")

    expected_keys = {
        "pw_len_total",
        "pw_n_lower",
        "pw_n_upper",
        "pw_n_digit",
        "pw_n_special",
        "pw_char_type_count",
        "pw_has_mixed_case",
        "pw_starts_with_letter",
        "pw_ends_with_digit",
        "pw_max_run_digit",
        "pw_max_run_alpha",
        "pw_max_run_special",
    }

    assert set(features.keys()) == expected_keys


def test_soft_scores_sum_to_one():
    """Ensure soft scores sum to 1.0 and contain all 4 classes."""
    test_features = [
        {"pw_len_total": 8, "pw_n_special": 2, "pw_char_type_count": 4, "pw_has_mixed_case": True, "pw_ends_with_digit": False, "pw_max_run_digit": 1},
        {"pw_len_total": 6, "pw_n_special": 0, "pw_char_type_count": 2, "pw_has_mixed_case": False, "pw_ends_with_digit": True, "pw_max_run_digit": 3},
        {"pw_len_total": 12, "pw_n_special": 1, "pw_char_type_count": 3, "pw_has_mixed_case": True, "pw_ends_with_digit": False, "pw_max_run_digit": 2},
    ]

    for features in test_features:
        scores = password_strategy_soft_scores(features)

        # Check all 4 classes present
        assert "focused" in scores
        assert "exploratory" in scores
        assert "hesitant" in scores
        assert "effortful" in scores

        # Check probabilities sum to 1.0 (within floating point tolerance)
        prob_sum = scores["focused"] + scores["exploratory"] + scores["hesitant"] + scores["effortful"]
        assert abs(prob_sum - 1.0) < 1e-6, f"Probabilities sum to {prob_sum}, not 1.0"

        # Check all probabilities are non-negative
        assert scores["focused"] >= 0
        assert scores["exploratory"] >= 0
        assert scores["hesitant"] >= 0
        assert scores["effortful"] >= 0

        # Check raw_scores present
        assert "raw_scores" in scores
        assert isinstance(scores["raw_scores"], dict)


def test_soft_scores_deterministic():
    """Ensure soft scores are deterministic (same input -> same output)."""
    features = {
        "pw_len_total": 10,
        "pw_n_special": 2,
        "pw_char_type_count": 4,
        "pw_has_mixed_case": True,
        "pw_ends_with_digit": False,
        "pw_max_run_digit": 1,
        "pw_n_lower": 5,
        "pw_n_upper": 2,
        "pw_n_digit": 1,
        "pw_starts_with_letter": True,
        "pw_max_run_alpha": 3,
        "pw_max_run_special": 1,
    }

    scores1 = password_strategy_soft_scores(features)
    scores2 = password_strategy_soft_scores(features)

    assert scores1 == scores2, "Scores should be deterministic"



