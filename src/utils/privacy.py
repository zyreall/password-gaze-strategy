import re
from typing import Iterable
import pandas as pd

DEFAULT_SENSITIVE_SUBSTRINGS = {
    "password", "passwd", "pwd", "ssn", "social_security",
    "credit", "card", "dob", "birth", "private", "token", "api_key", "apikey"
}
DEFAULT_SENSITIVE_REGEX = [
    r"pass(word|wd)?",
    r"ssn|social[_-]?security",
    r"card(_number)?|credit",
    r"api[_-]?key|token",
    r"dob|date[_-]?of[_-]?birth",
]

def is_sensitive_col(col_name: str,
                     substrings: Iterable[str] = DEFAULT_SENSITIVE_SUBSTRINGS,
                     regex_patterns: Iterable[str] = DEFAULT_SENSITIVE_REGEX) -> bool:
    if not isinstance(col_name, str):
        return False
    lname = col_name.lower()
    for s in substrings:
        if s in lname:
            return True
    for pat in regex_patterns:
        if re.search(pat, lname, flags=re.IGNORECASE):
            return True
    return False

def drop_sensitive_columns(df: pd.DataFrame,
                           substrings: Iterable[str] = DEFAULT_SENSITIVE_SUBSTRINGS,
                           regex_patterns: Iterable[str] = DEFAULT_SENSITIVE_REGEX,
                           raise_on_found: bool = False) -> pd.DataFrame:
    """
    Remove sensitive columns by substring/regex (case-insensitive).
    If raise_on_found True, raises ValueError listing removed columns.
    """
    if df is None:
        return df
    sensitive_cols = [c for c in df.columns if is_sensitive_col(c, substrings, regex_patterns)]
    if sensitive_cols:
        # optional: use logging if available in your project
        try:
            import logging
            logging.getLogger(__name__).info("Dropping sensitive columns: %s", sensitive_cols)
        except Exception:
            pass
    df_clean = df.drop(columns=sensitive_cols, errors="ignore").copy()
    if raise_on_found and sensitive_cols:
        raise ValueError(f"Sensitive columns found and dropped: {sensitive_cols}")
    return df_clean

