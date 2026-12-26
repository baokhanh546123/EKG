"""Surface and key normalisation for entity strings."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import types as T


def normalize_surface(text: Optional[str]) -> Optional[str]:
    if text is None or not isinstance(text, str):
        return None
    value = unicodedata.normalize("NFKC", text)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^[^\w]+|[^\w]+$", "", value, flags=re.UNICODE)
    value = re.sub(r"(?:'s|\u2019s)$", "", value).strip()
    return value


def normalize_key(text: Optional[str]) -> Optional[str]:
    value = normalize_surface(text)
    if value is None:
        return None
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    value = value.replace(".", "")
    value = re.sub(r"^the\s+", "", value)
    value = re.sub(r"[^\w\s&\-']", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


@F.pandas_udf(T.StringType())
def surface_udf(values: pd.Series) -> pd.Series:
    return values.map(normalize_surface)


@F.pandas_udf(T.StringType())
def key_udf(values: pd.Series) -> pd.Series:
    return values.map(normalize_key)
