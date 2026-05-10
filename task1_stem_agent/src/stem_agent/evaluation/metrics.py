from __future__ import annotations


def safe_equal(left, right) -> bool:
    return left == right


def ratio(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else round(numerator / denominator, 4)

