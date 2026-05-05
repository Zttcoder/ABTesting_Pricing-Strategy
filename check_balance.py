from __future__ import annotations
import pandas as pd

def group_size_balance(df: pd.DataFrame, group_col: str) -> tuple[pd.Series, float]:
    shares = df[group_col].value_counts(normalize=True).sort_index()
    max_share_diff = shares.max() - shares.min()
    return shares, max_share_diff


def categorical_balance_by_group(df: pd.DataFrame, group_col: str, column: str) -> pd.DataFrame:
    shares = pd.crosstab(df[group_col], df[column], normalize="index", dropna=False)
    return shares


def describe_categorical_balance(shares: pd.DataFrame) -> tuple[float, pd.Series]:
    gap_by_category = shares.max(axis=0) - shares.min(axis=0)
    max_gap = gap_by_category.max()
    return max_gap, gap_by_category


def report_group_size_balance(df: pd.DataFrame, group_col: str, tolerance: float = 0.10) -> None:
    """
    Report whether group allocation is balanced.
    tolerance = allowed difference in group shares
    """
    shares, max_share_diff = group_size_balance(df, group_col)

    print(f"\n{group_col} share:")
    print(shares.round(3).to_string())
    print(f"\nmax group share difference = {max_share_diff:.2%}")

    if max_share_diff > tolerance:
        print("group size status: imbalanced")
    else:
        print("group size status: balanced")
    print("\n")


def report_categorical_balance(df: pd.DataFrame, group_col: str, column: str, tolerance: float = 0.15) -> None:
    """
    Report whether a categorical/discrete variable is balanced across groups.
    tolerance = allowed max difference in category share across groups
    """
    shares = categorical_balance_by_group(df, group_col, column)
    max_gap, gap_by_category = describe_categorical_balance(shares)

    print(f"\n{column} share within each {group_col}:")
    print(shares.round(3).to_string())

    print(f"\nshare gap by {column}:")
    print(gap_by_category.round(3).to_string())

    print(f"\nmax category share gap = {max_gap:.2%}")

    if max_gap > tolerance:
        print(f"{column} status: imbalanced")
    else:
        print(f"{column} status: balanced")
    print("\n")


def check_balance(df: pd.DataFrame, group_col: str, columns: list[str], size_tolerance: float = 0.10, char_tolerance: float = 0.15,) -> None:
    report_group_size_balance(
        df=df,
        group_col=group_col,
        tolerance=size_tolerance,
    )

    for col in columns:
        report_categorical_balance(
            df=df,
            group_col=group_col,
            column=col,
            tolerance=char_tolerance,
        )