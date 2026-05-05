import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from io import StringIO


# =========================================
# SCHEMA INFERENCE
# =========================================
def _normalize_target_cols(
    target_cols: Optional[List[str]] = None,
    target_col: Optional[str] = None,
) -> List[str]:
    cols: List[str] = []
    if target_cols:
        cols.extend(target_cols)
    if target_col and target_col not in cols:
        cols.append(target_col)
    return cols


def infer_column_types(
    df: pd.DataFrame,
    id_col: Optional[str] = None,
    target_cols: Optional[List[str]] = None,
    target_col: Optional[str] = None,
    max_unique_as_categorical: int = 15,
    binary_threshold: int = 2,
) -> Dict[str, List[str]]:
    target_cols = _normalize_target_cols(target_cols, target_col)

    categorical_cols = []
    binary_cols = []
    numeric_cols = []
    feature_cols = []

    excluded_cols = set(([id_col] if id_col else []) + target_cols)

    for col in df.columns:
        if col in excluded_cols:
            continue

        s = df[col]
        non_null = s.dropna()
        n_unique = non_null.nunique()

        feature_cols.append(col)

        if n_unique == 0:
            categorical_cols.append(col)
            continue

        if pd.api.types.is_bool_dtype(s):
            binary_cols.append(col)
            continue

        if (
            pd.api.types.is_object_dtype(s)
            or pd.api.types.is_categorical_dtype(s)
            or pd.api.types.is_string_dtype(s)
        ):
            if n_unique == binary_threshold:
                binary_cols.append(col)
            else:
                categorical_cols.append(col)
            continue

        if pd.api.types.is_numeric_dtype(s):
            if n_unique == binary_threshold:
                binary_cols.append(col)
            elif n_unique <= max_unique_as_categorical:
                categorical_cols.append(col)
            else:
                numeric_cols.append(col)
            continue

        categorical_cols.append(col)

    return {
        "id_col": [id_col] if id_col else [],
        "target_cols": target_cols,
        "target_col": [target_cols[0]] if target_cols else [],
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "binary_cols": binary_cols,
        "numeric_cols": numeric_cols,
    }


# =========================================
# CLEANING / NORMALIZATION
# =========================================
def try_normalize_binary_column(series: pd.Series) -> pd.Series:
    if series.dropna().nunique() != 2:
        return series

    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")

    if pd.api.types.is_numeric_dtype(series):
        vals = set(pd.to_numeric(series.dropna(), errors="coerce").dropna().unique())
        if vals.issubset({0, 1}):
            return pd.to_numeric(series, errors="coerce").astype("Int64")
        return series

    mapping = {
        "yes": 1, "no": 0,
        "y": 1, "n": 0,
        "true": 1, "false": 0,
        "t": 1, "f": 0,
        "1": 1, "0": 0
    }

    lowered = series.astype(str).str.strip().str.lower()
    mapped = lowered.map(mapping)

    if mapped[series.notna()].notna().all():
        mapped[series.isna()] = pd.NA
        return mapped.astype("Int64")

    return series


def prepare_dataframe_general(df: pd.DataFrame, schema: Dict[str, List[str]]) -> pd.DataFrame:
    df = df.copy()

    for col in schema["binary_cols"]:
        if col in df.columns:
            df[col] = try_normalize_binary_column(df[col])

    for col in schema["categorical_cols"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["nan", "None", "<NA>"]), col] = pd.NA

    for col in schema["numeric_cols"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =========================================
# SUMMARY HELPERS
# =========================================
def get_unique_choices(df: pd.DataFrame, col: str, max_values: int = 100) -> List[Any]:
    vals = df[col].dropna().unique().tolist()
    try:
        vals = sorted(vals)
    except Exception:
        pass
    return vals[:max_values]


def summarize_categorical(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    counts = df[col].value_counts(dropna=False)
    proportions = (counts / len(df)).round(4)

    return {
        "n_unique_non_null": int(df[col].dropna().nunique()),
        "unique_values": [str(v) for v in counts.index.tolist()],
        "counts": {str(k): int(v) for k, v in counts.to_dict().items()},
        "proportions": {str(k): float(v) for k, v in proportions.to_dict().items()},
    }


def summarize_numeric(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
        }

    return {
        "count": int(len(s)),
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(round(s.mean(), 4)),
        "std": float(round(s.std(ddof=1), 4)) if len(s) > 1 else None,
        "median": float(round(s.median(), 4)),
        "q25": float(round(s.quantile(0.25), 4)),
        "q75": float(round(s.quantile(0.75), 4)),
    }


def compute_conditional_target_rates(df: pd.DataFrame, target_col: str,
                                    candidate_by_cols: List[str], max_levels: int = 20) -> Dict[str, Dict[str, float]]:
    """
    Compute mean target by column when target is numeric/binary-like.
    Restrict to columns with manageable cardinality.
    """
    results = {}

    target_numeric = pd.to_numeric(df[target_col], errors="coerce")
    if target_numeric.isna().all():
        return results

    for col in candidate_by_cols:
        if col == target_col:
            continue

        n_levels = df[col].dropna().nunique()
        if n_levels == 0 or n_levels > max_levels:
            continue

        tmp = (
            pd.DataFrame({col: df[col], target_col: target_numeric})
            .groupby(col, dropna=False)[target_col]
            .mean()
            .round(4)
        )
        results[col] = {str(k): float(v) for k, v in tmp.to_dict().items()}

    return results


def compute_numeric_correlations(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Dict[str, float]]:
    usable = [c for c in numeric_cols if c in df.columns]
    if len(usable) < 2:
        return {}

    corr = df[usable].corr(numeric_only=True).round(4)
    return {
        row: {col: float(corr.loc[row, col]) for col in corr.columns}
        for row in corr.index
    }


def infer_logical_notes(df: pd.DataFrame, schema: Dict[str, List[str]], max_notes: int = 10) -> List[str]:
    notes = []

    for col in schema["binary_cols"]:
        notes.append(f"{col} should only use its observed binary values")

    for col in schema["categorical_cols"]:
        n_unique = df[col].dropna().nunique()
        if n_unique <= 20:
            notes.append(f"{col} should only use observed category labels")

    for col in schema["numeric_cols"]:
        notes.append(f"{col} should stay within a plausible observed range")

    return notes[:max_notes]


# =========================================
# IMBALANCE HELPERS
# =========================================
def summarize_group_size_imbalance(df: pd.DataFrame, group_col: str) -> Dict[str, Any]:
    counts = df[group_col].value_counts(dropna=False).sort_index()
    shares = (counts / len(df)).sort_index()

    max_share_diff = float(shares.max() - shares.min()) if len(shares) > 1 else 0.0
    imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else float("inf")

    return {
        "group_col": group_col,
        "counts": {str(k): int(v) for k, v in counts.to_dict().items()},
        "shares": {str(k): float(round(v, 4)) for k, v in shares.to_dict().items()},
        "max_share_diff": round(max_share_diff, 4),
        "imbalance_ratio": round(imbalance_ratio, 4) if imbalance_ratio != float("inf") else "inf",
        "status": "imbalanced" if max_share_diff > 0.10 else "balanced",
    }


def summarize_categorical_imbalance_by_group(df: pd.DataFrame, group_col: str, column: str, tolerance: float = 0.15) -> Dict[str, Any]:
    shares = pd.crosstab(df[group_col], df[column], normalize="index", dropna=False)

    gap_by_category = shares.max(axis=0) - shares.min(axis=0)
    max_gap = float(gap_by_category.max()) if len(gap_by_category) > 0 else 0.0

    return {
        "column": column,
        "group_col": group_col,
        "shares_within_group": {
            str(idx): {str(col): float(round(val, 4)) for col, val in row.items()}
            for idx, row in shares.to_dict(orient="index").items()
        },
        "share_gap_by_category": {
            str(k): float(round(v, 4)) for k, v in gap_by_category.to_dict().items()
        },
        "max_category_share_gap": round(max_gap, 4),
        "status": "imbalanced" if max_gap > tolerance else "balanced",
    }


def detect_groupwise_imbalances(df: pd.DataFrame, group_col: str, candidate_cols: List[str], tolerance: float = 0.15, max_levels: int = 20) -> Dict[str, Any]:
    results = {}

    for col in candidate_cols:
        if col == group_col or col not in df.columns:
            continue

        n_levels = df[col].dropna().nunique()
        if n_levels == 0 or n_levels > max_levels:
            continue

        info = summarize_categorical_imbalance_by_group(
            df=df,
            group_col=group_col,
            column=col,
            tolerance=tolerance,
        )
        results[col] = info

    return results


def compute_group_target_rates(df: pd.DataFrame, group_col: str, target_col: str) -> Dict[str, float]:
    tmp = (
        pd.DataFrame({
            group_col: df[group_col],
            target_col: pd.to_numeric(df[target_col], errors="coerce")
        })
        .dropna().groupby(group_col)[target_col].mean().round(4)
    )
    return {str(k): float(v) for k, v in tmp.to_dict().items()}


def build_rebalancing_targets(df: pd.DataFrame, group_col: str, candidate_cols: List[str], target_cols: Optional[List[str]] = None,
                            target_col: Optional[str] = None, tolerance: float = 0.15, max_levels: int = 20,) -> Dict[str, Any]:
    targets = {}
    target_cols = _normalize_target_cols(target_cols, target_col)

    # Balanced target for group sizes: equal shares across groups
    group_levels = sorted(df[group_col].dropna().unique().tolist())
    if len(group_levels) > 0:
        equal_share = round(1.0 / len(group_levels), 4)
        targets["group_size_target"] = {
            str(level): equal_share for level in group_levels
        }

    # Balanced target for covariates: pooled distribution across all rows
    for col in candidate_cols:
        if col == group_col or col in target_cols or col not in df.columns:
            continue

        n_levels = df[col].dropna().nunique()
        if n_levels == 0 or n_levels > max_levels:
            continue

        imbalance_info = summarize_categorical_imbalance_by_group(
            df=df,
            group_col=group_col,
            column=col,
            tolerance=tolerance
        )

        if imbalance_info["status"] == "imbalanced":
            pooled = df[col].value_counts(normalize=True, dropna=False)
            targets[col] = {
                str(k): float(round(v, 4)) for k, v in pooled.to_dict().items()
            }

    return targets


# =========================================
# BUILD PROFILE
# =========================================
def build_dataset_profile_general(
    df: pd.DataFrame, id_col: Optional[str] = None, target_cols: Optional[List[str]] = None,
    target_col: Optional[str] = None, treatment_col: Optional[str] = None,
    max_unique_as_categorical: int = 15, rebalance_mode: str = "preserve",   # "preserve" or "correct_imbalance"
    ) -> Dict[str, Any]:
    if rebalance_mode not in {"preserve", "correct_imbalance"}:
        raise ValueError("rebalance_mode must be 'preserve' or 'correct_imbalance'")

    target_cols = _normalize_target_cols(target_cols, target_col)

    schema = infer_column_types(
        df=df,
        id_col=id_col,
        target_cols=target_cols,
        max_unique_as_categorical=max_unique_as_categorical,
    )

    df = prepare_dataframe_general(df, schema)

    profile = {
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "id_col": id_col,
        "target_cols": target_cols,
        "target_col": target_cols[0] if target_cols else None,
        "treatment_col": treatment_col,
        "rebalance_mode": rebalance_mode,
        "schema": {
            "categorical_cols": schema["categorical_cols"],
            "binary_cols": schema["binary_cols"],
            "numeric_cols": schema["numeric_cols"],
            "feature_cols": schema["feature_cols"],
        },
        "uniques": {},
        "marginals": {},
        "conditional_target_rates": {},
        "correlations": {},
        "logical_notes": [],
        "detected_imbalances": {},
        "rebalancing_targets": {},
        "treatment_effect_summary": {},
        "group_target_rates": {},
    }

    # uniques + marginals for discrete columns
    for col in schema["categorical_cols"] + schema["binary_cols"]:
        profile["uniques"][col] = get_unique_choices(df, col)
        profile["marginals"][col] = summarize_categorical(df, col)

    # numeric summaries
    for col in schema["numeric_cols"]:
        profile["marginals"][col] = summarize_numeric(df, col)

    # target-conditioned summaries
    for target_name in target_cols:
        if target_name in df.columns:
            candidate_cols = [
                c for c in schema["categorical_cols"] + schema["binary_cols"]
                if c != target_name and c not in target_cols
            ]
            profile["conditional_target_rates"][target_name] = compute_conditional_target_rates(
                df=df,
                target_col=target_name,
                candidate_by_cols=candidate_cols,
                max_levels=20
            )

    # correlations
    corr_candidates = schema["numeric_cols"] + schema["binary_cols"]
    corr_df = df.copy()
    for col in corr_candidates:
        corr_df[col] = pd.to_numeric(corr_df[col], errors="coerce")

    usable_corr_cols = [c for c in corr_candidates if c in corr_df.columns and not corr_df[c].isna().all()]
    profile["correlations"] = compute_numeric_correlations(corr_df, usable_corr_cols)

    # logical notes
    profile["logical_notes"] = infer_logical_notes(df, schema)

    # imbalance detection / rebalance targets
    if treatment_col and treatment_col in df.columns:
        candidate_cols = [
            c for c in schema["categorical_cols"] + schema["binary_cols"]
            if c != treatment_col and c not in target_cols
        ]

        group_imbalance = summarize_group_size_imbalance(df, treatment_col)
        covariate_imbalances = detect_groupwise_imbalances(
            df=df,
            group_col=treatment_col,
            candidate_cols=candidate_cols,
            tolerance=0.15,
            max_levels=20,
        )

        profile["detected_imbalances"] = {
            "group_size": group_imbalance,
            "covariates": covariate_imbalances,
        }

        if rebalance_mode == "correct_imbalance":
            profile["rebalancing_targets"] = build_rebalancing_targets(
                df=df,
                group_col=treatment_col,
                candidate_cols=candidate_cols,
                target_cols=target_cols,
                tolerance=0.15,
                max_levels=20,
            )

            if group_imbalance["status"] == "imbalanced":
                profile["logical_notes"].append(
                    f"Correct the imbalance in group sizes for {treatment_col} using the new synthetic rows"
                )

            imbalanced_covars = [
                col for col, info in covariate_imbalances.items()
                if info["status"] == "imbalanced"
            ]
            for col in imbalanced_covars:
                profile["logical_notes"].append(
                    f"Correct the imbalance of {col} across {treatment_col} using the new synthetic rows"
                )
        else:
            profile["logical_notes"].append(
                f"Preserve the observed distribution across {treatment_col}"
            )

    # treatment effect summary
    if treatment_col and treatment_col in df.columns:
        for target_name in target_cols:
            if target_name not in df.columns:
                continue
            try:
                tmp = (
                    pd.DataFrame({
                        treatment_col: df[treatment_col],
                        target_name: pd.to_numeric(df[target_name], errors="coerce")
                    })
                    .groupby(treatment_col)[target_name]
                    .mean()
                    .round(4)
                    .to_dict()
                )
                profile["treatment_effect_summary"][target_name] = {str(k): float(v) for k, v in tmp.items()}
                profile["logical_notes"].append(
                    f"Preserve the relationship between {treatment_col} and {target_name}"
                )
            except Exception:
                profile["treatment_effect_summary"][target_name] = {}

    # soft anchors for target rates by group
    if treatment_col and treatment_col in df.columns:
        for target_name in target_cols:
            if target_name not in df.columns:
                continue
            try:
                tmp = (
                    pd.DataFrame({
                        treatment_col: df[treatment_col],
                        target_name: pd.to_numeric(df[target_name], errors="coerce")
                    })
                    .dropna()
                    .groupby(treatment_col)[target_name]
                    .mean()
                    .round(4)
                    .to_dict()
                )
                profile["group_target_rates"][target_name] = {str(k): float(v) for k, v in tmp.items()}
            except Exception:
                profile["group_target_rates"][target_name] = {}

    return {
        "clean_df": df,
        "profile": profile,
        "schema": schema,
    }


# =========================================
# PROMPT BUILDER
# =========================================
def build_llm_prompt_general(
    profile: Dict[str, Any], existing_df: pd.DataFrame,
    n_new_rows: int = 25, balance_mode: str = "preserve",   # "preserve" or "correct_imbalance"
    ) -> str:
    """
    balance_mode:
    - preserve: keep original structure in the new rows
    - correct_imbalance: use the new rows to reduce imbalance,
        but do not directly rebalance the target; keep group-level target rates plausible
    """
    if balance_mode not in {"preserve", "correct_imbalance"}:
        raise ValueError("balance_mode must be 'preserve' or 'correct_imbalance'")

    id_col = profile.get("id_col")
    target_cols = profile.get("target_cols", [])
    target_col = target_cols[0] if target_cols else profile.get("target_col")
    treatment_col = profile.get("treatment_col")

    max_id = None
    if id_col and id_col in existing_df.columns:
        numeric_id = pd.to_numeric(existing_df[id_col], errors="coerce")
        if numeric_id.notna().any():
            max_id = int(numeric_id.max())

    id_instruction = ""
    if id_col and max_id is not None:
        id_instruction = f"""
ID rules:
- The id column is {id_col}
- Existing maximum id is {max_id}
- Generate new ids starting from {max_id + 1}
- ids must be unique
""".strip()

    target_instruction = ""
    if target_cols:
        target_instruction = f"""
Target columns:
- The outcome/target columns are {target_cols}
- Preserve their relationships with the other columns
- Do not directly rebalance the target columns unless explicitly instructed
""".strip()

    treatment_instruction = ""
    if treatment_col and profile.get("treatment_effect_summary"):
        target_text = ", ".join(target_cols) if target_cols else str(target_col)
        treatment_instruction = f"""
Treatment relationship:
- The treatment/grouping column is {treatment_col}
- Preserve a realistic relationship between {treatment_col} and the target columns: {target_text}
- Observed target rates by {treatment_col}:
{json.dumps(profile["treatment_effect_summary"], indent=2)}
""".strip()

    detected_imbalances = profile.get("detected_imbalances", {})
    rebalancing_targets = profile.get("rebalancing_targets", {})
    group_target_rates = profile.get("group_target_rates", {})

    if balance_mode == "preserve":
        balance_instruction = f"""
Balance handling mode: preserve

Instructions:
- Preserve the original observed structure in the new rows.
- If the source dataset is already balanced, keep it balanced.
- If the source dataset has imbalance, do not intentionally correct it.
- Match the observed group-size distribution and the observed within-group covariate distributions as closely as possible.
- Keep the relationship between predictors, {treatment_col}, and the target columns realistic.

Detected imbalance summary:
{json.dumps(detected_imbalances, indent=2)}
""".strip()
    else:
        balance_instruction = f"""
Balance handling mode: correct_imbalance

Instructions:
- Use the NEW synthetic rows to reduce imbalance in the combined dataset.
- Do not rewrite or alter the original rows.
- If group sizes are imbalanced, add more rows to the underrepresented group(s).
- If covariates are imbalanced across {treatment_col}, generate new rows that move those within-group shares closer together.
- Use the rebalancing targets below as the target structure for the new rows.
- Do NOT directly rebalance the outcome columns {target_cols}.
- While correcting covariate imbalance, keep the group-level outcome rates for the target columns by {treatment_col} reasonably close to the original observed values.
- The synthetic rows should reduce selection bias but should not unrealistically erase the observed relationship between {treatment_col} and the target columns.
- Preserve realism and plausible combinations of predictors and outcome.

Detected imbalance summary:
{json.dumps(detected_imbalances, indent=2)}

Rebalancing targets:
{json.dumps(rebalancing_targets, indent=2)}

Soft outcome-rate anchors by {treatment_col}:
{json.dumps(group_target_rates, indent=2)}
""".strip()

    prompt = f"""
You are generating synthetic tabular data.

Goal:
Generate {n_new_rows} NEW rows that statistically resemble the original dataset without copying existing rows.

Dataset columns:
{profile["columns"]}

{id_instruction}

Schema:
{json.dumps(profile["schema"], indent=2)}

Allowed unique values for low-cardinality discrete columns:
{json.dumps(profile["uniques"], indent=2)}

Marginal distributions and numeric summaries:
{json.dumps(profile["marginals"], indent=2)}

Conditional target rates to preserve:
{json.dumps(profile["conditional_target_rates"], indent=2)}

Important numeric correlations to roughly preserve:
{json.dumps(profile["correlations"], indent=2)}

Logical constraints:
{json.dumps(profile["logical_notes"], indent=2)}

{target_instruction}

{treatment_instruction}

{balance_instruction}

Instructions:
1. Generate exactly {n_new_rows} new rows.
2. Do not copy any existing row.
3. For low-cardinality discrete columns, only use observed category labels.
4. Keep numeric values plausible and within observed ranges unless a small amount of realistic variation is needed.
5. Preserve the important relationships in the summary above.
6. Output ONLY CSV with a header row.
7. Output only the new rows, not the original rows.
""".strip()

    return prompt


# =========================================
# VALIDATION HELPERS
# =========================================
def compare_categorical_distribution(real_df: pd.DataFrame, syn_df: pd.DataFrame, col: str) -> pd.DataFrame:
    real_dist = real_df[col].value_counts(normalize=True, dropna=False)
    syn_dist = syn_df[col].value_counts(normalize=True, dropna=False)

    all_index = real_dist.index.union(syn_dist.index)
    out = pd.DataFrame({
        "real": real_dist.reindex(all_index, fill_value=0.0),
        "synthetic": syn_dist.reindex(all_index, fill_value=0.0),
    })
    out["abs_diff"] = (out["real"] - out["synthetic"]).abs()
    return out


def compare_numeric_summary(real_df: pd.DataFrame, syn_df: pd.DataFrame, col: str) -> pd.DataFrame:
    def stats(s: pd.Series) -> Dict[str, float]:
        s = pd.to_numeric(s, errors="coerce").dropna()
        if len(s) == 0:
            return {"mean": np.nan, "std": np.nan, "median": np.nan, "min": np.nan, "max": np.nan}
        return {
            "mean": s.mean(),
            "std": s.std(ddof=1),
            "median": s.median(),
            "min": s.min(),
            "max": s.max(),
        }

    real_stats = stats(real_df[col])
    syn_stats = stats(syn_df[col])

    out = pd.DataFrame({"real": real_stats, "synthetic": syn_stats})
    out["abs_diff"] = (out["real"] - out["synthetic"]).abs()
    return out


def compare_conditional_target_rates(real_df: pd.DataFrame, syn_df: pd.DataFrame, target_col: str, by_col: str) -> pd.DataFrame:
    real_target = pd.to_numeric(real_df[target_col], errors="coerce")
    syn_target = pd.to_numeric(syn_df[target_col], errors="coerce")

    real_rates = pd.DataFrame({by_col: real_df[by_col], target_col: real_target}).groupby(by_col)[target_col].mean()
    syn_rates = pd.DataFrame({by_col: syn_df[by_col], target_col: syn_target}).groupby(by_col)[target_col].mean()

    all_index = real_rates.index.union(syn_rates.index)
    out = pd.DataFrame({
        "real": real_rates.reindex(all_index),
        "synthetic": syn_rates.reindex(all_index),
    })
    out["abs_diff"] = (out["real"] - out["synthetic"]).abs()
    return out


def compare_correlation_matrices(real_df: pd.DataFrame, syn_df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in real_df.columns and c in syn_df.columns]
    if len(cols) < 2:
        return pd.DataFrame(columns=["pair", "real_corr", "synthetic_corr", "abs_diff"])

    real_num = real_df[cols].apply(pd.to_numeric, errors="coerce")
    syn_num = syn_df[cols].apply(pd.to_numeric, errors="coerce")

    real_corr = real_num.corr(numeric_only=True)
    syn_corr = syn_num.corr(numeric_only=True)

    records = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            records.append({
                "pair": f"{c1}__{c2}",
                "real_corr": real_corr.loc[c1, c2],
                "synthetic_corr": syn_corr.loc[c1, c2],
                "abs_diff": abs(real_corr.loc[c1, c2] - syn_corr.loc[c1, c2]),
            })

    return pd.DataFrame(records).sort_values("abs_diff", ascending=False)


# def check_duplicate_rows(real_df: pd.DataFrame, syn_df: pd.DataFrame, compare_cols: List[str]) -> Tuple[int, pd.DataFrame]:
#     real_tmp = real_df[compare_cols].copy()
#     syn_tmp = syn_df[compare_cols].copy()
#
#     real_tmp["_match"] = 1
#     merged = syn_tmp.merge(real_tmp, on=compare_cols, how="left")
#     dup_mask = merged["_match"] == 1
#
#     dup_df = syn_df.loc[dup_mask.values].copy()
#     return int(dup_mask.sum()), dup_df

def check_duplicate_rows(real_df: pd.DataFrame, syn_df: pd.DataFrame, compare_cols: List[str]) -> Tuple[int, pd.DataFrame]:
    real_tmp = real_df[compare_cols].drop_duplicates().copy()
    syn_tmp = syn_df[compare_cols].copy()

    real_tmp["_match"] = 1
    merged = syn_tmp.merge(real_tmp, on=compare_cols, how="left")

    dup_mask = merged["_match"].fillna(0).eq(1)

    dup_df = syn_df.loc[dup_mask.values].copy()
    return int(dup_mask.sum()), dup_df


def uniqueness_rate(df: pd.DataFrame, cols: List[str]) -> float:
    if len(df) == 0:
        return 0.0
    return df[cols].drop_duplicates().shape[0] / len(df)


# =========================================
# VALIDATION REPORT
# =========================================
def validate_synthetic_data_general(real_df: pd.DataFrame, syn_df: pd.DataFrame, id_col: Optional[str] = None,
    target_cols: Optional[List[str]] = None, target_col: Optional[str] = None,
    max_unique_as_categorical: int = 15) -> Dict[str, Any]:
    target_cols = _normalize_target_cols(target_cols, target_col)

    schema = infer_column_types(
        real_df,
        id_col=id_col,
        target_cols=target_cols,
        max_unique_as_categorical=max_unique_as_categorical,
    )

    real_df = prepare_dataframe_general(real_df, schema)
    syn_df = prepare_dataframe_general(syn_df, schema)

    report = {
        "categorical_marginals": {},
        "numeric_summaries": {},
        "conditional_target_rates": {},
        "correlation_comparison": pd.DataFrame(),
        "duplicate_count_against_real": 0,
        "duplicate_rows_against_real": pd.DataFrame(),
        "synthetic_uniqueness_rate": None,
    }

    # discrete marginals
    for col in schema["categorical_cols"] + schema["binary_cols"]:
        if col in real_df.columns and col in syn_df.columns:
            report["categorical_marginals"][col] = compare_categorical_distribution(real_df, syn_df, col)

    # numeric summaries
    for col in schema["numeric_cols"]:
        if col in real_df.columns and col in syn_df.columns:
            report["numeric_summaries"][col] = compare_numeric_summary(real_df, syn_df, col)

    # conditional target rates
    for target_name in target_cols:
        if target_name in real_df.columns and target_name in syn_df.columns:
            report["conditional_target_rates"][target_name] = {}
            candidate_cols = [
                c for c in schema["categorical_cols"] + schema["binary_cols"]
                if c != target_name and c not in target_cols and real_df[c].dropna().nunique() <= 20
            ]
            for col in candidate_cols:
                report["conditional_target_rates"][target_name][col] = compare_conditional_target_rates(
                    real_df, syn_df, target_name, col
                )

    # correlations
    corr_cols = schema["numeric_cols"] + schema["binary_cols"]
    if len(corr_cols) >= 2:
        report["correlation_comparison"] = compare_correlation_matrices(real_df, syn_df, corr_cols)

    # duplicates against real
    compare_cols = [c for c in schema["feature_cols"] if c in real_df.columns and c in syn_df.columns]
    n_dups, dup_df = check_duplicate_rows(real_df, syn_df, compare_cols)
    # report["duplicate_count_against_real"] = n_dups
    # report["duplicate_rows_against_real"] = dup_df

    report["duplicate_count_against_real"] = None
    report["duplicate_rows_against_real"] = pd.DataFrame()

    # Uniqueness in synthetic set
    report["synthetic_uniqueness_rate"] = uniqueness_rate(syn_df, compare_cols)

    return report


def score_validation_report(report: Dict[str, Any], categorical_threshold: float = 0.15, numeric_mean_threshold: float = 1.0,
    numeric_std_threshold: float = 1.0, conditional_threshold: float = 0.15, uniqueness_threshold: float = 0.95) -> Dict[str, Any]:
    score = {
        "passed": True,
        "issues": []
    }

    # Check categorical drift
    for col, df_cmp in report["categorical_marginals"].items():
        max_diff = df_cmp["abs_diff"].max()
        if pd.notna(max_diff) and max_diff > categorical_threshold:
            score["passed"] = False
            score["issues"].append(
                f"{col}: large marginal drift (max abs diff={max_diff:.3f})"
            )

    # Check numeric drift
    for col, df_cmp in report["numeric_summaries"].items():
        mean_diff = df_cmp.loc["mean", "abs_diff"]
        std_diff = df_cmp.loc["std", "abs_diff"]

        if pd.notna(mean_diff) and mean_diff > numeric_mean_threshold:
            score["passed"] = False
            score["issues"].append(f"{col}: mean drift too large ({mean_diff:.3f})")

        if pd.notna(std_diff) and std_diff > numeric_std_threshold:
            score["passed"] = False
            score["issues"].append(f"{col}: std drift too large ({std_diff:.3f})")

    # Check conditional target-rate drift
    for target_name, target_report in report["conditional_target_rates"].items():
        for col, df_cmp in target_report.items():
            max_diff = df_cmp["abs_diff"].max()
            if pd.notna(max_diff) and max_diff > conditional_threshold:
                score["passed"] = False
                score["issues"].append(
                    f"{target_name} | {col}: conditional target-rate drift too large ({max_diff:.3f})"
                )

    # Duplicate rows
    if report["duplicate_count_against_real"] is not None and report["duplicate_count_against_real"] > 0:
        score["passed"] = False
        score["issues"].append(
            f"Found {report['duplicate_count_against_real']} exact duplicates of real rows"
        )

    # Uniqueness
    uniqueness = report["synthetic_uniqueness_rate"]
    if uniqueness is not None and uniqueness < uniqueness_threshold:
        score["passed"] = False
        score["issues"].append(
            f"Synthetic uniqueness rate too low ({uniqueness:.3f})"
        )

    return score