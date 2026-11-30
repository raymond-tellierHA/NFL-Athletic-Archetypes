# ============================================================
# Section 8: Career Success Analysis
# ============================================================
# Evaluate associations between finalized athletic archetypes
# and professional career outcomes.
#
# Career outcomes are introduced only after the athletic
# clustering and archetype interpretation stages.
# ============================================================


# ============================================================
# 8.1 - Initialization and Finalized Archetype Retrieval
# ============================================================

import time

from itertools import combinations

from scipy.stats import (
    kruskal,
    mannwhitneyu,
    fisher_exact,
    chi2_contingency,
    rankdata
)

from statsmodels.stats.multitest import multipletests

import statsmodels.formula.api as smf


section8_start_time = time.perf_counter()

section8_results = {}

CS_RANDOM_SEED = 42

CS_ALPHA = 0.05

CS_CONFIDENCE_LEVEL = 0.95

CS_BOOTSTRAP_REPEATS = 2000

CS_MIN_OBSERVATIONS = 5

CS_MIN_REGRESSION_PLAYERS = 20

CS_MIN_BINARY_EVENTS = 5

cs_rng = np.random.default_rng(CS_RANDOM_SEED)

cs_parameters = {
    "random_seed": CS_RANDOM_SEED,
    "alpha": CS_ALPHA,
    "confidence_level": CS_CONFIDENCE_LEVEL,
    "bootstrap_repetitions": CS_BOOTSTRAP_REPEATS,
    "minimum_observations": CS_MIN_OBSERVATIONS,
    "minimum_regression_players": CS_MIN_REGRESSION_PLAYERS,
    "minimum_binary_events": CS_MIN_BINARY_EVENTS,
    "multiple_testing_correction": "Benjamini-Hochberg",
    "primary_outcome": "position_snaps",
    "primary_regression_transformation": "log1p",
    "primary_exposure_adjustment": "Draft-year fixed effects"
}

assert section7_results["interpretation_complete"]

assert section7_results["final_validation_passed"]

assert not section7_results["career_outcomes_used"]

cs_archetype_catalog = (
    section7_results["final_archetype_catalog"]
    .copy(deep=True)
)

cs_assignments = (
    section7_results["named_assignments"]
    .copy(deep=True)
)

cs_career = career_success_clean.copy(deep=True)

cs_original_catalog = cs_archetype_catalog.copy(deep=True)

cs_original_assignments = cs_assignments.copy(deep=True)

cs_original_features = (
    combined_player_features.copy(deep=True)
)

cs_experiments = {
    "A": "Traditional",
    "B2": "Mean-Centered Tracking",
    "C2": "Combined"
}

cs_positions = sorted(
    cs_assignments["Position"].unique()
)

cs_primary_outcome = "position_snaps"

cs_secondary_outcomes = [
    "career_games_active",
    "career_games_started",
    "total_career_snaps",
    "career_special_teams_snaps"
]

cs_supplementary_outcomes = [
    "starts_per_active_game",
    "position_snaps_per_active_game",
    "total_snaps_per_active_game"
]

cs_binary_outcomes = [
    "professional_participation",
    "starting_experience"
]

cs_recognition_outcomes = [
    "ap_all_pro_1st_team",
    "ap_all_pro_2nd_team",
    "pro_bowl_original_ballot",
    "any_professional_recognition"
]

cs_continuous_outcomes = (
    [cs_primary_outcome]
    + cs_secondary_outcomes
    + cs_supplementary_outcomes
)

cs_all_outcomes = (
    cs_continuous_outcomes
    + cs_binary_outcomes
    + cs_recognition_outcomes
)

print("SECTION 8: CAREER SUCCESS ANALYSIS")
print("=" * 70)

display(
    pd.DataFrame(
        list(cs_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 8.2 - Career Success Dataset Validation
# ============================================================

cs_required_columns = [
    "nfl_id",
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps",
    "career_games_active",
    "career_games_started",
    "ap_all_pro_1st_team",
    "ap_all_pro_2nd_team",
    "pro_bowl_original_ballot"
]

assert set(cs_required_columns).issubset(
    cs_career.columns
)

assert cs_career["nfl_id"].is_unique

assert cs_career["nfl_id"].notna().all()

cs_career_validation_records = []

for column in cs_required_columns[1:]:

    values = cs_career[column]

    cs_career_validation_records.append({
        "Outcome": column,
        "Players": len(values),
        "Missing": values.isna().sum(),
        "Negative": (values < 0).sum(),
        "Zero Values": (values == 0).sum(),
        "Zero Percentage": (
            (values == 0).mean() * 100
        ),
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Unique Values": values.nunique()
    })

    assert not (values < 0).any()

    assert np.isfinite(
        values.dropna()
    ).all()

cs_career_validation = pd.DataFrame(
    cs_career_validation_records
)

assert not (
    cs_career["career_games_started"]
    > cs_career["career_games_active"]
).any()

cs_analytical_ids = set(
    cs_assignments["nfl_id"]
)

cs_missing_career_ids = (
    cs_analytical_ids
    - set(cs_career["nfl_id"])
)

assert len(cs_missing_career_ids) == 0

cs_player_metadata = (
    combined_player_features[
        [
            "nfl_id",
            "display_name",
            "combine_position",
            "nfl_position",
            "draft_year"
        ]
    ]
    .copy()
)

assert cs_player_metadata["nfl_id"].is_unique

cs_player_data = (
    cs_player_metadata.merge(
        cs_career[cs_required_columns],
        on="nfl_id",
        how="inner",
        validate="one_to_one"
    )
)

cs_player_data = (
    cs_player_data[
        cs_player_data["nfl_id"].isin(
            cs_analytical_ids
        )
    ]
    .copy()
    .reset_index(drop=True)
)

assert len(cs_player_data) == 479

cs_player_data["draft_year"] = (
    cs_player_data["draft_year"].astype(int)
)

# Draft selection information is retained only for
# supplementary association analyses.

cs_draft_information = (
    players_clean[
        [
            "nfl_id",
            "draft_overall_pick"
        ]
    ]
    .copy()
    if "draft_overall_pick" in players_clean.columns
    else None
)

if cs_draft_information is None:

    if "draft_overall_pick" in (
        combine_results_clean.columns
    ):

        cs_draft_information = (
            combine_results_clean[
                [
                    "nfl_id",
                    "draft_overall_pick"
                ]
            ]
            .copy()
        )

if cs_draft_information is not None:

    assert cs_draft_information["nfl_id"].is_unique

    cs_player_data = cs_player_data.merge(
        cs_draft_information,
        on="nfl_id",
        how="left",
        validate="one_to_one"
    )

# No verified observation cutoff is assumed.

CS_CAREER_EXPOSURE_VERIFIED = False

print("\nCAREER DATA VALIDATION")
print("=" * 70)

display(
    cs_career_validation.round(4)
)

print(
    f"Career records available: {len(cs_career)}"
)

print(
    f"Analytical career records: {len(cs_player_data)}"
)

print(
    f"Missing analytical player records: "
    f"{len(cs_missing_career_ids)}"
)

print(
    "Verified career observation periods:",
    CS_CAREER_EXPOSURE_VERIFIED
)


# ============================================================
# 8.3 - Career Success Metric Engineering
# ============================================================

cs_defensive_positions = ["DB", "DL"]

cs_offensive_positions = ["OL", "TE", "WR"]

assert set(
    cs_player_data["combine_position"]
).issubset(
    set(
        cs_defensive_positions
        + cs_offensive_positions
    )
)

# Position-specific playing time.

cs_player_data["position_snaps"] = np.where(
    cs_player_data["combine_position"].isin(
        cs_defensive_positions
    ),
    cs_player_data["career_defensive_snaps"],
    cs_player_data["career_offensive_snaps"]
)

# Total professional utilization.

cs_snap_columns = [
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps"
]

cs_player_data["total_career_snaps"] = (
    cs_player_data[cs_snap_columns]
    .sum(axis=1, min_count=3)
)

# Per-game outcomes are undefined for inactive players.

cs_active_game_denominator = (
    cs_player_data["career_games_active"]
    .where(
        cs_player_data["career_games_active"] > 0
    )
)

cs_player_data["starts_per_active_game"] = (
    cs_player_data["career_games_started"]
    / cs_active_game_denominator
)

cs_player_data["position_snaps_per_active_game"] = (
    cs_player_data["position_snaps"]
    / cs_active_game_denominator
)

cs_player_data["total_snaps_per_active_game"] = (
    cs_player_data["total_career_snaps"]
    / cs_active_game_denominator
)

# Binary career outcomes preserve missing information.

cs_player_data["professional_participation"] = (
    (cs_player_data["career_games_active"] > 0)
    .astype(float)
    .where(
        cs_player_data["career_games_active"].notna()
    )
)

cs_player_data["starting_experience"] = (
    (cs_player_data["career_games_started"] > 0)
    .astype(float)
    .where(
        cs_player_data["career_games_started"].notna()
    )
)

cs_award_columns = [
    "ap_all_pro_1st_team",
    "ap_all_pro_2nd_team",
    "pro_bowl_original_ballot"
]

cs_award_total = (
    cs_player_data[cs_award_columns]
    .sum(axis=1, min_count=3)
)

cs_player_data["any_professional_recognition"] = (
    (cs_award_total > 0)
    .astype(float)
    .where(cs_award_total.notna())
)

cs_outcome_definitions = pd.DataFrame([
    {
        "Outcome": outcome,
        "Classification": (
            "Primary"
            if outcome == cs_primary_outcome
            else "Secondary"
            if outcome in cs_secondary_outcomes
            else "Exploratory"
            if outcome in cs_recognition_outcomes
            else "Supplementary"
        )
    }
    for outcome in cs_all_outcomes
])

cs_outcome_availability = pd.DataFrame([
    {
        "Outcome": outcome,
        "Observed": cs_player_data[outcome].notna().sum(),
        "Missing": cs_player_data[outcome].isna().sum(),
        "Zero Values": (
            cs_player_data[outcome] == 0
        ).sum(),
        "Mean": cs_player_data[outcome].mean(),
        "Median": cs_player_data[outcome].median(),
        "Maximum": cs_player_data[outcome].max()
    }
    for outcome in cs_all_outcomes
])

print("\nENGINEERED CAREER OUTCOMES")
print("=" * 70)

display(cs_outcome_definitions)

display(
    cs_outcome_availability.round(4)
)

print("\nCareer Participation by Position:")

display(
    cs_player_data.groupby("combine_position").agg(
        Players=("nfl_id", "count"),
        Participation_Rate=(
            "professional_participation",
            "mean"
        ),
        Starting_Rate=(
            "starting_experience",
            "mean"
        ),
        Mean_Position_Snaps=(
            "position_snaps",
            "mean"
        ),
        Median_Position_Snaps=(
            "position_snaps",
            "median"
        )
    ).round(4)
)


# ============================================================
# 8.4 - Career Exposure and Draft-Year Adjustment
# ============================================================

def calculate_career_zscore(values):

    observed = values.dropna()

    result = pd.Series(
        np.nan,
        index=values.index,
        dtype=float
    )

    if len(observed) < 2:

        return result

    standard_deviation = observed.std(ddof=0)

    if standard_deviation <= 1e-12:

        result.loc[observed.index] = 0.0

    else:

        result.loc[observed.index] = (
            (observed - observed.mean())
            / standard_deviation
        )

    return result


def calculate_career_percentile(values):

    observed = values.dropna()

    result = pd.Series(
        np.nan,
        index=values.index,
        dtype=float
    )

    if len(observed) < 2:

        return result

    # Midrank percentiles account for tied observations.

    result.loc[observed.index] = (
        (rankdata(observed, method="average") - 0.5)
        / len(observed) * 100
    )

    return result


cs_adjustment_groups = [
    "combine_position",
    "draft_year"
]

cs_adjustment_records = []

for outcome in cs_continuous_outcomes:

    cs_player_data[f"{outcome}_year_z"] = (
        cs_player_data.groupby(
            cs_adjustment_groups
        )[outcome]
        .transform(calculate_career_zscore)
    )

    cs_player_data[f"{outcome}_year_percentile"] = (
        cs_player_data.groupby(
            cs_adjustment_groups
        )[outcome]
        .transform(calculate_career_percentile)
    )

    for (position, year), group in (
        cs_player_data.groupby(cs_adjustment_groups)
    ):

        values = group[outcome].dropna()

        cs_adjustment_records.append({
            "Position": position,
            "Draft Year": year,
            "Outcome": outcome,
            "Players": len(group),
            "Observed": len(values),
            "Raw Mean": values.mean(),
            "Raw Median": values.median(),
            "Raw Standard Deviation": values.std(ddof=0),
            "Zero Variance": (
                len(values) > 0
                and values.std(ddof=0) <= 1e-12
            ),
            "Adjusted Mean Z": (
                group[f"{outcome}_year_z"].mean()
            ),
            "Adjusted Mean Percentile": (
                group[
                    f"{outcome}_year_percentile"
                ].mean()
            )
        })

cs_exposure_summary = pd.DataFrame(
    cs_adjustment_records
)

cs_draft_year_summary = (
    cs_player_data.groupby(
        ["combine_position", "draft_year"]
    )
    .agg(
        Players=("nfl_id", "count"),
        Mean_Position_Snaps=("position_snaps", "mean"),
        Median_Position_Snaps=("position_snaps", "median"),
        Mean_Active_Games=("career_games_active", "mean"),
        Mean_Games_Started=("career_games_started", "mean"),
        Participation_Rate=(
            "professional_participation",
            "mean"
        )
    )
    .reset_index()
)

print("\nDRAFT-YEAR CAREER EXPOSURE")
print("=" * 70)

display(
    cs_draft_year_summary.round(4)
)

print("\nPrimary Outcome Adjustment:")

display(
    cs_exposure_summary[
        cs_exposure_summary["Outcome"]
        == cs_primary_outcome
    ].round(4)
)

print(
    "\nPer-season outcomes were not calculated because "
    "the observation periods have not been verified."
)


# ============================================================
# 8.5 - Archetype and Career Outcome Integration
# ============================================================

cs_assignment_columns = [
    "nfl_id",
    "Position",
    "Experiment",
    "Cluster",
    "Archetype ID",
    "Archetype Name",
    "Interpretation Status",
    "Evidence Status",
    "Interpretation Limitations"
]

cs_integrated = (
    cs_assignments[cs_assignment_columns]
    .merge(
        cs_player_data,
        on="nfl_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )
)

assert (
    cs_integrated["_merge"] == "both"
).all()

cs_integrated = cs_integrated.drop(
    columns="_merge"
)

assert (
    cs_integrated["Position"]
    == cs_integrated["combine_position"]
).all()

cs_reliability_columns = [
    "Archetype ID",
    "Silhouette",
    "Initialization ARI",
    "Subsample ARI",
    "Draft-Year Cramers V",
    "Review Flag Count",
    "Review Flags"
]

cs_integrated = cs_integrated.merge(
    cs_archetype_catalog[cs_reliability_columns],
    on="Archetype ID",
    how="left",
    validate="many_to_one"
)

assert len(cs_integrated) == 1437

assert not cs_integrated.duplicated(
    subset=["nfl_id", "Experiment"]
).any()

for outcome in cs_all_outcomes:

    assert (
        cs_integrated.groupby("nfl_id")[outcome]
        .nunique(dropna=False)
        <= 1
    ).all()

for position in cs_positions:

    position_data = cs_integrated[
        cs_integrated["Position"] == position
    ]

    experiment_samples = [
        set(
            position_data[
                position_data["Experiment"] == experiment
            ]["nfl_id"]
        )
        for experiment in cs_experiments
    ]

    assert all(
        sample == experiment_samples[0]
        for sample in experiment_samples
    )

print("\nINTEGRATED ARCHETYPE AND CAREER DATA")
print("=" * 70)

print(
    f"Unique players: "
    f"{cs_integrated['nfl_id'].nunique()}"
)

print(
    f"Player assignments: {len(cs_integrated)}"
)

print(
    f"Archetypes: "
    f"{cs_integrated['Archetype ID'].nunique()}"
)

display(
    cs_integrated[
        [
            "display_name",
            "Position",
            "Experiment",
            "Archetype Name",
            "draft_year",
            "position_snaps",
            "position_snaps_year_z",
            "career_games_active",
            "career_games_started"
        ]
    ].head(15)
)


# ============================================================
# 8.6 - Descriptive Career Success Analysis
# ============================================================

cs_descriptive_records = []

cs_adjusted_outcomes = [
    f"{outcome}_{suffix}"
    for outcome in cs_continuous_outcomes
    for suffix in ["year_z", "year_percentile"]
]

cs_profile_outcomes = (
    cs_all_outcomes + cs_adjusted_outcomes
)

for archetype_id, group in (
    cs_integrated.groupby("Archetype ID")
):

    first = group.iloc[0]

    for outcome in cs_profile_outcomes:

        values = group[outcome].dropna()

        cs_descriptive_records.append({
            "Archetype ID": archetype_id,
            "Archetype Name": first["Archetype Name"],
            "Position": first["Position"],
            "Experiment": first["Experiment"],
            "Cluster": first["Cluster"],
            "Outcome": outcome,
            "Players": len(group),
            "Observed": len(values),
            "Missing": len(group) - len(values),
            "Mean": values.mean(),
            "Median": values.median(),
            "Standard Deviation": values.std(ddof=1),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Q1": values.quantile(0.25),
            "Q3": values.quantile(0.75),
            "IQR": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),
            "Zero Percentage": (
                (values == 0).mean() * 100
                if len(values) > 0
                else np.nan
            ),
            "Review Flags": first["Review Flags"]
        })

cs_descriptive_summary = pd.DataFrame(
    cs_descriptive_records
)

cs_archetype_career_summary = (
    cs_integrated.groupby(
        [
            "Position",
            "Experiment",
            "Archetype ID",
            "Archetype Name"
        ]
    )
    .agg(
        Players=("nfl_id", "count"),
        Mean_Position_Snaps=("position_snaps", "mean"),
        Median_Position_Snaps=("position_snaps", "median"),
        Mean_Adjusted_Snaps=(
            "position_snaps_year_z",
            "mean"
        ),
        Mean_Snaps_Percentile=(
            "position_snaps_year_percentile",
            "mean"
        ),
        Mean_Active_Games=("career_games_active", "mean"),
        Mean_Games_Started=("career_games_started", "mean"),
        Mean_Total_Snaps=("total_career_snaps", "mean"),
        Participation_Rate=(
            "professional_participation",
            "mean"
        ),
        Starting_Rate=(
            "starting_experience",
            "mean"
        ),
        Recognition_Rate=(
            "any_professional_recognition",
            "mean"
        ),
        Mean_Snaps_Per_Active_Game=(
            "position_snaps_per_active_game",
            "mean"
        )
    )
    .reset_index()
)

cs_archetype_year_summary = (
    cs_integrated.groupby(
        [
            "Position",
            "Experiment",
            "Archetype ID",
            "draft_year"
        ]
    )
    .agg(
        Players=("nfl_id", "count"),
        Mean_Position_Snaps=("position_snaps", "mean"),
        Median_Position_Snaps=("position_snaps", "median"),
        Mean_Adjusted_Snaps=(
            "position_snaps_year_z",
            "mean"
        ),
        Mean_Games_Started=("career_games_started", "mean"),
        Participation_Rate=(
            "professional_participation",
            "mean"
        )
    )
    .reset_index()
)

print("\nARCHETYPE CAREER SUCCESS PROFILES")
print("=" * 70)

for position in cs_positions:

    print(f"\nPOSITION: {position}")

    display(
        cs_archetype_career_summary[
            cs_archetype_career_summary["Position"]
            == position
        ].round(4)
    )


# ============================================================
# 8.7 - Statistical Significance Testing
# ============================================================

def apply_career_fdr(
    data,
    family_columns,
    p_column="P-Value"
):

    result = data.copy()

    result["Adjusted P-Value"] = np.nan

    result["Significant"] = False

    if result.empty:

        return result

    for _, group in result.groupby(
        family_columns,
        dropna=False
    ):

        valid = group.index[
            group[p_column].notna()
        ]

        if len(valid) == 0:

            continue

        rejected, adjusted, _, _ = multipletests(
            result.loc[valid, p_column],
            alpha=CS_ALPHA,
            method="fdr_bh"
        )

        result.loc[
            valid,
            "Adjusted P-Value"
        ] = adjusted

        result.loc[
            valid,
            "Significant"
        ] = rejected

    return result


def get_career_outcome_family(outcome):

    base = (
        outcome
        .replace("_year_percentile", "")
        .replace("_year_z", "")
    )

    if base == cs_primary_outcome:

        return "Primary"

    if base in cs_secondary_outcomes:

        return "Secondary"

    if base in cs_recognition_outcomes:

        return "Exploratory"

    return "Supplementary"


def calculate_kruskal_effect(groups, statistic):

    n = sum(len(group) for group in groups)

    k = len(groups)

    if n <= k:

        return np.nan

    # Bias-adjusted rank-based omnibus effect estimate.

    return max(
        0.0,
        (statistic - k + 1) / (n - k)
    )


cs_omnibus_records = []

cs_pairwise_records = []

cs_binary_records = []

# Year-relative ranks are the main nonparametric
# comparison. Raw outcomes are supplementary.

cs_test_outcomes = (
    cs_continuous_outcomes
    + [
        f"{outcome}_year_percentile"
        for outcome in cs_continuous_outcomes
    ]
)

for (position, experiment), model_group in (
    cs_integrated.groupby(["Position", "Experiment"])
):

    archetypes = sorted(
        model_group["Archetype ID"].unique()
    )

    for outcome in cs_test_outcomes:

        groups = [
            model_group.loc[
                model_group["Archetype ID"] == archetype,
                outcome
            ].dropna().to_numpy()
            for archetype in archetypes
        ]

        family = get_career_outcome_family(outcome)

        representation = (
            "Year-Relative Percentile"
            if outcome.endswith("_year_percentile")
            else "Raw"
        )

        valid = (
            len(groups) >= 2
            and min(map(len, groups)) >= CS_MIN_OBSERVATIONS
            and np.unique(
                np.concatenate(groups)
            ).size > 1
        )

        statistic = np.nan

        p_value = np.nan

        effect = np.nan

        if valid:

            statistic, p_value = kruskal(*groups)

            effect = calculate_kruskal_effect(
                groups,
                statistic
            )

        cs_omnibus_records.append({
            "Position": position,
            "Experiment": experiment,
            "Outcome": outcome,
            "Outcome Family": family,
            "Representation": representation,
            "Test": "Kruskal-Wallis",
            "Players": sum(map(len, groups)),
            "Clusters": len(groups),
            "Minimum Group Size": min(map(len, groups)),
            "Statistic": statistic,
            "P-Value": p_value,
            "Rank Effect Size": effect,
            "Test Available": valid
        })

        # Pairwise comparisons are calculated regardless
        # of omnibus significance and corrected separately.

        for i, j in combinations(
            range(len(archetypes)),
            2
        ):

            group_a = groups[i]

            group_b = groups[j]

            pair_valid = (
                min(len(group_a), len(group_b))
                >= CS_MIN_OBSERVATIONS
                and np.unique(
                    np.concatenate([group_a, group_b])
                ).size > 1
            )

            u_statistic = np.nan

            pair_p = np.nan

            cliffs_delta = np.nan

            if pair_valid:

                u_statistic, pair_p = mannwhitneyu(
                    group_a,
                    group_b,
                    alternative="two-sided",
                    method="asymptotic"
                )

                cliffs_delta = (
                    2 * u_statistic
                    / (len(group_a) * len(group_b))
                    - 1
                )

            cs_pairwise_records.append({
                "Position": position,
                "Experiment": experiment,
                "Outcome": outcome,
                "Outcome Family": family,
                "Representation": representation,
                "Archetype A": archetypes[i],
                "Archetype B": archetypes[j],
                "Players A": len(group_a),
                "Players B": len(group_b),
                "Test": "Mann-Whitney U",
                "Statistic": u_statistic,
                "P-Value": pair_p,
                "Cliffs Delta": cliffs_delta,
                "Absolute Cliffs Delta": abs(cliffs_delta),
                "Mean Difference": (
                    np.mean(group_a) - np.mean(group_b)
                    if len(group_a) and len(group_b)
                    else np.nan
                ),
                "Test Available": pair_valid
            })

    # Binary career outcome comparisons.

    for outcome in (
        cs_binary_outcomes
        + ["any_professional_recognition"]
    ):

        for archetype_a, archetype_b in combinations(
            archetypes,
            2
        ):

            a = model_group.loc[
                model_group["Archetype ID"] == archetype_a,
                outcome
            ].dropna()

            b = model_group.loc[
                model_group["Archetype ID"] == archetype_b,
                outcome
            ].dropna()

            table = np.array([
                [
                    int((a == 1).sum()),
                    int((a == 0).sum())
                ],
                [
                    int((b == 1).sum()),
                    int((b == 0).sum())
                ]
            ])

            valid = (
                min(len(a), len(b)) >= CS_MIN_OBSERVATIONS
                and table[:, 0].sum() >= CS_MIN_BINARY_EVENTS
                and table[:, 1].sum() >= CS_MIN_BINARY_EVENTS
            )

            statistic = np.nan

            p_value = np.nan

            test_name = "Unavailable"

            if valid:

                chi2, chi_p, _, expected = (
                    chi2_contingency(
                        table,
                        correction=False
                    )
                )

                if (expected < 5).any():

                    statistic, p_value = fisher_exact(
                        table,
                        alternative="two-sided"
                    )

                    test_name = "Fisher Exact"

                else:

                    statistic = chi2

                    p_value = chi_p

                    test_name = "Chi-Square"

            cs_binary_records.append({
                "Position": position,
                "Experiment": experiment,
                "Outcome": outcome,
                "Outcome Family": (
                    get_career_outcome_family(outcome)
                ),
                "Archetype A": archetype_a,
                "Archetype B": archetype_b,
                "Players A": len(a),
                "Players B": len(b),
                "Rate A": a.mean(),
                "Rate B": b.mean(),
                "Rate Difference PP": (
                    (a.mean() - b.mean()) * 100
                ),
                "Test": test_name,
                "Statistic": statistic,
                "P-Value": p_value,
                "Test Available": valid
            })

cs_omnibus_tests = apply_career_fdr(
    pd.DataFrame(cs_omnibus_records),
    ["Outcome Family", "Representation"]
)

cs_pairwise_tests = apply_career_fdr(
    pd.DataFrame(cs_pairwise_records),
    ["Outcome Family", "Representation"]
)

cs_binary_tests = apply_career_fdr(
    pd.DataFrame(cs_binary_records),
    ["Outcome Family"]
)

print("\nSTATISTICAL SIGNIFICANCE TESTING")
print("=" * 70)

print("\nPrimary Year-Relative Omnibus Tests:")

display(
    cs_omnibus_tests[
        cs_omnibus_tests["Outcome"]
        == "position_snaps_year_percentile"
    ].round(4)
)

print("\nSignificant Omnibus Comparisons:")

display(
    cs_omnibus_tests[
        cs_omnibus_tests["Significant"]
    ].round(4)
)

print("\nSignificant Pairwise Comparisons:")

display(
    cs_pairwise_tests[
        cs_pairwise_tests["Significant"]
    ].round(4)
)

print("\nBinary Outcome Comparisons:")

display(
    cs_binary_tests.round(4)
)


# ============================================================
# 8.8 - Effect Sizes and Confidence Intervals
# ============================================================

def calculate_cliffs_delta(a, b):

    a = np.asarray(a, dtype=float)

    b = np.asarray(b, dtype=float)

    if len(a) == 0 or len(b) == 0:

        return np.nan

    # Pairwise ordering with tied values contributing zero.

    differences = a[:, None] - b[None, :]

    return float(
        np.sign(differences).mean()
    )


def stratified_bootstrap_values(
    data,
    outcome,
    rng
):

    samples = []

    for _, year_group in data.groupby("draft_year"):

        values = (
            year_group[outcome]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) > 0:

            samples.append(
                rng.choice(
                    values,
                    size=len(values),
                    replace=True
                )
            )

    if not samples:

        return np.array([])

    return np.concatenate(samples)


def calculate_bootstrap_interval(values):

    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    if len(values) == 0:

        return np.nan, np.nan

    tail = (
        1 - CS_CONFIDENCE_LEVEL
    ) / 2

    return tuple(
        np.quantile(
            values,
            [tail, 1 - tail]
        )
    )


cs_bootstrap_records = []

cs_bootstrap_outcomes = [
    "position_snaps",
    "position_snaps_year_z",
    "position_snaps_year_percentile",
    "career_games_started",
    "professional_participation",
    "starting_experience"
]

for archetype_id, group in (
    cs_integrated.groupby("Archetype ID")
):

    for outcome in cs_bootstrap_outcomes:

        values = group[outcome].dropna()

        if len(values) < CS_MIN_OBSERVATIONS:

            continue

        bootstrap_means = []

        bootstrap_medians = []

        # Vectorized sampling within draft-year strata.

        sampled_blocks = []

        for _, year_group in group.groupby("draft_year"):

            year_values = (
                year_group[outcome]
                .dropna()
                .to_numpy(dtype=float)
            )

            if len(year_values) > 0:

                sampled_blocks.append(
                    cs_rng.choice(
                        year_values,
                        size=(
                            CS_BOOTSTRAP_REPEATS,
                            len(year_values)
                        ),
                        replace=True
                    )
                )

        bootstrap_matrix = np.concatenate(
            sampled_blocks,
            axis=1
        )

        bootstrap_means = (
            bootstrap_matrix.mean(axis=1)
        )

        bootstrap_medians = (
            np.median(
                bootstrap_matrix,
                axis=1
            )
        )

        mean_lower, mean_upper = (
            calculate_bootstrap_interval(
                bootstrap_means
            )
        )

        median_lower, median_upper = (
            calculate_bootstrap_interval(
                bootstrap_medians
            )
        )

        cs_bootstrap_records.append({
            "Archetype ID": archetype_id,
            "Position": group["Position"].iloc[0],
            "Experiment": group["Experiment"].iloc[0],
            "Outcome": outcome,
            "Observed Players": len(values),
            "Mean": values.mean(),
            "Mean CI Lower": mean_lower,
            "Mean CI Upper": mean_upper,
            "Median": values.median(),
            "Median CI Lower": median_lower,
            "Median CI Upper": median_upper,
            "Bootstrap Repetitions": CS_BOOTSTRAP_REPEATS
        })

cs_bootstrap_summary = pd.DataFrame(
    cs_bootstrap_records
)

# Pairwise effect-size confidence intervals for
# the primary raw and adjusted career outcomes.

cs_effect_interval_records = []

cs_effect_outcomes = [
    "position_snaps",
    "position_snaps_year_percentile"
]

for (position, experiment), model_group in (
    cs_integrated.groupby(["Position", "Experiment"])
):

    archetypes = sorted(
        model_group["Archetype ID"].unique()
    )

    for outcome in cs_effect_outcomes:

        for archetype_a, archetype_b in combinations(
            archetypes,
            2
        ):

            a = model_group[
                model_group["Archetype ID"] == archetype_a
            ]

            b = model_group[
                model_group["Archetype ID"] == archetype_b
            ]

            values_a = a[outcome].dropna().to_numpy()

            values_b = b[outcome].dropna().to_numpy()

            if min(
                len(values_a),
                len(values_b)
            ) < CS_MIN_OBSERVATIONS:

                continue

            def make_bootstrap_matrix(group):

                blocks = []

                for _, year_group in group.groupby(
                    "draft_year"
                ):

                    values = (
                        year_group[outcome]
                        .dropna()
                        .to_numpy(dtype=float)
                    )

                    if len(values):

                        blocks.append(
                            cs_rng.choice(
                                values,
                                size=(
                                    CS_BOOTSTRAP_REPEATS,
                                    len(values)
                                ),
                                replace=True
                            )
                        )

                return np.concatenate(
                    blocks,
                    axis=1
                )

            boot_a = make_bootstrap_matrix(a)

            boot_b = make_bootstrap_matrix(b)

            bootstrap_effects = np.array([
                calculate_cliffs_delta(
                    boot_a[i],
                    boot_b[i]
                )
                for i in range(CS_BOOTSTRAP_REPEATS)
            ])

            lower, upper = calculate_bootstrap_interval(
                bootstrap_effects
            )

            effect = calculate_cliffs_delta(
                values_a,
                values_b
            )

            absolute_effect = abs(effect)

            effect_category = (
                "Negligible"
                if absolute_effect < 0.147
                else "Small"
                if absolute_effect < 0.33
                else "Medium"
                if absolute_effect < 0.474
                else "Large"
            )

            cs_effect_interval_records.append({
                "Position": position,
                "Experiment": experiment,
                "Outcome": outcome,
                "Archetype A": archetype_a,
                "Archetype B": archetype_b,
                "Players A": len(values_a),
                "Players B": len(values_b),
                "Cliffs Delta": effect,
                "Absolute Cliffs Delta": absolute_effect,
                "CI Lower": lower,
                "CI Upper": upper,
                "Effect Category": effect_category,
                "CI Excludes Zero": (
                    lower > 0 or upper < 0
                )
            })

cs_effect_intervals = pd.DataFrame(
    cs_effect_interval_records
)

print("\nCAREER OUTCOME EFFECT SIZES")
print("=" * 70)

display(
    cs_effect_intervals[
        cs_effect_intervals["Outcome"]
        == "position_snaps_year_percentile"
    ]
    .sort_values(
        "Absolute Cliffs Delta",
        ascending=False
    )
    .round(4)
)

print("\nPrimary Outcome Bootstrap Confidence Intervals:")

display(
    cs_bootstrap_summary[
        cs_bootstrap_summary["Outcome"]
        == "position_snaps"
    ].round(4)
)


# ============================================================
# 8.9 - Draft-Year-Adjusted Association Analysis
# ============================================================

# Baseline:
# log(1 + career outcome) ~ draft year
#
# Expanded:
# log(1 + career outcome) ~ draft year + archetype
#
# HC3 robust standard errors reduce sensitivity to
# heteroskedastic regression residuals.
#
# Model fit remains in-sample and is not predictive
# performance.


def fit_career_association(
    data,
    outcome,
    transformation="log1p",
    include_draft_pick=False
):

    columns = [
        "nfl_id",
        "draft_year",
        "Archetype ID",
        outcome
    ]

    if include_draft_pick:

        columns.append("draft_overall_pick")

    model_data = (
        data[columns]
        .dropna()
        .copy()
        .rename(
            columns={
                "Archetype ID": "archetype"
            }
        )
    )

    if len(model_data) < CS_MIN_REGRESSION_PLAYERS:

        return None

    if model_data["archetype"].nunique() < 2:

        return None

    if model_data[outcome].nunique() < 2:

        return None

    if (
        model_data["archetype"].value_counts().min()
        < CS_MIN_OBSERVATIONS
    ):

        return None

    if transformation == "log1p":

        if (model_data[outcome] < 0).any():

            return None

        model_data["target"] = np.log1p(
            model_data[outcome]
        )

    else:

        model_data["target"] = model_data[outcome]

    baseline_formula = "target ~ C(draft_year)"

    if include_draft_pick:

        model_data["log_draft_pick"] = np.log1p(
            model_data["draft_overall_pick"]
        )

        baseline_formula += " + log_draft_pick"

    expanded_formula = (
        baseline_formula
        + " + C(archetype)"
    )

    baseline = smf.ols(
        baseline_formula,
        data=model_data
    ).fit(cov_type="HC3")

    expanded = smf.ols(
        expanded_formula,
        data=model_data
    ).fit(cov_type="HC3")

    if expanded.df_resid <= 0:

        return None

    # Reject rank-deficient designs.

    if (
        np.linalg.matrix_rank(
            expanded.model.exog
        )
        < expanded.model.exog.shape[1]
    ):

        return None

    archetype_terms = [
        i
        for i, name in enumerate(expanded.params.index)
        if name.startswith("C(archetype)")
    ]

    restriction = np.zeros(
        (
            len(archetype_terms),
            len(expanded.params)
        )
    )

    for row, column in enumerate(archetype_terms):

        restriction[row, column] = 1

    joint_test = expanded.wald_test(
        restriction,
        use_f=True,
        scalar=True
    )

    delta_r2 = (
        expanded.rsquared
        - baseline.rsquared
    )

    partial_r2 = (
        delta_r2 / (1 - baseline.rsquared)
        if baseline.rsquared < 1
        else np.nan
    )

    influence = expanded.get_influence()

    cooks_distance = influence.cooks_distance[0]

    metrics = {
        "Players": len(model_data),
        "Clusters": model_data["archetype"].nunique(),
        "Transformation": transformation,
        "Draft Pick Included": include_draft_pick,
        "Baseline R2": baseline.rsquared,
        "Expanded R2": expanded.rsquared,
        "Incremental R2": delta_r2,
        "Partial R2": partial_r2,
        "Baseline Adjusted R2": baseline.rsquared_adj,
        "Expanded Adjusted R2": expanded.rsquared_adj,
        "Incremental Adjusted R2": (
            expanded.rsquared_adj
            - baseline.rsquared_adj
        ),
        "Baseline AIC": baseline.aic,
        "Expanded AIC": expanded.aic,
        "AIC Improvement": (
            baseline.aic - expanded.aic
        ),
        "Baseline BIC": baseline.bic,
        "Expanded BIC": expanded.bic,
        "BIC Improvement": (
            baseline.bic - expanded.bic
        ),
        "Joint Wald F": float(
            np.asarray(joint_test.statistic).item()
        ),
        "P-Value": float(
            np.asarray(joint_test.pvalue).item()
        ),
        "Residual RMSE": np.sqrt(
            np.mean(expanded.resid ** 2)
        ),
        "Maximum Cooks Distance": (
            np.nanmax(cooks_distance)
        ),
        "Influential Observations": int(
            (cooks_distance > 4 / len(model_data)).sum()
        ),
        "Condition Number": expanded.condition_number
    }

    coefficient_intervals = expanded.conf_int(
        alpha=CS_ALPHA
    )

    coefficients = pd.DataFrame({
        "Term": expanded.params.index,
        "Coefficient": expanded.params.values,
        "Robust Standard Error": expanded.bse.values,
        "P-Value": expanded.pvalues.values,
        "CI Lower": coefficient_intervals.iloc[:, 0].values,
        "CI Upper": coefficient_intervals.iloc[:, 1].values
    })

    if transformation == "log1p":

        coefficients["Exp Coefficient"] = np.exp(
            coefficients["Coefficient"]
        )

    diagnostics = pd.DataFrame({
        "nfl_id": model_data["nfl_id"].to_numpy(),
        "Observed Target": model_data["target"].to_numpy(),
        "Fitted Target": expanded.fittedvalues.to_numpy(),
        "Residual": expanded.resid.to_numpy(),
        "Cooks Distance": cooks_distance
    })

    return {
        "baseline_model": baseline,
        "expanded_model": expanded,
        "metrics": metrics,
        "coefficients": coefficients,
        "diagnostics": diagnostics,
        "model_data": model_data
    }


cs_regression_outcomes = [
    "position_snaps",
    "career_games_started",
    "career_games_active",
    "total_career_snaps",
    "career_special_teams_snaps"
]

cs_regression_models = {}

cs_regression_records = []

cs_coefficient_records = []

cs_regression_skipped = []

for (position, experiment), group in (
    cs_integrated.groupby(["Position", "Experiment"])
):

    for outcome in cs_regression_outcomes:

        result = fit_career_association(
            group,
            outcome,
            transformation="log1p"
        )

        if result is None:

            cs_regression_skipped.append({
                "Position": position,
                "Experiment": experiment,
                "Outcome": outcome,
                "Reason": (
                    "Insufficient observations, variation "
                    "or full-rank model design"
                )
            })

            continue

        key = (position, experiment, outcome)

        cs_regression_models[key] = result

        cs_regression_records.append({
            "Position": position,
            "Experiment": experiment,
            "Outcome": outcome,
            "Outcome Family": (
                get_career_outcome_family(outcome)
            ),
            **result["metrics"]
        })

        coefficients = result["coefficients"].copy()

        coefficients["Position"] = position

        coefficients["Experiment"] = experiment

        coefficients["Outcome"] = outcome

        cs_coefficient_records.append(coefficients)

cs_regression_summary = apply_career_fdr(
    pd.DataFrame(cs_regression_records),
    ["Outcome Family"]
)

cs_regression_coefficients = pd.concat(
    cs_coefficient_records,
    ignore_index=True
)

cs_regression_skipped = pd.DataFrame(
    cs_regression_skipped
)

print("\nDRAFT-YEAR-ADJUSTED ASSOCIATION MODELS")
print("=" * 70)

print("\nPrimary Outcome Regression Results:")

display(
    cs_regression_summary[
        cs_regression_summary["Outcome"]
        == cs_primary_outcome
    ][
        [
            "Position",
            "Experiment",
            "Players",
            "Clusters",
            "Baseline R2",
            "Expanded R2",
            "Incremental R2",
            "Partial R2",
            "Incremental Adjusted R2",
            "BIC Improvement",
            "P-Value",
            "Adjusted P-Value",
            "Significant"
        ]
    ].round(4)
)

print("\nSignificant Adjusted Associations:")

display(
    cs_regression_summary[
        cs_regression_summary["Significant"]
    ].round(4)
)


# ============================================================
# 8.10 - Career Success Visualizations
# ============================================================

# ------------------------------------------------------------
# Visualization 1: Career exposure by draft year
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    len(cs_positions),
    figsize=(20, 5),
    squeeze=False
)

for i, position in enumerate(cs_positions):

    plot_data = cs_player_data[
        cs_player_data["combine_position"] == position
    ]

    sns.boxplot(
        data=plot_data,
        x="draft_year",
        y="position_snaps",
        ax=axes[0, i]
    )

    sns.stripplot(
        data=plot_data,
        x="draft_year",
        y="position_snaps",
        color="black",
        alpha=0.35,
        size=3,
        ax=axes[0, i]
    )

    axes[0, i].set_title(position)

    axes[0, i].set_xlabel("Draft Year")

    axes[0, i].set_ylabel("Career Position Snaps")

fig.suptitle(
    "Career Playing Time by Position and Draft Year",
    fontsize=16
)

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# Visualization 2: Raw and adjusted archetype outcomes
# ------------------------------------------------------------

for position in cs_positions:

    fig, axes = plt.subplots(
        2,
        len(cs_experiments),
        figsize=(18, 10),
        sharey="row",
        squeeze=False
    )

    for i, experiment in enumerate(cs_experiments):

        plot_data = cs_integrated[
            (cs_integrated["Position"] == position)
            &
            (cs_integrated["Experiment"] == experiment)
        ].copy()

        order = sorted(
            plot_data["Archetype ID"].unique()
        )

        for row, outcome in enumerate([
            "position_snaps",
            "position_snaps_year_percentile"
        ]):

            ax = axes[row, i]

            sns.boxplot(
                data=plot_data,
                x="Archetype ID",
                y=outcome,
                order=order,
                ax=ax
            )

            sns.stripplot(
                data=plot_data,
                x="Archetype ID",
                y=outcome,
                order=order,
                color="black",
                alpha=0.4,
                size=3,
                ax=ax
            )

            ax.set_title(
                f"{experiment}: "
                + (
                    "Raw Playing Time"
                    if row == 0
                    else "Year-Relative Playing Time"
                )
            )

            ax.set_xlabel("Archetype")

            ax.set_ylabel(
                "Career Position Snaps"
                if row == 0
                else "Within-Year Percentile"
            )

            ax.tick_params(
                axis="x",
                rotation=30
            )

            if row == 1:

                ax.axhline(
                    50,
                    linestyle="--",
                    color="gray"
                )

    fig.suptitle(
        f"{position}: Archetype Career Outcomes",
        fontsize=16
    )

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 3: Adjusted career outcome heatmaps
# ------------------------------------------------------------

cs_heatmap_outcomes = [
    "position_snaps_year_z",
    "career_games_active_year_z",
    "career_games_started_year_z",
    "total_career_snaps_year_z",
    "career_special_teams_snaps_year_z",
    "position_snaps_per_active_game_year_z",
    "starts_per_active_game_year_z"
]

for position in cs_positions:

    heatmap_data = (
        cs_descriptive_summary[
            (
                cs_descriptive_summary["Position"]
                == position
            )
            &
            (
                cs_descriptive_summary["Outcome"].isin(
                    cs_heatmap_outcomes
                )
            )
        ]
        .pivot(
            index="Outcome",
            columns="Archetype ID",
            values="Mean"
        )
        .reindex(cs_heatmap_outcomes)
    )

    heatmap_data.index = [
        name.replace("_year_z", "").replace("_", " ")
        for name in heatmap_data.index
    ]

    plt.figure(figsize=(13, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1.5,
        vmax=1.5,
        linewidths=0.5,
        cbar_kws={
            "label": "Mean Within-Year Z-Score"
        }
    )

    plt.title(
        f"{position}: Adjusted Career Success Profiles"
    )

    plt.xlabel("Archetype")

    plt.ylabel("Career Outcome")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 4: Participation and starting experience
# ------------------------------------------------------------

for position in cs_positions:

    plot_data = (
        cs_archetype_career_summary[
            cs_archetype_career_summary["Position"]
            == position
        ][
            [
                "Archetype ID",
                "Participation_Rate",
                "Starting_Rate"
            ]
        ]
        .melt(
            id_vars="Archetype ID",
            var_name="Outcome",
            value_name="Rate"
        )
    )

    plt.figure(figsize=(12, 5))

    sns.barplot(
        data=plot_data,
        x="Archetype ID",
        y="Rate",
        hue="Outcome"
    )

    plt.ylim(0, 1.05)

    plt.title(
        f"{position}: Participation and Starting Experience"
    )

    plt.ylabel("Proportion of Players")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 5: Primary outcome effect sizes
# ------------------------------------------------------------

for position in cs_positions:

    plot_data = (
        cs_effect_intervals[
            (
                cs_effect_intervals["Position"]
                == position
            )
            &
            (
                cs_effect_intervals["Outcome"]
                == "position_snaps_year_percentile"
            )
        ]
        .copy()
        .reset_index(drop=True)
    )

    if plot_data.empty:

        continue

    plot_data["Comparison"] = (
        plot_data["Archetype A"]
        + " vs "
        + plot_data["Archetype B"]
    )

    plt.figure(
        figsize=(11, max(4, len(plot_data) * 0.55))
    )

    for i, row in plot_data.iterrows():

        plt.hlines(
            y=i,
            xmin=row["CI Lower"],
            xmax=row["CI Upper"],
            color="steelblue"
        )

        plt.scatter(
            row["Cliffs Delta"],
            i,
            color="steelblue",
            s=45
        )

    plt.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    plt.yticks(
        range(len(plot_data)),
        plot_data["Comparison"]
    )

    plt.xlim(-1.05, 1.05)

    plt.xlabel(
        "Cliff's Delta with 95% Bootstrap CI"
    )

    plt.title(
        f"{position}: Year-Relative Playing-Time Effects"
    )

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 6: Regression residual diagnostics
# ------------------------------------------------------------

for position in cs_positions:

    fig, axes = plt.subplots(
        1,
        len(cs_experiments),
        figsize=(16, 4),
        squeeze=False
    )

    for i, experiment in enumerate(cs_experiments):

        key = (
            position,
            experiment,
            cs_primary_outcome
        )

        if key not in cs_regression_models:

            axes[0, i].set_visible(False)

            continue

        diagnostics = (
            cs_regression_models[key]["diagnostics"]
        )

        axes[0, i].scatter(
            diagnostics["Fitted Target"],
            diagnostics["Residual"],
            alpha=0.65
        )

        axes[0, i].axhline(
            0,
            color="gray",
            linestyle="--"
        )

        axes[0, i].set_title(experiment)

        axes[0, i].set_xlabel("Fitted Log Career Snaps")

        axes[0, i].set_ylabel("Residual")

    fig.suptitle(
        f"{position}: Regression Residual Diagnostics"
    )

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 7: Athletic features and career outcomes
# ------------------------------------------------------------

# These relationships are exploratory and do not establish
# independent predictive or causal effects.

cs_athletic_career_records = []

for position in cs_positions:

    for experiment in cs_experiments:

        feature_set = (
            section6_results["primary_clustering"]
            ["feature_sets"][position][experiment]
        )

        matrix = feature_set["selected_matrix"]

        career = (
            cs_player_data
            .set_index("nfl_id")
            .loc[
                matrix.index,
                "position_snaps_year_percentile"
            ]
        )

        for feature in matrix.columns:

            paired = pd.DataFrame({
                "Feature": matrix[feature],
                "Career": career
            }).dropna()

            if (
                len(paired) < 20
                or paired["Feature"].nunique() < 2
                or paired["Career"].nunique() < 2
            ):

                continue

            correlation = (
                paired["Feature"].corr(
                    paired["Career"],
                    method="spearman"
                )
            )

            cs_athletic_career_records.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": feature,
                "Observed Players": len(paired),
                "Spearman Correlation": correlation,
                "Absolute Correlation": abs(correlation)
            })

cs_athletic_career_correlations = pd.DataFrame(
    cs_athletic_career_records
)

cs_top_athletic_career_correlations = (
    cs_athletic_career_correlations
    .sort_values(
        "Absolute Correlation",
        ascending=False
    )
    .groupby(
        ["Position", "Experiment"]
    )
    .head(5)
)

print("\nEXPLORATORY ATHLETIC-CAREER CORRELATIONS")

display(
    cs_top_athletic_career_correlations.round(4)
)

for position in cs_positions:

    plot_data = (
        cs_top_athletic_career_correlations[
            (
                cs_top_athletic_career_correlations[
                    "Position"
                ] == position
            )
            &
            (
                cs_top_athletic_career_correlations[
                    "Experiment"
                ] == "C2"
            )
        ]
        .copy()
    )

    if plot_data.empty:

        continue

    plot_data["Feature Label"] = (
        plot_data["Feature"]
        .map(create_short_feature_label)
    )

    plt.figure(figsize=(11, 4))

    sns.barplot(
        data=plot_data,
        y="Feature Label",
        x="Spearman Correlation"
    )

    plt.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    plt.xlim(-1, 1)

    plt.title(
        f"{position}: Selected Athletic-Career Correlations"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# 8.11 - Cross-Experiment Career Success Comparison
# ============================================================

cs_primary_regression = (
    cs_regression_summary[
        cs_regression_summary["Outcome"]
        == cs_primary_outcome
    ].copy()
)

cs_primary_omnibus = (
    cs_omnibus_tests[
        cs_omnibus_tests["Outcome"]
        == "position_snaps_year_percentile"
    ][
        [
            "Position",
            "Experiment",
            "Rank Effect Size",
            "Adjusted P-Value",
            "Significant"
        ]
    ]
    .rename(
        columns={
            "Adjusted P-Value": "Omnibus Adjusted P",
            "Significant": "Omnibus Significant"
        }
    )
)

cs_model_reliability = (
    cs_archetype_catalog.groupby(
        ["Position", "Experiment"]
    )
    .agg(
        Silhouette=("Silhouette", "first"),
        Initialization_ARI=("Initialization ARI", "first"),
        Subsample_ARI=("Subsample ARI", "first"),
        Draft_Year_Cramers_V=(
            "Draft-Year Cramers V",
            "first"
        ),
        Flagged_Archetypes=(
            "Review Flag Count",
            lambda x: int((x > 0).sum())
        )
    )
    .reset_index()
)

cs_experiment_comparison = (
    cs_primary_regression
    .merge(
        cs_primary_omnibus,
        on=["Position", "Experiment"],
        how="left",
        validate="one_to_one"
    )
    .merge(
        cs_model_reliability,
        on=["Position", "Experiment"],
        how="left",
        validate="one_to_one"
    )
)

cs_experiment_comparison = (
    cs_experiment_comparison.sort_values(
        [
            "Position",
            "Incremental Adjusted R2"
        ],
        ascending=[True, False]
    )
)

cs_experiment_summary = (
    cs_experiment_comparison.groupby("Experiment")
    .agg(
        Position_Models=("Position", "count"),
        Mean_Incremental_R2=(
            "Incremental R2",
            "mean"
        ),
        Mean_Incremental_Adjusted_R2=(
            "Incremental Adjusted R2",
            "mean"
        ),
        Mean_Partial_R2=("Partial R2", "mean"),
        Mean_BIC_Improvement=("BIC Improvement", "mean"),
        Mean_Rank_Effect=("Rank Effect Size", "mean"),
        Significant_Regression_Models=(
            "Significant",
            "sum"
        ),
        Significant_Omnibus_Models=(
            "Omnibus Significant",
            "sum"
        ),
        Mean_Subsample_ARI=("Subsample_ARI", "mean")
    )
    .reset_index()
)

# Compare each tracking-based experiment against A.

cs_experiment_difference_records = []

for position in cs_positions:

    position_results = (
        cs_experiment_comparison[
            cs_experiment_comparison["Position"]
            == position
        ]
        .set_index("Experiment")
    )

    if "A" not in position_results.index:

        continue

    for experiment in ["B2", "C2"]:

        if experiment not in position_results.index:

            continue

        traditional = position_results.loc["A"]

        alternative = position_results.loc[experiment]

        cs_experiment_difference_records.append({
            "Position": position,
            "Comparison": f"{experiment} vs A",
            "Incremental R2 Difference": (
                alternative["Incremental R2"]
                - traditional["Incremental R2"]
            ),
            "Adjusted R2 Improvement Difference": (
                alternative["Incremental Adjusted R2"]
                - traditional["Incremental Adjusted R2"]
            ),
            "Partial R2 Difference": (
                alternative["Partial R2"]
                - traditional["Partial R2"]
            ),
            "BIC Advantage Over A": (
                traditional["Expanded BIC"]
                - alternative["Expanded BIC"]
            ),
            "Rank Effect Difference": (
                alternative["Rank Effect Size"]
                - traditional["Rank Effect Size"]
            )
        })

cs_experiment_differences = pd.DataFrame(
    cs_experiment_difference_records
)

print("\nCROSS-EXPERIMENT CAREER SUCCESS COMPARISON")
print("=" * 70)

display(
    cs_experiment_comparison[
        [
            "Position",
            "Experiment",
            "Players",
            "Clusters",
            "Incremental R2",
            "Incremental Adjusted R2",
            "Partial R2",
            "BIC Improvement",
            "Rank Effect Size",
            "Adjusted P-Value",
            "Subsample_ARI"
        ]
    ].round(4)
)

print("\nExperiment-Level Summary:")

display(
    cs_experiment_summary.round(4)
)

print("\nTracking-Based Experiments Compared Against A:")

display(
    cs_experiment_differences.round(4)
)

# Compare model complexity-adjusted explanatory value.

plt.figure(figsize=(10, 6))

sns.barplot(
    data=cs_experiment_comparison,
    x="Position",
    y="Incremental Adjusted R2",
    hue="Experiment"
)

plt.axhline(
    0,
    color="gray",
    linestyle="--"
)

plt.title(
    "Additional Career Outcome Explanatory Value"
)

plt.ylabel(
    "Adjusted R² Improvement Beyond Draft Year"
)

plt.tight_layout()

plt.show()

# BIC improvement relative to draft-year baseline.

plt.figure(figsize=(10, 6))

sns.barplot(
    data=cs_experiment_comparison,
    x="Position",
    y="BIC Improvement",
    hue="Experiment"
)

plt.axhline(
    0,
    color="gray",
    linestyle="--"
)

plt.title(
    "Complexity-Penalized Career Association Model Fit"
)

plt.ylabel(
    "Baseline BIC - Expanded BIC"
)

plt.tight_layout()

plt.show()


# ============================================================
# 8.12 - Sensitivity and Robustness Analysis
# ============================================================

cs_sensitivity_records = []

cs_sensitivity_models = {}


def store_career_sensitivity(
    position,
    experiment,
    scenario,
    outcome,
    result
):

    if result is None:

        cs_sensitivity_records.append({
            "Position": position,
            "Experiment": experiment,
            "Scenario": scenario,
            "Outcome": outcome,
            "Model Available": False
        })

        return

    cs_sensitivity_models[
        (
            position,
            experiment,
            scenario,
            outcome
        )
    ] = result

    cs_sensitivity_records.append({
        "Position": position,
        "Experiment": experiment,
        "Scenario": scenario,
        "Outcome": outcome,
        "Model Available": True,
        **result["metrics"]
    })


# ------------------------------------------------------------
# Sensitivity 1: Alternative outcome representations
# ------------------------------------------------------------

for (position, experiment), group in (
    cs_integrated.groupby(["Position", "Experiment"])
):

    for outcome, transformation, scenario in [

        (
            "position_snaps",
            "none",
            "Raw Position Snaps"
        ),

        (
            "position_snaps_year_z",
            "none",
            "Year-Standardized Position Snaps"
        ),

        (
            "position_snaps_year_percentile",
            "none",
            "Year-Relative Position Snap Percentile"
        ),

        (
            "position_snaps_per_active_game",
            "log1p",
            "Active Players Only"
        )
    ]:

        result = fit_career_association(
            group,
            outcome,
            transformation=transformation
        )

        store_career_sensitivity(
            position,
            experiment,
            scenario,
            outcome,
            result
        )


# ------------------------------------------------------------
# Sensitivity 2: Extreme and influential observations
# ------------------------------------------------------------

for (position, experiment), group in (
    cs_integrated.groupby(["Position", "Experiment"])
):

    key = (
        position,
        experiment,
        cs_primary_outcome
    )

    if key not in cs_regression_models:

        continue

    diagnostics = (
        cs_regression_models[key]["diagnostics"]
    )

    influential_ids = set(
        diagnostics.loc[
            diagnostics["Cooks Distance"]
            > 4 / len(diagnostics),
            "nfl_id"
        ]
    )

    reduced_data = group[
        ~group["nfl_id"].isin(influential_ids)
    ].copy()

    result = fit_career_association(
        reduced_data,
        cs_primary_outcome
    )

    store_career_sensitivity(
        position,
        experiment,
        "Exclude Influential Observations",
        cs_primary_outcome,
        result
    )

    # Winsorization uses the same position-specific
    # outcome threshold across experimental assignments.

    winsorized_data = group.copy()

    upper_limit = (
        winsorized_data[cs_primary_outcome]
        .quantile(0.95)
    )

    winsorized_data[cs_primary_outcome] = (
        winsorized_data[cs_primary_outcome]
        .clip(upper=upper_limit)
    )

    result = fit_career_association(
        winsorized_data,
        cs_primary_outcome
    )

    store_career_sensitivity(
        position,
        experiment,
        "Upper 95th Percentile Winsorization",
        cs_primary_outcome,
        result
    )


# ------------------------------------------------------------
# Sensitivity 3: Draft selection information
# ------------------------------------------------------------

if "draft_overall_pick" in cs_integrated.columns:

    for (position, experiment), group in (
        cs_integrated.groupby(["Position", "Experiment"])
    ):

        observed_pick_data = group[
            group["draft_overall_pick"].notna()
        ].copy()

        # Fit both models on the same observed-pick sample.

        without_pick = fit_career_association(
            observed_pick_data,
            cs_primary_outcome,
            include_draft_pick=False
        )

        with_pick = fit_career_association(
            observed_pick_data,
            cs_primary_outcome,
            include_draft_pick=True
        )

        store_career_sensitivity(
            position,
            experiment,
            "Observed Draft Pick Sample - Without Pick",
            cs_primary_outcome,
            without_pick
        )

        store_career_sensitivity(
            position,
            experiment,
            "Observed Draft Pick Sample - With Pick",
            cs_primary_outcome,
            with_pick
        )


# ------------------------------------------------------------
# Sensitivity 4: Alternative tracking adjustment models
# ------------------------------------------------------------

cs_robustness_assignment_records = []

for position in cs_positions:

    for experiment in ["B3", "C3"]:

        assignments = (
            adj_final_models[position][experiment]
            ["assignments"]
            .copy()
        )

        assignments["Position"] = position

        assignments["Experiment"] = experiment

        assignments["Archetype ID"] = [
            f"{position}_{experiment}_C{int(cluster)}"
            for cluster in assignments["Cluster"]
        ]

        robustness_data = (
            assignments[
                [
                    "nfl_id",
                    "Position",
                    "Experiment",
                    "Cluster",
                    "Archetype ID"
                ]
            ]
            .merge(
                cs_player_data,
                on="nfl_id",
                how="left",
                validate="many_to_one"
            )
        )

        assert set(
            robustness_data["nfl_id"]
        ) == set(
            fs_common_players[position]
        )

        cs_robustness_assignment_records.append(
            robustness_data
        )

        result = fit_career_association(
            robustness_data,
            cs_primary_outcome
        )

        store_career_sensitivity(
            position,
            experiment,
            "Year-Standardized Tracking Clusters",
            cs_primary_outcome,
            result
        )

cs_robustness_assignments = pd.concat(
    cs_robustness_assignment_records,
    ignore_index=True
)

cs_sensitivity_summary = pd.DataFrame(
    cs_sensitivity_records
)

# Sensitivity p-values are corrected separately from
# primary inference and remain exploratory.

cs_sensitivity_summary = apply_career_fdr(
    cs_sensitivity_summary,
    ["Scenario"]
)


# ------------------------------------------------------------
# Sensitivity 5: Individual draft-class comparisons
# ------------------------------------------------------------

cs_within_year_records = []

for (position, experiment, year), group in (
    cs_integrated.groupby(
        ["Position", "Experiment", "draft_year"]
    )
):

    expected_archetypes = (
        cs_integrated.loc[
            (
                cs_integrated["Position"] == position
            )
            &
            (
                cs_integrated["Experiment"] == experiment
            ),
            "Archetype ID"
        ]
        .unique()
    )

    groups = [
        group.loc[
            group["Archetype ID"] == archetype,
            cs_primary_outcome
        ].dropna().to_numpy()
        for archetype in expected_archetypes
    ]

    valid = (
        len(groups) >= 2
        and min(map(len, groups)) >= CS_MIN_OBSERVATIONS
        and np.unique(
            np.concatenate(groups)
        ).size > 1
    )

    statistic = np.nan

    p_value = np.nan

    effect = np.nan

    if valid:

        statistic, p_value = kruskal(*groups)

        effect = calculate_kruskal_effect(
            groups,
            statistic
        )

    cs_within_year_records.append({
        "Position": position,
        "Experiment": experiment,
        "Draft Year": year,
        "Players": len(group),
        "Clusters": len(groups),
        "Minimum Group Size": min(map(len, groups)),
        "Statistic": statistic,
        "P-Value": p_value,
        "Rank Effect Size": effect,
        "Test Available": valid
    })

cs_within_year_tests = apply_career_fdr(
    pd.DataFrame(cs_within_year_records),
    ["Draft Year"]
)


# ------------------------------------------------------------
# Sensitivity 6: Small clusters and model reliability
# ------------------------------------------------------------

cs_reliability_sensitivity = (
    cs_experiment_comparison[
        [
            "Position",
            "Experiment",
            "Clusters",
            "Subsample_ARI",
            "Initialization_ARI",
            "Flagged_Archetypes",
            "Incremental R2",
            "Incremental Adjusted R2",
            "Adjusted P-Value"
        ]
    ]
    .copy()
)

cs_reliability_sensitivity["Reliability Category"] = (
    np.where(
        (
            cs_reliability_sensitivity[
                "Flagged_Archetypes"
            ] == 0
        ),
        "No Archetype Review Flags",
        "Additional Caution Required"
    )
)

# Do not selectively remove flagged archetypes from
# the primary position-specific models.

cs_reliability_summary = (
    cs_reliability_sensitivity.groupby(
        "Reliability Category"
    )
    .agg(
        Models=("Position", "count"),
        Mean_Incremental_R2=(
            "Incremental R2",
            "mean"
        ),
        Mean_Incremental_Adjusted_R2=(
            "Incremental Adjusted R2",
            "mean"
        )
    )
    .reset_index()
)

print("\nSENSITIVITY AND ROBUSTNESS ANALYSIS")
print("=" * 70)

display(
    cs_sensitivity_summary[
        [
            "Position",
            "Experiment",
            "Scenario",
            "Outcome",
            "Model Available",
            "Players",
            "Incremental R2",
            "Incremental Adjusted R2",
            "Adjusted P-Value"
        ]
    ].round(4)
)

print("\nWithin-Draft-Class Comparisons:")

display(
    cs_within_year_tests.round(4)
)

print("\nClustering Reliability Sensitivity:")

display(
    cs_reliability_summary.round(4)
)


# ------------------------------------------------------------
# Compare B2/C2 against B3/C3
# ------------------------------------------------------------

cs_adjustment_robustness_records = []

for position in cs_positions:

    for primary, alternative in [
        ("B2", "B3"),
        ("C2", "C3")
    ]:

        primary_row = cs_primary_regression[
            (
                cs_primary_regression["Position"]
                == position
            )
            &
            (
                cs_primary_regression["Experiment"]
                == primary
            )
        ]

        alternative_row = cs_sensitivity_summary[
            (
                cs_sensitivity_summary["Position"]
                == position
            )
            &
            (
                cs_sensitivity_summary["Experiment"]
                == alternative
            )
            &
            (
                cs_sensitivity_summary["Scenario"]
                == "Year-Standardized Tracking Clusters"
            )
            &
            (
                cs_sensitivity_summary["Model Available"]
            )
        ]

        if primary_row.empty or alternative_row.empty:

            continue

        a = primary_row.iloc[0]

        b = alternative_row.iloc[0]

        cs_adjustment_robustness_records.append({
            "Position": position,
            "Primary Experiment": primary,
            "Alternative Experiment": alternative,
            "Primary Incremental R2": a["Incremental R2"],
            "Alternative Incremental R2": b["Incremental R2"],
            "Absolute R2 Difference": abs(
                a["Incremental R2"]
                - b["Incremental R2"]
            ),
            "Primary Adjusted R2 Improvement": (
                a["Incremental Adjusted R2"]
            ),
            "Alternative Adjusted R2 Improvement": (
                b["Incremental Adjusted R2"]
            )
        })

cs_adjustment_robustness = pd.DataFrame(
    cs_adjustment_robustness_records
)

print("\nTracking Adjustment Robustness:")

display(
    cs_adjustment_robustness.round(4)
)


# ============================================================
# 8.13 - Final Findings, Validation and Results Storage
# ============================================================

cs_final_position_records = []

for position in cs_positions:

    position_models = cs_experiment_comparison[
        cs_experiment_comparison["Position"]
        == position
    ]

    if position_models.empty:

        continue

    # Best observed in-sample adjusted fit is not
    # automatically the best predictive model.

    best_model = position_models.sort_values(
        "Incremental Adjusted R2",
        ascending=False
    ).iloc[0]

    best_bic_model = position_models.sort_values(
        "Expanded BIC",
        ascending=True
    ).iloc[0]

    combined_archetypes = (
        cs_archetype_career_summary[
            (
                cs_archetype_career_summary["Position"]
                == position
            )
            &
            (
                cs_archetype_career_summary["Experiment"]
                == "C2"
            )
        ]
        .sort_values(
            "Mean_Snaps_Percentile",
            ascending=False
        )
    )

    highest = combined_archetypes.iloc[0]

    lowest = combined_archetypes.iloc[-1]

    cs_final_position_records.append({
        "Position": position,
        "Players": int(best_model["Players"]),
        "Highest Adjusted R2 Experiment": (
            best_model["Experiment"]
        ),
        "Highest Adjusted R2 Improvement": (
            best_model["Incremental Adjusted R2"]
        ),
        "Lowest BIC Experiment": (
            best_bic_model["Experiment"]
        ),
        "Significant Primary Models": int(
            position_models["Significant"].sum()
        ),
        "Highest C2 Archetype": (
            highest["Archetype Name"]
        ),
        "Highest C2 Mean Percentile": (
            highest["Mean_Snaps_Percentile"]
        ),
        "Lowest C2 Archetype": (
            lowest["Archetype Name"]
        ),
        "Lowest C2 Mean Percentile": (
            lowest["Mean_Snaps_Percentile"]
        ),
        "C2 Percentile Difference": (
            highest["Mean_Snaps_Percentile"]
            - lowest["Mean_Snaps_Percentile"]
        )
    })

cs_final_position_summary = pd.DataFrame(
    cs_final_position_records
)

# ------------------------------------------------------------
# Methodological limitations
# ------------------------------------------------------------

cs_limitations = [
    (
        "Career snaps measure professional utilization "
        "rather than direct football performance."
    ),
    (
        "Career observation periods were not independently "
        "verified; per-season outcomes were not calculated."
    ),
    (
        "Draft-year adjustment controls cohort-level "
        "differences but does not establish equal exposure."
    ),
    (
        "Career outcomes may reflect team opportunity, "
        "injuries, roster competition and coaching decisions."
    ),
    (
        "The analytical sample contains 479 of the original "
        "510 players."
    ),
    (
        "Per-active-game outcomes are conditional on "
        "recorded professional participation."
    ),
    (
        "Professional recognition outcomes are exploratory "
        "because of potentially sparse observations."
    ),
    (
        "Bootstrap confidence intervals condition on the "
        "existing clustering assignments and year composition."
    ),
    (
        "Clustering uncertainty is not fully propagated "
        "through the career association models."
    ),
    (
        "Raw and percentile-based rank tests are not "
        "fully equivalent to stratified regression tests."
    ),
    (
        "HC3 regression inference remains approximate, "
        "particularly for small or highly skewed samples."
    ),
    (
        "Draft selection analyses use only observed draft "
        "pick records and may introduce selection effects."
    ),
    (
        "Draft selection may be an intermediate factor "
        "between athletic characteristics and career outcomes."
    ),
    (
        "Fourteen archetypes inherited interpretation "
        "review flags from Section 7."
    ),
    (
        "Cross-experiment regression comparisons describe "
        "in-sample explanatory value, not generalization."
    ),
    (
        "Exploratory athletic-career correlations are "
        "not independently validated feature discoveries."
    ),
    (
        "Career associations do not establish causal "
        "relationships between athletic archetypes and success."
    )
]


# ------------------------------------------------------------
# Final validation
# ------------------------------------------------------------

cs_validation_records = []

for position in cs_positions:

    for experiment in cs_experiments:

        group = cs_integrated[
            (
                cs_integrated["Position"] == position
            )
            &
            (
                cs_integrated["Experiment"] == experiment
            )
        ]

        original_group = cs_original_assignments[
            (
                cs_original_assignments["Position"]
                == position
            )
            &
            (
                cs_original_assignments["Experiment"]
                == experiment
            )
        ]

        expected_ids = set(
            original_group["nfl_id"]
        )

        actual_ids = set(group["nfl_id"])

        expected_labels = (
            original_group
            .set_index("nfl_id")["Archetype ID"]
            .sort_index()
        )

        actual_labels = (
            group
            .set_index("nfl_id")["Archetype ID"]
            .sort_index()
        )

        cs_validation_records.append({
            "Position": position,
            "Experiment": experiment,
            "Players": len(group),
            "Archetypes": group["Archetype ID"].nunique(),
            "Player Sample Valid": actual_ids == expected_ids,
            "Assignments Unchanged": (
                actual_labels.equals(expected_labels)
            ),
            "Primary Outcome Available": (
                group[cs_primary_outcome].notna().all()
            ),
            "Unique Players": group["nfl_id"].is_unique,
            "Regression Available": (
                (
                    position,
                    experiment,
                    cs_primary_outcome
                ) in cs_regression_models
            )
        })

cs_validation_summary = pd.DataFrame(
    cs_validation_records
)

assert len(cs_validation_summary) == 15

assert cs_validation_summary[
    "Player Sample Valid"
].all()

assert cs_validation_summary[
    "Assignments Unchanged"
].all()

assert cs_validation_summary[
    "Unique Players"
].all()

assert len(cs_integrated) == 1437

assert cs_integrated["nfl_id"].nunique() == 479

assert cs_integrated["Archetype ID"].nunique() == 33

pd.testing.assert_frame_equal(
    cs_original_catalog,
    section7_results["final_archetype_catalog"]
)

pd.testing.assert_frame_equal(
    cs_original_assignments,
    section7_results["named_assignments"]
)

pd.testing.assert_frame_equal(
    cs_original_features,
    combined_player_features
)

assert not section7_results["career_outcomes_used"]


# ------------------------------------------------------------
# Store Section 8 results
# ------------------------------------------------------------

section8_results.update({

    "parameters": cs_parameters,

    "career_exposure_verified": (
        CS_CAREER_EXPOSURE_VERIFIED
    ),

    "outcome_definitions": cs_outcome_definitions,

    "career_validation": cs_career_validation,

    "outcome_availability": cs_outcome_availability,

    "player_career_data": cs_player_data,

    "exposure_summary": cs_exposure_summary,

    "draft_year_summary": cs_draft_year_summary,

    "integrated_career_data": cs_integrated,

    "descriptive_summary": cs_descriptive_summary,

    "archetype_career_summary": (
        cs_archetype_career_summary
    ),

    "archetype_year_summary": (
        cs_archetype_year_summary
    ),

    "omnibus_tests": cs_omnibus_tests,

    "pairwise_tests": cs_pairwise_tests,

    "binary_tests": cs_binary_tests,

    "bootstrap_summary": cs_bootstrap_summary,

    "effect_intervals": cs_effect_intervals,

    "regression_models": cs_regression_models,

    "regression_summary": cs_regression_summary,

    "regression_coefficients": (
        cs_regression_coefficients
    ),

    "regression_skipped": cs_regression_skipped,

    "athletic_career_correlations": (
        cs_athletic_career_correlations
    ),

    "top_athletic_career_correlations": (
        cs_top_athletic_career_correlations
    ),

    "experiment_comparison": (
        cs_experiment_comparison
    ),

    "experiment_summary": cs_experiment_summary,

    "experiment_differences": (
        cs_experiment_differences
    ),

    "sensitivity_models": cs_sensitivity_models,

    "sensitivity_summary": cs_sensitivity_summary,

    "robustness_assignments": (
        cs_robustness_assignments
    ),

    "within_year_tests": cs_within_year_tests,

    "reliability_sensitivity": (
        cs_reliability_sensitivity
    ),

    "reliability_summary": cs_reliability_summary,

    "adjustment_robustness": (
        cs_adjustment_robustness
    ),

    "final_position_summary": (
        cs_final_position_summary
    ),

    "validation_summary": cs_validation_summary,

    "limitations": cs_limitations,

    "validation_passed": True,

    "interpretation_complete": False,

    "elapsed_seconds": (
        time.perf_counter()
        - section8_start_time
    )
})

preprocessing_results[
    "section8_results"
] = section8_results


# ------------------------------------------------------------
# Final Section 8 summary
# ------------------------------------------------------------

print("\nFINAL SECTION 8 QUANTITATIVE SUMMARY")
print("=" * 70)

display(
    cs_final_position_summary.round(4)
)

display(
    cs_validation_summary
)

print(
    f"Position groups evaluated: "
    f"{len(cs_positions)}"
)

print(
    f"Primary experiments: "
    f"{len(cs_experiments)}"
)

print(
    f"Primary clustering models evaluated: "
    f"{len(cs_validation_summary)}"
)

print(
    f"Athletic archetypes evaluated: "
    f"{cs_integrated['Archetype ID'].nunique()}"
)

print(
    f"Unique players: "
    f"{cs_integrated['nfl_id'].nunique()}"
)

print(
    f"Integrated player assignments: "
    f"{len(cs_integrated)}"
)

print(
    f"Career outcome definitions: "
    f"{len(cs_all_outcomes)}"
)

print(
    f"Descriptive outcome profiles: "
    f"{len(cs_descriptive_summary)}"
)

print(
    f"Available omnibus tests: "
    f"{cs_omnibus_tests['Test Available'].sum()}"
)

print(
    f"Significant omnibus tests after FDR correction: "
    f"{cs_omnibus_tests['Significant'].sum()}"
)

print(
    f"Available pairwise tests: "
    f"{cs_pairwise_tests['Test Available'].sum()}"
)

print(
    f"Significant pairwise tests after FDR correction: "
    f"{cs_pairwise_tests['Significant'].sum()}"
)

print(
    f"Available binary outcome tests: "
    f"{cs_binary_tests['Test Available'].sum()}"
)

print(
    f"Bootstrap outcome intervals: "
    f"{len(cs_bootstrap_summary)}"
)

print(
    f"Pairwise effect-size intervals: "
    f"{len(cs_effect_intervals)}"
)

print(
    f"Draft-year-adjusted regression models: "
    f"{len(cs_regression_models)}"
)

print(
    f"Primary outcome regression models: "
    f"{len(cs_primary_regression)}"
)

print(
    f"Significant primary regression models: "
    f"{cs_primary_regression['Significant'].sum()}"
)

print(
    f"Available sensitivity models: "
    f"{cs_sensitivity_summary['Model Available'].sum()}"
)

print(
    f"Tracking adjustment robustness comparisons: "
    f"{len(cs_adjustment_robustness)}"
)

print("Original archetype definitions preserved: True")

print("Original clustering assignments preserved: True")

print("Original athletic features preserved: True")

print("Primary analytical samples consistent: True")

print("Final quantitative validation passed: True")

print("Written career interpretation complete: False")

print(
    f"Execution time: "
    f"{section8_results['elapsed_seconds']:.2f} seconds"
)

print("\nMETHODOLOGICAL LIMITATIONS")

for i, limitation in enumerate(cs_limitations, start=1):

    print(f"{i}. {limitation}")

# ============================================================
# 8.14 - Final Career Success Interpretation
# ============================================================

section8_results["interpretation_complete"] = True

section8_results["final_findings"] = {
    "tracking_value": "Position-dependent",
    "strongest_tracking_evidence": "WR",
    "traditional_preferred_position": "OL",
    "highest_mean_adjusted_r2_experiment": "B2",
    "significant_primary_regression_models": int(
        cs_primary_regression["Significant"].sum()
    ),
    "tracking_inclusive_best_positions": [
        "DB", "DL", "TE", "WR"
    ],
    "universal_tracking_superiority_established": False,
    "predictive_generalization_established": False,
    "recommended_future_research": (
    "Out-of-sample supervised career success prediction"
)
}

preprocessing_results["section8_results"] = section8_results

assert section8_results["validation_passed"]

assert section8_results["interpretation_complete"]

assert len(cs_final_position_summary) == 5

print("SECTION 8 FINALIZATION")
print("=" * 60)

display(cs_final_position_summary.round(4))

print("Quantitative validation passed: True")
print("Career success interpretation complete: True")
print("Final findings stored: True")
print("Section 8 complete.")
print("Ready for Section 9: Final Results and Conclusions.")
