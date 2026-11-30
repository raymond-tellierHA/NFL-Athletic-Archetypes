# Section 2: Data Cleaning and Preprocessing
# Prepare the datasets for machine learning.


# ============================================================
# 2.1 - Create Working Copies
# ============================================================

combine_results_clean = combine_results.copy()
combine_tracking_clean = combine_tracking.copy()
players_clean = players.copy()
career_success_clean = career_success.copy()

cleaned_datasets = {
    "Combine Results": combine_results_clean,
    "Combine Tracking": combine_tracking_clean,
    "Players": players_clean,
    "Career Success": career_success_clean
}

print("Working copies created successfully.")


# ============================================================
# 2.2 - Identify and Remove Duplicate Records
# ============================================================

print("\nDUPLICATE RECORD VALIDATION")
print("-" * 60)

duplicate_summary = []

for name, df in cleaned_datasets.items():

    duplicate_count = df.duplicated().sum()

    df.drop_duplicates(inplace=True)

    duplicate_summary.append({
        "Dataset": name,
        "Duplicates Removed": duplicate_count,
        "Remaining Rows": len(df)
    })

display(pd.DataFrame(duplicate_summary))


# Validate unique identifiers in player-level datasets

player_level_datasets = {
    "Combine Results": combine_results_clean,
    "Players": players_clean,
    "Career Success": career_success_clean
}

identifier_summary = []

for name, df in player_level_datasets.items():

    identifier_summary.append({
        "Dataset": name,
        "Total Records": len(df),
        "Unique Players": df["nfl_id"].nunique(),
        "Missing IDs": df["nfl_id"].isna().sum(),
        "Duplicate IDs": df["nfl_id"].duplicated().sum()
    })

display(pd.DataFrame(identifier_summary))

for name, df in player_level_datasets.items():

    if df["nfl_id"].isna().any():
        raise ValueError(f"Missing player IDs in {name}")

    if df["nfl_id"].duplicated().any():
        raise ValueError(f"Duplicate player IDs in {name}")


# ============================================================
# 2.3 - Standardize Data Types
# ============================================================

print("\nDATA TYPE STANDARDIZATION")
print("-" * 60)

# Standardize player identifiers

for name, df in cleaned_datasets.items():

    df["nfl_id"] = pd.to_numeric(
        df["nfl_id"],
        errors="raise"
    ).astype("int64")

    if "draft_year" in df.columns:

        df["draft_year"] = pd.to_numeric(
            df["draft_year"],
            errors="raise"
        ).astype("int64")


# Convert birth dates to datetime

players_clean["birth_date"] = pd.to_datetime(
    players_clean["birth_date"],
    errors="coerce"
)


# Convert tracking timestamps to datetime

combine_tracking_clean["time"] = pd.to_datetime(
    combine_tracking_clean["time"],
    errors="coerce"
)


# Convert draft information to nullable integers
# Nullable integers preserve missing values

draft_columns = [
    "draft_round",
    "draft_pick_within_round",
    "draft_overall_pick"
]

for column in draft_columns:

    players_clean[column] = (
        players_clean[column].astype("Int64")
    )


# Standardize categorical values

combine_results_clean["combine_position"] = (
    combine_results_clean["combine_position"]
    .str.strip()
    .str.upper()
)

players_clean["nfl_position"] = (
    players_clean["nfl_position"]
    .str.strip()
    .str.upper()
)

tracking_categories = [
    "entity_type",
    "drill_type",
    "drill_name"
]

for column in tracking_categories:

    combine_tracking_clean[column] = (
        combine_tracking_clean[column]
        .str.strip()
        .str.upper()
    )


# Verify datetime conversions

print(
    "Invalid birth dates:",
    players_clean["birth_date"].isna().sum()
)

print(
    "Invalid tracking timestamps:",
    combine_tracking_clean["time"].isna().sum()
)

print("Data types standardized successfully.")


# ============================================================
# 2.4 - Validate Player Identifiers Across Datasets
# ============================================================

print("\nCROSS-DATASET PLAYER VALIDATION")
print("-" * 60)

reference_ids = set(combine_results_clean["nfl_id"])

matching_summary = []

for name, df in cleaned_datasets.items():

    dataset_ids = set(df["nfl_id"])

    matching_summary.append({
        "Dataset": name,
        "Unique Players": len(dataset_ids),
        "Matching Players": len(
            reference_ids.intersection(dataset_ids)
        ),
        "Missing Players": len(
            reference_ids - dataset_ids
        ),
        "Additional IDs": len(
            dataset_ids - reference_ids
        )
    })

player_matching_summary = pd.DataFrame(matching_summary)

display(player_matching_summary)


# ============================================================
# 2.5 - Validate Draft Years and Positions
# ============================================================

print("\nDRAFT YEAR AND POSITION VALIDATION")
print("-" * 60)

# Compare draft years between combine and player datasets

player_validation = combine_results_clean[
    ["nfl_id", "draft_year", "combine_position"]
].merge(
    players_clean[
        ["nfl_id", "draft_year", "nfl_position"]
    ],
    on="nfl_id",
    how="inner",
    suffixes=("_combine", "_player"),
    validate="one_to_one"
)

draft_year_mismatches = player_validation[
    player_validation["draft_year_combine"] !=
    player_validation["draft_year_player"]
]

print(
    "Draft year mismatches:",
    len(draft_year_mismatches)
)

if not draft_year_mismatches.empty:
    display(draft_year_mismatches)


# Compare combine and NFL position classifications

position_comparison = pd.crosstab(
    player_validation["combine_position"],
    player_validation["nfl_position"]
)

print("\nCombine Position vs. NFL Position:")
display(position_comparison)


# Validate expected combine position groups

expected_positions = {
    "DB", "DL", "OL", "WR", "TE"
}

actual_positions = set(
    combine_results_clean["combine_position"].dropna()
)

unexpected_positions = (
    actual_positions - expected_positions
)

print(
    "Unexpected combine positions:",
    unexpected_positions
)


# Player distribution by combine position

position_distribution = (
    combine_results_clean["combine_position"]
    .value_counts()
    .rename_axis("Position")
    .reset_index(name="Players")
)

display(position_distribution)


# Player distribution by draft year and position

draft_position_distribution = pd.crosstab(
    combine_results_clean["combine_position"],
    combine_results_clean["draft_year"]
)

print("\nPlayer Distribution by Position and Draft Year:")
display(draft_position_distribution)


# ============================================================
# 2.6 - Filter Combine Tracking Entities
# ============================================================

print("\nTRACKING ENTITY VALIDATION")
print("-" * 60)

print("Original tracking entity distribution:")

display(
    combine_tracking_clean["entity_type"].value_counts()
)

tracking_rows_before = len(combine_tracking_clean)

# Retain only player tracking observations

combine_tracking_clean = combine_tracking_clean[
    combine_tracking_clean["entity_type"] == "PLAYER"
].copy()

tracking_rows_after = len(combine_tracking_clean)

# Update cleaned dataset dictionary

cleaned_datasets["Combine Tracking"] = (
    combine_tracking_clean
)

print(f"Original tracking rows: {tracking_rows_before:,}")
print(f"Retained player rows: {tracking_rows_after:,}")

print(
    f"Non-player rows removed: "
    f"{tracking_rows_before - tracking_rows_after:,}"
)

print(
    "Unique tracked players:",
    combine_tracking_clean["nfl_id"].nunique()
)


# Verify player coverage after filtering

tracked_ids = set(combine_tracking_clean["nfl_id"])

print(
    "Players without tracking observations:",
    len(reference_ids - tracked_ids)
)

print(
    "Tracking IDs absent from combine results:",
    len(tracked_ids - reference_ids)
)


# Validate tracking draft years against combine results

tracking_year_validation = (
    combine_tracking_clean[
        ["nfl_id", "draft_year"]
    ]
    .drop_duplicates()
    .merge(
        combine_results_clean[
            ["nfl_id", "draft_year"]
        ],
        on="nfl_id",
        how="left",
        suffixes=("_tracking", "_combine"),
        validate="many_to_one"
    )
)

tracking_year_mismatches = tracking_year_validation[
    tracking_year_validation["draft_year_tracking"] !=
    tracking_year_validation["draft_year_combine"]
]

print(
    "Tracking draft year mismatches:",
    len(tracking_year_mismatches)
)


# ============================================================
# 2.7 - Identify Invalid Measurements and Outliers
# ============================================================

print("\nMEASUREMENT VALIDATION")
print("-" * 60)

combine_measurement_columns = [
    "combine_height",
    "combine_weight",
    "hand_size",
    "arm_length",
    "wing_span",
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
    "bench_reps"
]

measurement_validation = []

for column in combine_measurement_columns:

    values = combine_results_clean[column]

    measurement_validation.append({
        "Feature": column,
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Mean": values.mean(),
        "Missing Values": values.isna().sum(),
        "Negative Values": (values < 0).sum(),
        "Zero Values": (values == 0).sum()
    })

measurement_validation = pd.DataFrame(
    measurement_validation
)

display(measurement_validation.round(3))


# Validate tracking measurements

tracking_measurement_columns = [
    "x", "y", "s", "a", "dis", "dir"
]

tracking_validation = []

for column in tracking_measurement_columns:

    values = combine_tracking_clean[column]

    tracking_validation.append({
        "Feature": column,
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Mean": values.mean(),
        "Missing Values": values.isna().sum(),
        "Infinite Values": np.isinf(values).sum()
    })

display(
    pd.DataFrame(tracking_validation).round(3)
)


# Identify potentially invalid tracking measurements

tracking_flags = {
    "Negative Speed": (
        combine_tracking_clean["s"] < 0
    ).sum(),

    "Negative Distance": (
        combine_tracking_clean["dis"] < 0
    ).sum(),

    "Direction Outside Valid Range": (
        (combine_tracking_clean["dir"] < 0) |
        (combine_tracking_clean["dir"] >= 360)
    ).sum()
}

print("\nTracking Measurement Flags:")

display(
    pd.Series(
        tracking_flags,
        name="Flagged Observations"
    ).to_frame()
)


# Validate career success statistics

career_columns = [
    column for column in career_success_clean.columns
    if column != "nfl_id"
]

career_validation = []

for column in career_columns:

    career_validation.append({
        "Feature": column,
        "Minimum": career_success_clean[column].min(),
        "Maximum": career_success_clean[column].max(),
        "Negative Values": (
            career_success_clean[column] < 0
        ).sum()
    })

print("\nCareer Success Validation:")

display(pd.DataFrame(career_validation))


# Games started should not exceed games active

invalid_game_counts = career_success_clean[
    career_success_clean["career_games_started"] >
    career_success_clean["career_games_active"]
]

print(
    "Players with more starts than active games:",
    len(invalid_game_counts)
)


# Identify potential outliers using the IQR method
# Evaluate within position groups
# Flag only; do not automatically remove observations

outlier_summary = []

for position, group in combine_results_clean.groupby(
    "combine_position"
):

    for column in combine_measurement_columns:

        values = group[column].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = (
            (values < lower_bound) |
            (values > upper_bound)
        ).sum()

        outlier_summary.append({
            "Position": position,
            "Feature": column,
            "Observations": len(values),
            "Potential Outliers": outlier_count,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound
        })

outlier_summary = pd.DataFrame(outlier_summary)

print("\nPotential Outliers by Position:")

display(
    outlier_summary[
        outlier_summary["Potential Outliers"] > 0
    ].round(3)
)

print("Potential outliers retained for further analysis.")


# ============================================================
# 2.8 - Analyze Missing Values
# ============================================================

print("\nMISSING VALUE ANALYSIS")
print("-" * 60)

# Overall combine feature missingness

combine_missing_summary = pd.DataFrame({
    "Missing Values": (
        combine_results_clean.isna().sum()
    ),
    "Missing (%)": (
        combine_results_clean.isna().mean() * 100
    )
})

combine_missing_summary = (
    combine_missing_summary
    .sort_values("Missing (%)", ascending=False)
)

print("Overall Combine Missing Values:")

display(combine_missing_summary.round(2))


# Missing values by position

missing_by_position = (
    combine_results_clean
    .groupby("combine_position")[
        combine_measurement_columns
    ]
    .agg(lambda x: x.isna().mean() * 100)
)

print("\nMissing Values by Position (%):")

display(missing_by_position.round(2))


# Missing values by draft year

missing_by_year = (
    combine_results_clean
    .groupby("draft_year")[
        combine_measurement_columns
    ]
    .agg(lambda x: x.isna().mean() * 100)
)

print("\nMissing Values by Draft Year (%):")

display(missing_by_year.round(2))


# Preliminary missing-value threshold
# Flag features only; do not remove them yet

MISSING_VALUE_THRESHOLD = 0.50

high_missing_features = (
    combine_missing_summary[
        combine_missing_summary["Missing (%)"] >
        MISSING_VALUE_THRESHOLD * 100
    ]
)

print("\nFeatures Exceeding 50% Missing Values:")

display(high_missing_features.round(2))


# Analyze missing draft information

draft_information_summary = pd.DataFrame({
    "Missing Values": (
        players_clean[draft_columns].isna().sum()
    ),
    "Missing (%)": (
        players_clean[draft_columns].isna().mean() * 100
    )
})

print("\nMissing Draft Information:")

display(draft_information_summary.round(2))


# Determine whether draft fields are consistently missing

draft_missing_count = (
    players_clean[draft_columns].isna().sum(axis=1)
)

print(
    "Players with all draft fields available:",
    (draft_missing_count == 0).sum()
)

print(
    "Players with all draft fields missing:",
    (draft_missing_count == len(draft_columns)).sum()
)

print(
    "Players with partially missing draft fields:",
    (
        (draft_missing_count > 0) &
        (draft_missing_count < len(draft_columns))
    ).sum()
)


# Visualize missing values by position

plt.figure(figsize=(14, 5))

sns.heatmap(
    missing_by_position,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    cbar_kws={"label": "Missing Values (%)"}
)

plt.title("Combine Measurement Missingness by Position")
plt.xlabel("Combine Measurement")
plt.ylabel("Position")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


# Visualize missing values by draft year

plt.figure(figsize=(14, 4))

sns.heatmap(
    missing_by_year,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    cbar_kws={"label": "Missing Values (%)"}
)

plt.title("Combine Measurement Missingness by Draft Year")
plt.xlabel("Combine Measurement")
plt.ylabel("Draft Year")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


# ============================================================
# 2.9 - Validate Tracking Timestamps and Drill Coverage
# ============================================================

print("\nTRACKING TIMESTAMP VALIDATION")
print("-" * 60)

# Define drill attempt identifiers

tracking_group_columns = [
    "nfl_id",
    "draft_year",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt"
]


# Sort tracking observations chronologically

combine_tracking_clean = (
    combine_tracking_clean
    .sort_values(tracking_group_columns + ["time"])
    .reset_index(drop=True)
)

cleaned_datasets["Combine Tracking"] = (
    combine_tracking_clean
)


# Identify duplicate timestamps within drill attempts

duplicate_timestamps = (
    combine_tracking_clean.duplicated(
        subset=tracking_group_columns + ["time"]
    ).sum()
)

print(
    "Duplicate timestamps within drill attempts:",
    duplicate_timestamps
)


# Calculate time differences between observations

combine_tracking_clean["time_delta"] = (
    combine_tracking_clean
    .groupby(tracking_group_columns)["time"]
    .diff()
    .dt.total_seconds()
)


# Inspect observation intervals

valid_intervals = (
    combine_tracking_clean["time_delta"].dropna()
)

print("\nTracking Interval Statistics:")

display(valid_intervals.describe().to_frame())


# Verify expected 0.1-second sampling intervals

expected_interval = 0.1

regular_intervals = np.isclose(
    valid_intervals,
    expected_interval,
    atol=0.001,
    rtol=0
)

regular_interval_count = regular_intervals.sum()

irregular_interval_count = (
    len(valid_intervals) - regular_interval_count
)

print(f"Total measured intervals: {len(valid_intervals):,}")

print(
    f"Regular 0.1-second intervals: "
    f"{regular_interval_count:,}"
)

print(
    f"Irregular intervals: "
    f"{irregular_interval_count:,}"
)

if len(valid_intervals) > 0:

    print(
        f"Regular interval percentage: "
        f"{regular_intervals.mean() * 100:.2f}%"
    )


# Identify available drill types

print("\nTracking Drill Types:")

display(
    combine_tracking_clean["drill_type"].value_counts()
)


# Calculate drill coverage

drill_coverage = (
    combine_tracking_clean
    .groupby(["drill_type", "drill_name"])
    .agg(
        Unique_Players=("nfl_id", "nunique"),
        Tracking_Observations=("nfl_id", "size")
    )
    .reset_index()
    .sort_values("Unique_Players", ascending=False)
)

print("\nDrill Coverage:")

display(drill_coverage)


# Calculate number of distinct drill attempts

drill_attempts = (
    combine_tracking_clean[tracking_group_columns]
    .drop_duplicates()
)

print(
    "Total distinct player drill attempts:",
    len(drill_attempts)
)


# Calculate drill attempts per player

attempts_per_player = (
    drill_attempts
    .groupby("nfl_id")
    .size()
)

print("\nDrill Attempts per Player:")

display(attempts_per_player.describe().to_frame())


# Calculate drill coverage by position and drill type

tracking_position_data = (
    combine_tracking_clean[
        ["nfl_id", "drill_type", "drill_name"]
    ]
    .drop_duplicates()
    .merge(
        combine_results_clean[
            ["nfl_id", "combine_position"]
        ],
        on="nfl_id",
        how="left",
        validate="many_to_one"
    )
)

drill_coverage_by_position = pd.crosstab(
    tracking_position_data["combine_position"],
    [
        tracking_position_data["drill_type"],
        tracking_position_data["drill_name"]
    ]
)

print("\nDrill Coverage by Position:")

display(drill_coverage_by_position)

# Calculate percentage of players completing each drill

position_counts = (
    combine_results_clean["combine_position"]
    .value_counts()
)

drill_coverage_pct = (
    drill_coverage_by_position
    .div(position_counts, axis=0) * 100
)

print("\nDrill Coverage by Position (%):")

display(drill_coverage_pct.round(2))

preprocessing_results["drill_coverage_pct"] = (
    drill_coverage_pct
)


# ============================================================
# 2.10 - Generate Data Cleaning Summary
# ============================================================

print("\nFINAL DATA CLEANING SUMMARY")
print("-" * 60)

cleaning_summary = []

for name, df in cleaned_datasets.items():

    original_df = datasets[name]

    cleaning_summary.append({
        "Dataset": name,
        "Original Rows": len(original_df),
        "Cleaned Rows": len(df),
        "Rows Removed": len(original_df) - len(df),
        "Original Columns": original_df.shape[1],
        "Cleaned Columns": df.shape[1],
        "Missing Values": df.isna().sum().sum(),
        "Duplicate Rows": df.duplicated().sum(),
        "Unique Players": df["nfl_id"].nunique(),
        "Memory (MB)": round(
            df.memory_usage(deep=True).sum() /
            (1024 ** 2), 2
        )
    })

cleaning_summary = pd.DataFrame(cleaning_summary)

display(cleaning_summary)


# Store preprocessing results for later sections

preprocessing_results["cleaning_summary"] = (
    cleaning_summary
)

preprocessing_results["player_matching"] = (
    player_matching_summary
)

preprocessing_results["position_distribution"] = (
    position_distribution
)

preprocessing_results["position_comparison"] = (
    position_comparison
)

preprocessing_results["measurement_validation"] = (
    measurement_validation
)

preprocessing_results["outlier_summary"] = (
    outlier_summary
)

preprocessing_results["missing_summary"] = (
    combine_missing_summary
)

preprocessing_results["missing_by_position"] = (
    missing_by_position
)

preprocessing_results["missing_by_year"] = (
    missing_by_year
)

preprocessing_results["high_missing_features"] = (
    high_missing_features
)

preprocessing_results["drill_coverage"] = (
    drill_coverage
)

preprocessing_results["drill_coverage_by_position"] = (
    drill_coverage_by_position
)

preprocessing_results["tracking_interval_summary"] = (
    valid_intervals.describe()
)

print("\nPreprocessing results stored successfully.")


# Validate expected missing time_delta values

expected_missing = len(drill_attempts)

actual_missing = (
    combine_tracking_clean["time_delta"].isna().sum()
)

print("\nTracking Missing Value Validation")

print("Expected missing intervals:", expected_missing)
print("Actual missing intervals:", actual_missing)

assert actual_missing == expected_missing, (
    "Unexpected missing tracking intervals detected."
)

assert (
    combine_tracking_clean
    .drop(columns=["time_delta"])
    .isna()
    .sum()
    .sum() == 0
), "Unexpected missing tracking measurements detected."

print("All missing tracking intervals are expected.")
print("Section 2 completed successfully.")