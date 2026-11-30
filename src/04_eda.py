# Section 4: Exploratory Data Analysis
# Investigate player characteristics, feature distributions,
# missingness, correlations, and potential feature redundancy.


# ============================================================
# 4.1 - EDA Initialization
# ============================================================

eda_features = combined_player_features.copy()

eda_results = {}

# Preliminary exploratory thresholds

EDA_MIN_COVERAGE = 80
EDA_CORRELATION_THRESHOLD = 0.90
EDA_MIN_PAIRED_OBSERVATIONS = 20
EDA_IQR_MULTIPLIER = 1.5

# Maximum number of features in selected visualizations

EDA_MAX_TRACKING_PLOTS = 6
EDA_MAX_CORRELATION_FEATURES = 20

# Identify position groups

eda_positions = sorted(
    eda_features["combine_position"].unique()
)

# Validate input dataset

assert eda_features["nfl_id"].is_unique

assert len(eda_features) == len(combined_player_features)

assert all(
    column in eda_features.columns
    for column in all_athletic_feature_columns
)

print("EDA INITIALIZATION")
print("-" * 60)

print(f"Players: {len(eda_features):,}")
print(f"Dataset columns: {eda_features.shape[1]}")
print(f"Traditional features: {len(traditional_feature_columns)}")
print(f"Tracking features: {len(tracking_feature_columns)}")
print(f"Position groups: {eda_positions}")

print("\nExploratory Parameters:")

display(pd.DataFrame({
    "Parameter": [
        "Minimum Feature Coverage (%)",
        "High Correlation Threshold",
        "Minimum Paired Observations",
        "IQR Multiplier"
    ],
    "Value": [
        EDA_MIN_COVERAGE,
        EDA_CORRELATION_THRESHOLD,
        EDA_MIN_PAIRED_OBSERVATIONS,
        EDA_IQR_MULTIPLIER
    ]
}))

# ============================================================
# 4.2 - Player Population Analysis
# ============================================================

print("\nPLAYER POPULATION ANALYSIS")
print("-" * 60)

# Player distribution by position

eda_position_counts = (
    eda_features["combine_position"]
    .value_counts()
    .sort_index()
    .rename("Players")
    .to_frame()
)

eda_position_counts["Percentage"] = (
    eda_position_counts["Players"]
    / len(eda_features) * 100
).round(2)

print("\nPlayer Distribution by Position:")

display(eda_position_counts)

# Player distribution by draft year

eda_year_counts = (
    eda_features["draft_year"]
    .value_counts()
    .sort_index()
    .rename("Players")
    .to_frame()
)

print("\nPlayer Distribution by Draft Year:")

display(eda_year_counts)

# Combined position and draft year distribution

eda_position_year_counts = pd.crosstab(
    eda_features["combine_position"],
    eda_features["draft_year"]
)

print("\nPlayer Distribution by Position and Draft Year:")

display(eda_position_year_counts)

# Position distribution visualization

plt.figure(figsize=(9, 5))

sns.countplot(
    data=eda_features,
    x="combine_position",
    order=eda_positions
)

plt.title("Player Distribution by Combine Position")
plt.xlabel("Combine Position")
plt.ylabel("Number of Players")
plt.tight_layout()
plt.show()

# Draft year distribution visualization

plt.figure(figsize=(8, 5))

sns.countplot(
    data=eda_features,
    x="draft_year"
)

plt.title("Player Distribution by Draft Year")
plt.xlabel("Draft Year")
plt.ylabel("Number of Players")
plt.tight_layout()
plt.show()

# Combined position and year visualization

eda_position_year_counts.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Player Distribution by Position and Draft Year")
plt.xlabel("Combine Position")
plt.ylabel("Number of Players")
plt.xticks(rotation=0)
plt.legend(title="Draft Year")
plt.tight_layout()
plt.show()

# ============================================================
# 4.3 - Traditional Feature Missingness
# ============================================================

print("\nTRADITIONAL FEATURE MISSINGNESS")
print("-" * 60)

eda_traditional_missingness = pd.DataFrame({
    "Available Values": (
        eda_features[traditional_feature_columns]
        .notna().sum()
    ),

    "Missing Values": (
        eda_features[traditional_feature_columns]
        .isna().sum()
    ),

    "Missing (%)": (
        eda_features[traditional_feature_columns]
        .isna().mean() * 100
    )
}).sort_values(
    "Missing (%)",
    ascending=False
)

display(eda_traditional_missingness.round(2))

# Missingness by position

eda_traditional_missing_position = (
    eda_features
    .groupby("combine_position")[traditional_feature_columns]
    .agg(lambda x: x.isna().mean() * 100)
)

# Missingness by draft year

eda_traditional_missing_year = (
    eda_features
    .groupby("draft_year")[traditional_feature_columns]
    .agg(lambda x: x.isna().mean() * 100)
)

print("\nTraditional Feature Missingness by Position (%):")

display(eda_traditional_missing_position.round(2))

print("\nTraditional Feature Missingness by Draft Year (%):")

display(eda_traditional_missing_year.round(2))

# Overall missingness visualization

plt.figure(figsize=(10, 6))

eda_traditional_missingness["Missing (%)"].sort_values().plot(
    kind="barh"
)

plt.title("Traditional Combine Feature Missingness")
plt.xlabel("Missing Values (%)")
plt.ylabel("Feature")
plt.xlim(0, 100)
plt.tight_layout()
plt.show()

# Position-specific missingness

plt.figure(figsize=(15, 5))

sns.heatmap(
    eda_traditional_missing_position,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=0,
    vmax=100
)

plt.title("Traditional Feature Missingness by Position")
plt.xlabel("Combine Feature")
plt.ylabel("Position")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Draft year missingness

plt.figure(figsize=(15, 4))

sns.heatmap(
    eda_traditional_missing_year,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    vmin=0,
    vmax=100
)

plt.title("Traditional Feature Missingness by Draft Year")
plt.xlabel("Combine Feature")
plt.ylabel("Draft Year")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# ============================================================
# 4.4 - Tracking Feature Missingness
# ============================================================

print("\nTRACKING FEATURE MISSINGNESS")
print("-" * 60)

# Overall tracking feature availability

eda_tracking_missingness = pd.DataFrame({
    "Available Values": (
        eda_features[tracking_feature_columns]
        .notna().sum()
    ),

    "Missing Values": (
        eda_features[tracking_feature_columns]
        .isna().sum()
    ),

    "Coverage (%)": (
        eda_features[tracking_feature_columns]
        .notna().mean() * 100
    )
})

eda_tracking_missingness = (
    eda_tracking_missingness
    .reset_index()
    .rename(columns={"index": "column_name"})
    .merge(
        tracking_feature_catalog,
        on="column_name",
        validate="one_to_one"
    )
)

print("\nHighest Overall Coverage Tracking Features:")

display(
    eda_tracking_missingness
    .sort_values("Coverage (%)", ascending=False)
    .head(15)
    .round(2)
)

# Tracking coverage by position

eda_tracking_coverage_position = (
    eda_features
    .groupby("combine_position")[tracking_feature_columns]
    .agg(lambda x: x.notna().mean() * 100)
)

# Tracking coverage by draft year

eda_tracking_coverage_year = (
    eda_features
    .groupby("draft_year")[tracking_feature_columns]
    .agg(lambda x: x.notna().mean() * 100)
)

# Tracking coverage by position and draft year

eda_tracking_coverage_position_year = (
    eda_features
    .groupby(["combine_position", "draft_year"])[
        tracking_feature_columns
    ]
    .agg(lambda x: x.notna().mean() * 100)
)

# Convert position coverage to long format

eda_tracking_coverage_long = (
    eda_tracking_coverage_position
    .reset_index()
    .melt(
        id_vars="combine_position",
        var_name="column_name",
        value_name="coverage_pct"
    )
    .merge(
        tracking_feature_catalog,
        on="column_name",
        validate="many_to_one"
    )
)

# Identify drill-level participation using player-drill records

eda_drill_participation = (
    player_drill_features[
        ["nfl_id", "drill_type", "drill_name"]
    ]
    .drop_duplicates()
    .merge(
        eda_features[["nfl_id", "combine_position"]],
        on="nfl_id",
        validate="many_to_one"
    )
)

eda_drill_participation = (
    eda_drill_participation
    .groupby([
        "combine_position",
        "drill_type",
        "drill_name"
    ])["nfl_id"]
    .nunique()
    .rename("participating_players")
    .reset_index()
)

# Attach participation counts to feature coverage

eda_tracking_coverage_long = (
    eda_tracking_coverage_long.merge(
        eda_drill_participation,
        on=[
            "combine_position",
            "drill_type",
            "drill_name"
        ],
        how="left",
        validate="many_to_one"
    )
)

eda_tracking_coverage_long["participating_players"] = (
    eda_tracking_coverage_long["participating_players"]
    .fillna(0)
    .astype(int)
)

# Classify observed coverage patterns

eda_tracking_coverage_long["coverage_category"] = np.select(
    [
        eda_tracking_coverage_long["participating_players"] == 0,

        eda_tracking_coverage_long["coverage_pct"] == 0,

        eda_tracking_coverage_long["coverage_pct"] == 100,

        eda_tracking_coverage_long["coverage_pct"] >= EDA_MIN_COVERAGE
    ],

    [
        "No Observed Drill Participation",
        "Unavailable Measurement",
        "Complete Coverage",
        "High Coverage"
    ],

    default="Partial Coverage"
)

# Summarize coverage patterns

eda_tracking_coverage_categories = pd.crosstab(
    eda_tracking_coverage_long["combine_position"],
    eda_tracking_coverage_long["coverage_category"]
)

print("\nTracking Feature Coverage Categories:")

display(eda_tracking_coverage_categories)

# Coverage by movement characteristic among observed drills

eda_observed_drill_features = (
    eda_tracking_coverage_long[
        eda_tracking_coverage_long["participating_players"] > 0
    ]
)

eda_movement_coverage = (
    eda_observed_drill_features
    .groupby(["combine_position", "feature"])[
        "coverage_pct"
    ]
    .mean()
    .unstack()
)

print("\nAverage Coverage by Movement Characteristic:")

display(eda_movement_coverage.round(2))

# Compare coverage thresholds

eda_coverage_threshold_summary = pd.DataFrame({
    f"{threshold}% Coverage": (
        eda_tracking_coverage_position >= threshold
    ).sum(axis=1)

    for threshold in COVERAGE_THRESHOLDS
})

print("\nAvailable Tracking Features by Coverage Threshold:")

display(eda_coverage_threshold_summary)

# Visualize coverage categories

eda_tracking_coverage_categories.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Tracking Feature Coverage Categories by Position")
plt.xlabel("Combine Position")
plt.ylabel("Number of Features")
plt.xticks(rotation=0)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

# Visualize coverage thresholds

plt.figure(figsize=(10, 5))

sns.heatmap(
    eda_coverage_threshold_summary,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Available Tracking Features by Coverage Threshold")
plt.xlabel("Minimum Coverage")
plt.ylabel("Combine Position")
plt.tight_layout()
plt.show()

# Visualize movement characteristic coverage

plt.figure(figsize=(17, 5))

sns.heatmap(
    eda_movement_coverage,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100
)

plt.title("Movement Feature Coverage Among Observed Drills")
plt.xlabel("Movement Characteristic")
plt.ylabel("Combine Position")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# ============================================================
# 4.5 - Descriptive Statistics
# ============================================================

print("\nDESCRIPTIVE STATISTICS")
print("-" * 60)


def calculate_feature_statistics(data, feature_columns):

    numeric_data = data[feature_columns]

    summary = numeric_data.describe().T

    summary["median"] = numeric_data.median()

    summary["variance"] = numeric_data.var()

    summary["skewness"] = numeric_data.skew()

    summary["missing_count"] = numeric_data.isna().sum()

    summary["missing_pct"] = (
        numeric_data.isna().mean() * 100
    )

    summary["coverage_pct"] = (
        numeric_data.notna().mean() * 100
    )

    summary["unique_values"] = numeric_data.nunique()

    summary["iqr"] = (
        summary["75%"] - summary["25%"]
    )

    return summary


# Overall descriptive statistics

eda_all_feature_statistics = calculate_feature_statistics(
    eda_features,
    all_athletic_feature_columns
)

# Traditional feature statistics

eda_traditional_statistics = (
    eda_all_feature_statistics.loc[
        traditional_feature_columns
    ]
)

print("\nTraditional Combine Feature Statistics:")

display(eda_traditional_statistics.round(3))

# Tracking feature statistics

eda_tracking_statistics = (
    eda_all_feature_statistics.loc[
        tracking_feature_columns
    ]
)

print("\nTracking Feature Statistics (First 15 Features):")

display(eda_tracking_statistics.head(15).round(3))

# Position-specific statistics

eda_position_statistics = {}

for position in eda_positions:

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    eda_position_statistics[position] = (
        calculate_feature_statistics(
            position_data,
            all_athletic_feature_columns
        )
    )

    print(f"\n{position} Traditional Feature Statistics:")

    display(
        eda_position_statistics[position]
        .loc[traditional_feature_columns]
        .round(3)
    )

print("\nDescriptive statistics calculated successfully.")

# ============================================================
# 4.6 - Traditional Feature Distributions
# ============================================================

print("\nTRADITIONAL FEATURE DISTRIBUTIONS")
print("-" * 60)

# Histograms

fig, axes = plt.subplots(
    4, 3,
    figsize=(16, 15)
)

axes = axes.flatten()

for ax, feature in zip(
    axes,
    traditional_feature_columns
):

    sns.histplot(
        data=eda_features,
        x=feature,
        bins=20,
        kde=True,
        ax=ax
    )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel("")
    ax.set_ylabel("Frequency")

fig.suptitle(
    "Traditional Combine Feature Distributions",
    fontsize=16
)

plt.tight_layout()
plt.show()

# Position-specific boxplots

fig, axes = plt.subplots(
    4, 3,
    figsize=(16, 15)
)

axes = axes.flatten()

for ax, feature in zip(
    axes,
    traditional_feature_columns
):

    sns.boxplot(
        data=eda_features,
        x="combine_position",
        y=feature,
        order=eda_positions,
        ax=ax
    )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel("Position")
    ax.set_ylabel("")

fig.suptitle(
    "Traditional Combine Measurements by Position",
    fontsize=16
)

plt.tight_layout()
plt.show()


# Position-specific outlier identification function

def identify_feature_outliers(
    data,
    feature_columns,
    multiplier=1.5
):

    records = []

    for feature in feature_columns:

        values = data[feature].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        outlier_mask = (
            (values < lower_bound) |
            (values > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())

        records.append({
            "Feature": feature,
            "Observations": len(values),
            "Potential Outliers": outlier_count,
            "Outlier (%)": (
                outlier_count / len(values) * 100
            ),
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound
        })

    return pd.DataFrame(records)


# Identify traditional feature outliers

eda_traditional_outliers = []

for position in eda_positions:

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    position_outliers = identify_feature_outliers(
        position_data,
        traditional_feature_columns,
        EDA_IQR_MULTIPLIER
    )

    position_outliers.insert(
        0,
        "Position",
        position
    )

    eda_traditional_outliers.append(position_outliers)

eda_traditional_outliers = pd.concat(
    eda_traditional_outliers,
    ignore_index=True
)

print("\nPotential Traditional Feature Outliers:")

display(
    eda_traditional_outliers[
        eda_traditional_outliers["Potential Outliers"] > 0
    ].round(3)
)

print("\nPotential outliers retained for subsequent analysis.")

# ============================================================
# 4.7 - Position-Specific Tracking Analysis
# ============================================================

print("\nPOSITION-SPECIFIC TRACKING ANALYSIS")
print("-" * 60)

# Representative movement characteristics

eda_representative_metrics = [
    "max_speed",
    "max_acceleration",
    "max_deceleration",
    "total_distance",
    "path_efficiency",
    "direction_change_rate"
]

eda_eligible_tracking_features = {}

eda_representative_tracking_features = {}

eda_tracking_outliers = []

for position in eda_positions:

    print(f"\nPOSITION: {position}")
    print("-" * 40)

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    # Identify high-coverage features

    position_coverage = (
        eda_tracking_coverage_long[
            (
                eda_tracking_coverage_long[
                    "combine_position"
                ] == position
            ) &
            (
                eda_tracking_coverage_long[
                    "coverage_pct"
                ] >= EDA_MIN_COVERAGE
            )
        ]
        .sort_values(
            ["coverage_pct", "column_name"],
            ascending=[False, True]
        )
    )

    eligible_columns = (
        position_coverage["column_name"].tolist()
    )

    eda_eligible_tracking_features[position] = (
        eligible_columns
    )

    print(f"Players: {len(position_data)}")

    print(
        f"Tracking features with at least "
        f"{EDA_MIN_COVERAGE}% coverage: "
        f"{len(eligible_columns)}"
    )

    if not eligible_columns:
        continue

    # Select a high-coverage position-specific drill

    position_skill_features = position_coverage[
        position_coverage["drill_type"] ==
        f"SKILL_DRILLS_{position}"
    ]

    if position_skill_features.empty:

        position_skill_features = position_coverage

    selected_drill = position_skill_features.iloc[0]

    selected_features = position_skill_features[
        (
            position_skill_features["drill_type"] ==
            selected_drill["drill_type"]
        ) &
        (
            position_skill_features["drill_name"] ==
            selected_drill["drill_name"]
        ) &
        (
            position_skill_features["feature"].isin(
                eda_representative_metrics
            )
        )
    ].head(EDA_MAX_TRACKING_PLOTS)

    representative_columns = (
        selected_features["column_name"].tolist()
    )

    eda_representative_tracking_features[position] = (
        representative_columns
    )

    print("\nRepresentative Tracking Features:")

    display(
        selected_features[
            [
                "drill_name",
                "feature",
                "coverage_pct"
            ]
        ].round(2)
    )

    # Descriptive statistics for eligible tracking features

    print("\nHighest Coverage Tracking Feature Statistics:")

    display(
        eda_position_statistics[position]
        .loc[eligible_columns]
        .head(15)
        .round(3)
    )

    # Identify potential tracking outliers

    position_outliers = identify_feature_outliers(
        position_data,
        eligible_columns,
        EDA_IQR_MULTIPLIER
    )

    if not position_outliers.empty:

        position_outliers.insert(
            0,
            "Position",
            position
        )

        eda_tracking_outliers.append(position_outliers)

    # Representative tracking distributions

    if representative_columns:

        fig, axes = plt.subplots(
            len(representative_columns),
            2,
            figsize=(
                12,
                3 * len(representative_columns)
            ),
            squeeze=False
        )

        for i, feature in enumerate(
            representative_columns
        ):

            metric_name = feature.split("__")[-1]

            sns.histplot(
                data=position_data,
                x=feature,
                bins=15,
                kde=True,
                ax=axes[i, 0]
            )

            sns.boxplot(
                data=position_data,
                x=feature,
                ax=axes[i, 1]
            )

            axes[i, 0].set_title(
                metric_name.replace("_", " ").title()
            )

            axes[i, 1].set_title(
                metric_name.replace("_", " ").title()
            )

            axes[i, 0].set_xlabel("")
            axes[i, 1].set_xlabel("")

        fig.suptitle(
            f"{position}: {selected_drill['drill_name']}",
            fontsize=14
        )

        plt.tight_layout()
        plt.show()

# Consolidate tracking outlier results

eda_tracking_outliers = (
    pd.concat(
        eda_tracking_outliers,
        ignore_index=True
    )
    if eda_tracking_outliers
    else pd.DataFrame()
)

if not eda_tracking_outliers.empty:

    print("\nTracking Features with Most Potential Outliers:")

    display(
        eda_tracking_outliers
        .sort_values(
            "Outlier (%)",
            ascending=False
        )
        .head(20)
        .round(3)
    )

# ============================================================
# 4.8 - Drill Duration Analysis
# ============================================================

print("\nDRILL DURATION ANALYSIS")
print("-" * 60)

eda_attempt_data = attempt_features.merge(
    eda_features[
        ["nfl_id", "combine_position"]
    ],
    on="nfl_id",
    validate="many_to_one"
)

# Duration statistics by position and drill

eda_drill_duration_statistics = (
    eda_attempt_data
    .groupby([
        "combine_position",
        "drill_type",
        "drill_name"
    ])["drill_duration"]
    .agg([
        "count",
        "mean",
        "median",
        "std",
        "min",
        "max"
    ])
    .reset_index()
)

# Relative duration variability

eda_drill_duration_statistics["duration_cv"] = (
    eda_drill_duration_statistics["std"]
    / eda_drill_duration_statistics["mean"]
)

print("\nDrill Duration Statistics:")

display(
    eda_drill_duration_statistics.round(3)
)

print("\nDrills with Highest Relative Duration Variability:")

display(
    eda_drill_duration_statistics[
        eda_drill_duration_statistics["count"] >= 10
    ]
    .sort_values(
        "duration_cv",
        ascending=False
    )
    .head(15)
    .round(3)
)

# Identify potential duration outliers within drills

duration_group_columns = [
    "combine_position",
    "drill_type",
    "drill_name"
]

duration_groups = eda_attempt_data.groupby(
    duration_group_columns
)["drill_duration"]

duration_q1 = duration_groups.transform(
    lambda x: x.quantile(0.25)
)

duration_q3 = duration_groups.transform(
    lambda x: x.quantile(0.75)
)

duration_iqr = duration_q3 - duration_q1

duration_group_size = duration_groups.transform("count")

eda_attempt_data["duration_outlier"] = (
    (
        (
            eda_attempt_data["drill_duration"] <
            duration_q1 - EDA_IQR_MULTIPLIER * duration_iqr
        ) |
        (
            eda_attempt_data["drill_duration"] >
            duration_q3 + EDA_IQR_MULTIPLIER * duration_iqr
        )
    ) &
    (duration_group_size >= 10) &
    (duration_iqr > 0)
)

eda_duration_outliers = (
    eda_attempt_data[
        eda_attempt_data["duration_outlier"]
    ]
)

print(
    "\nPotential drill duration outliers:",
    len(eda_duration_outliers)
)

# Visualize common drills within each position

for position in eda_positions:

    position_attempts = eda_attempt_data[
        eda_attempt_data["combine_position"] == position
    ].copy()

    position_attempts["drill_label"] = (
        position_attempts["drill_type"] +
        " | " +
        position_attempts["drill_name"]
    )

    common_drills = (
        position_attempts["drill_label"]
        .value_counts()
        .head(6)
        .index
    )

    plot_data = position_attempts[
        position_attempts["drill_label"].isin(
            common_drills
        )
    ]

    plt.figure(figsize=(13, 5))

    sns.boxplot(
        data=plot_data,
        x="drill_duration",
        y="drill_label",
        order=common_drills
    )

    plt.title(f"{position}: Common Drill Recording Durations")
    plt.xlabel("Recording Duration (Seconds)")
    plt.ylabel("Drill")
    plt.tight_layout()
    plt.show()

print("\nDuration outliers retained for further investigation.")

# ============================================================
# 4.9 - Correlation and Feature Redundancy
# ============================================================

print("\nCORRELATION AND FEATURE REDUNDANCY")
print("-" * 60)

eda_traditional_correlations = {}
eda_tracking_correlations = {}
eda_combined_correlations = {}
eda_paired_observation_counts = {}

eda_high_correlation_pairs = []


def calculate_correlation_analysis(
    data,
    feature_columns,
    min_observations=20
):

    numeric_data = data[feature_columns]

    # Calculate number of overlapping observations

    available = numeric_data.notna().astype(int)

    paired_counts = available.T.dot(available)

    # Calculate Pearson correlations

    correlation_matrix = numeric_data.corr(
        method="pearson",
        min_periods=min_observations
    )

    # Mask correlations with insufficient observations

    correlation_matrix = correlation_matrix.where(
        paired_counts >= min_observations
    )

    return correlation_matrix, paired_counts


for position in eda_positions:

    print(f"\nPOSITION: {position}")
    print("-" * 40)

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    # Identify eligible traditional features

    traditional_coverage = (
        position_data[traditional_feature_columns]
        .notna().mean() * 100
    )

    eligible_traditional = traditional_coverage[
        traditional_coverage >= EDA_MIN_COVERAGE
    ].index.tolist()

    eligible_tracking = (
        eda_eligible_tracking_features[position]
    )

    eligible_combined = (
        eligible_traditional +
        eligible_tracking
    )

    # Traditional correlations

    traditional_corr, _ = (
        calculate_correlation_analysis(
            position_data,
            traditional_feature_columns,
            EDA_MIN_PAIRED_OBSERVATIONS
        )
    )

    eda_traditional_correlations[position] = (
        traditional_corr
    )

    # Tracking correlations

    tracking_corr, _ = (
        calculate_correlation_analysis(
            position_data,
            eligible_tracking,
            EDA_MIN_PAIRED_OBSERVATIONS
        )
    )

    eda_tracking_correlations[position] = (
        tracking_corr
    )

    # Combined correlations

    combined_corr, paired_counts = (
        calculate_correlation_analysis(
            position_data,
            eligible_combined,
            EDA_MIN_PAIRED_OBSERVATIONS
        )
    )

    eda_combined_correlations[position] = combined_corr

    eda_paired_observation_counts[position] = paired_counts

    # Identify highly correlated feature pairs

    upper_triangle = np.triu(
        np.ones(combined_corr.shape, dtype=bool),
        k=1
    )

    high_correlation_mask = (
        combined_corr.abs() >= EDA_CORRELATION_THRESHOLD
    ).to_numpy() & upper_triangle

    row_indices, column_indices = np.where(
        high_correlation_mask
    )

    position_pairs = []

    for i, j in zip(row_indices, column_indices):

        feature_1 = combined_corr.index[i]
        feature_2 = combined_corr.columns[j]

        correlation = combined_corr.iloc[i, j]

        feature_1_tracking = (
            feature_1 in tracking_feature_columns
        )

        feature_2_tracking = (
            feature_2 in tracking_feature_columns
        )

        if feature_1_tracking and feature_2_tracking:

            pair_type = "Tracking-Tracking"

        elif feature_1_tracking or feature_2_tracking:

            pair_type = "Traditional-Tracking"

        else:

            pair_type = "Traditional-Traditional"

        record = {
            "Position": position,
            "Feature 1": feature_1,
            "Feature 2": feature_2,
            "Correlation": correlation,
            "Absolute Correlation": abs(correlation),
            "Paired Observations": paired_counts.iloc[i, j],
            "Pair Type": pair_type
        }

        position_pairs.append(record)

        eda_high_correlation_pairs.append(record)

    print(f"Eligible traditional features: {len(eligible_traditional)}")

    print(f"Eligible tracking features: {len(eligible_tracking)}")

    print(f"Highly correlated feature pairs: {len(position_pairs)}")

    if position_pairs:

        display(
            pd.DataFrame(position_pairs)
            .sort_values(
                "Absolute Correlation",
                ascending=False
            )
            .head(10)
            .round(3)
        )

    # Traditional feature correlation heatmap

    plt.figure(figsize=(11, 9))

    sns.heatmap(
        traditional_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(f"{position}: Traditional Feature Correlations")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    # Selected combined feature correlation heatmap

    representative_columns = (
        eda_representative_tracking_features.get(
            position,
            []
        )
    )

    selected_columns = (
        eligible_traditional +
        representative_columns
    )[:EDA_MAX_CORRELATION_FEATURES]

    if selected_columns:

        selected_corr = combined_corr.loc[
            selected_columns,
            selected_columns
        ]

        # Shorten labels for readability

        short_labels = [
            column.split("__")[-1]
            if column.startswith("tracking__")
            else column

            for column in selected_columns
        ]

        selected_corr = selected_corr.copy()

        selected_corr.index = short_labels
        selected_corr.columns = short_labels

        plt.figure(figsize=(13, 10))

        sns.heatmap(
            selected_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1
        )

        plt.title(
            f"{position}: Selected Combined Feature Correlations"
        )

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

# Consolidate correlation results

eda_high_correlation_pairs = pd.DataFrame(
    eda_high_correlation_pairs,
    columns=[
        "Position",
        "Feature 1",
        "Feature 2",
        "Correlation",
        "Absolute Correlation",
        "Paired Observations",
        "Pair Type"
    ]
)

if not eda_high_correlation_pairs.empty:

    eda_correlation_summary = pd.crosstab(
        eda_high_correlation_pairs["Position"],
        eda_high_correlation_pairs["Pair Type"]
    ).reindex(
        eda_positions,
        fill_value=0
    )

else:

    eda_correlation_summary = pd.DataFrame(
        index=eda_positions
    )

print("\nHigh Correlation Summary:")

display(eda_correlation_summary)

# Analyze tracking redundancy by movement characteristic

eda_tracking_redundancy = (
    eda_high_correlation_pairs[
        eda_high_correlation_pairs["Pair Type"] ==
        "Tracking-Tracking"
    ].copy()
)

if not eda_tracking_redundancy.empty:

    eda_tracking_redundancy["Metric 1"] = (
        eda_tracking_redundancy["Feature 1"]
        .str.split("__")
        .str[-1]
    )

    eda_tracking_redundancy["Metric 2"] = (
        eda_tracking_redundancy["Feature 2"]
        .str.split("__")
        .str[-1]
    )

    eda_tracking_redundancy["Metric Pair"] = [
        " | ".join(sorted([metric_1, metric_2]))

        for metric_1, metric_2 in zip(
            eda_tracking_redundancy["Metric 1"],
            eda_tracking_redundancy["Metric 2"]
        )
    ]

    eda_movement_redundancy_summary = (
        eda_tracking_redundancy
        .groupby("Metric Pair")
        .agg(
            Correlated_Pairs=(
                "Absolute Correlation",
                "count"
            ),

            Mean_Absolute_Correlation=(
                "Absolute Correlation",
                "mean"
            )
        )
        .sort_values(
            "Correlated_Pairs",
            ascending=False
        )
    )

else:

    eda_movement_redundancy_summary = pd.DataFrame()

print("\nMovement Characteristic Redundancy:")

display(
    eda_movement_redundancy_summary
    .head(20)
    .round(3)
)

print("\nNo correlated features have been removed.")

# ============================================================
# 4.10 - Variance and Dimensionality Analysis
# ============================================================

print("\nVARIANCE AND DIMENSIONALITY ANALYSIS")
print("-" * 60)

EDA_DOMINANT_VALUE_THRESHOLD = 0.95

eda_variance_records = []
eda_dimensionality_records = []

for position in eda_positions:

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    # Eligible traditional features

    traditional_coverage = (
        position_data[traditional_feature_columns]
        .notna().mean() * 100
    )

    eligible_traditional = traditional_coverage[
        traditional_coverage >= EDA_MIN_COVERAGE
    ].index.tolist()

    # Eligible tracking features

    eligible_tracking = (
        eda_eligible_tracking_features[position]
    )

    eligible_features = (
        eligible_traditional +
        eligible_tracking
    )

    constant_count = 0
    near_constant_count = 0

    for feature in eligible_features:

        values = position_data[feature].dropna()

        unique_count = values.nunique()

        dominant_value_frequency = (
            values.value_counts(normalize=True).max()
            if not values.empty
            else np.nan
        )

        is_constant = unique_count == 1

        is_near_constant = (
            unique_count > 1 and
            dominant_value_frequency >=
            EDA_DOMINANT_VALUE_THRESHOLD
        )

        constant_count += int(is_constant)

        near_constant_count += int(is_near_constant)

        eda_variance_records.append({
            "Position": position,
            "Feature": feature,
            "Observations": len(values),
            "Unique Values": unique_count,
            "Variance": values.var(),
            "Standard Deviation": values.std(),
            "Dominant Value Frequency": (
                dominant_value_frequency
            ),
            "Constant": is_constant,
            "Near Constant": is_near_constant
        })

    total_features = len(eligible_features)

    eda_dimensionality_records.append({
        "Position": position,
        "Players": len(position_data),
        "Traditional Features": len(eligible_traditional),
        "Tracking Features": len(eligible_tracking),
        "Total Eligible Features": total_features,
        "Constant Features": constant_count,
        "Near Constant Features": near_constant_count,
        "Feature-to-Player Ratio": (
            total_features / len(position_data)
        )
    })

# Consolidate results

eda_variance_summary = pd.DataFrame(
    eda_variance_records
)

eda_dimensionality_summary = pd.DataFrame(
    eda_dimensionality_records
)

print("\nConstant and Near-Constant Features:")

display(
    eda_variance_summary[
        eda_variance_summary["Constant"] |
        eda_variance_summary["Near Constant"]
    ].round(3)
)

print("\nFeature Dimensionality by Position:")

display(
    eda_dimensionality_summary.round(3)
)

# Visualize feature counts relative to sample sizes

eda_dimensionality_summary.set_index(
    "Position"
)[
    [
        "Players",
        "Traditional Features",
        "Tracking Features",
        "Total Eligible Features"
    ]
].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Candidate Feature Dimensionality by Position")
plt.xlabel("Combine Position")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Visualize feature-to-player ratios

plt.figure(figsize=(9, 5))

sns.barplot(
    data=eda_dimensionality_summary,
    x="Position",
    y="Feature-to-Player Ratio"
)

plt.axhline(
    y=1,
    linestyle="--",
    label="Equal Features and Players"
)

plt.title("Feature-to-Player Ratio by Position")
plt.xlabel("Combine Position")
plt.ylabel("Features per Player")
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# 4.11 - Draft Class Comparison
# ============================================================

print("\nDRAFT CLASS COMPARISON")
print("-" * 60)

# Traditional feature averages by position and year

eda_draft_class_means = (
    eda_features
    .groupby([
        "combine_position",
        "draft_year"
    ])[traditional_feature_columns]
    .mean()
)

print("\nTraditional Feature Means by Position and Draft Year:")

display(eda_draft_class_means.round(3))

# Traditional feature observation counts

eda_draft_class_counts = (
    eda_features
    .groupby([
        "combine_position",
        "draft_year"
    ])[traditional_feature_columns]
    .count()
)

print("\nAvailable Measurements by Position and Draft Year:")

display(eda_draft_class_counts)

# Representative traditional features

eda_draft_comparison_features = [
    "combine_height",
    "combine_weight",
    "forty",
    "ten_yd_split",
    "vertical",
    "broad_jump"
]

fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 13)
)

axes = axes.flatten()

for ax, feature in zip(
    axes,
    eda_draft_comparison_features
):

    sns.boxplot(
        data=eda_features,
        x="combine_position",
        y=feature,
        hue="draft_year",
        order=eda_positions,
        ax=ax
    )

    ax.set_title(
        feature.replace("_", " ").title()
    )

    ax.set_xlabel("Position")
    ax.set_ylabel("")

fig.suptitle(
    "Traditional Athletic Measurements Across Draft Classes",
    fontsize=16
)

plt.tight_layout()
plt.show()

# Tracking coverage differences across draft years

eda_tracking_year_variation = []

for position in eda_positions:

    eligible_features = (
        eda_eligible_tracking_features[position]
    )

    if not eligible_features:
        continue

    position_year_coverage = (
        eda_tracking_coverage_position_year
        .loc[position, eligible_features]
    )

    for feature in eligible_features:

        feature_coverage = position_year_coverage[feature]

        eda_tracking_year_variation.append({
            "Position": position,
            "Feature": feature,
            "Minimum Year Coverage": feature_coverage.min(),
            "Maximum Year Coverage": feature_coverage.max(),
            "Coverage Difference": (
                feature_coverage.max() -
                feature_coverage.min()
            )
        })

eda_tracking_year_variation = pd.DataFrame(
    eda_tracking_year_variation
)

print("\nTracking Features with Largest Year-to-Year Coverage Differences:")

display(
    eda_tracking_year_variation
    .sort_values(
        "Coverage Difference",
        ascending=False
    )
    .head(20)
    .round(2)
)

# Compare representative tracking measurements by draft year

for position in eda_positions:

    position_data = eda_features[
        eda_features["combine_position"] == position
    ]

    representative_columns = (
        eda_representative_tracking_features.get(
            position,
            []
        )[:3]
    )

    if not representative_columns:
        continue

    fig, axes = plt.subplots(
        1,
        len(representative_columns),
        figsize=(5 * len(representative_columns), 5),
        squeeze=False
    )

    for ax, feature in zip(
        axes.flatten(),
        representative_columns
    ):

        sns.boxplot(
            data=position_data,
            x="draft_year",
            y=feature,
            ax=ax
        )

        ax.set_title(
            feature.split("__")[-1]
            .replace("_", " ")
            .title()
        )

        ax.set_xlabel("Draft Year")
        ax.set_ylabel("")

    fig.suptitle(
        f"{position}: Representative Tracking Features by Draft Year"
    )

    plt.tight_layout()
    plt.show()

# ============================================================
# 4.12 - EDA Summary and Results Storage
# ============================================================

print("\nFINAL EXPLORATORY DATA ANALYSIS SUMMARY")
print("-" * 60)

# Summarize highly correlated feature pairs by position

eda_correlation_counts = (
    eda_high_correlation_pairs
    .groupby("Position")
    .size()
    .reindex(
        eda_positions,
        fill_value=0
    )
)

# Summarize potential traditional outliers

eda_traditional_outlier_counts = (
    eda_traditional_outliers
    .groupby("Position")["Potential Outliers"]
    .sum()
    .reindex(
        eda_positions,
        fill_value=0
    )
)

# Summarize potential tracking outliers

if not eda_tracking_outliers.empty:

    eda_tracking_outlier_counts = (
        eda_tracking_outliers
        .groupby("Position")["Potential Outliers"]
        .sum()
        .reindex(
            eda_positions,
            fill_value=0
        )
    )

else:

    eda_tracking_outlier_counts = pd.Series(
        0,
        index=eda_positions
    )

# Construct final EDA summary

eda_final_summary = (
    eda_dimensionality_summary.copy()
)

eda_final_summary["Highly Correlated Pairs"] = (
    eda_final_summary["Position"]
    .map(eda_correlation_counts)
)

eda_final_summary["Traditional Outlier Flags"] = (
    eda_final_summary["Position"]
    .map(eda_traditional_outlier_counts)
)

eda_final_summary["Tracking Outlier Flags"] = (
    eda_final_summary["Position"]
    .map(eda_tracking_outlier_counts)
)

display(eda_final_summary.round(3))

# Store exploratory analysis results

eda_results.update({

    # Population analysis

    "position_counts": eda_position_counts,

    "year_counts": eda_year_counts,

    "position_year_counts": eda_position_year_counts,

    # Missingness analysis

    "traditional_missingness": eda_traditional_missingness,

    "traditional_missing_position": (
        eda_traditional_missing_position
    ),

    "traditional_missing_year": (
        eda_traditional_missing_year
    ),

    "tracking_missingness": eda_tracking_missingness,

    "tracking_coverage_position": (
        eda_tracking_coverage_position
    ),

    "tracking_coverage_year": (
        eda_tracking_coverage_year
    ),

    "tracking_coverage_position_year": (
        eda_tracking_coverage_position_year
    ),

    "tracking_coverage_long": (
        eda_tracking_coverage_long
    ),

    "tracking_coverage_categories": (
        eda_tracking_coverage_categories
    ),

    "drill_participation": eda_drill_participation,

    "movement_coverage": eda_movement_coverage,

    "coverage_threshold_summary": (
        eda_coverage_threshold_summary
    ),

    # Descriptive statistics

    "all_feature_statistics": (
        eda_all_feature_statistics
    ),

    "traditional_statistics": (
        eda_traditional_statistics
    ),

    "tracking_statistics": eda_tracking_statistics,

    "position_statistics": eda_position_statistics,

    # Outlier analysis

    "traditional_outliers": eda_traditional_outliers,

    "tracking_outliers": eda_tracking_outliers,

    # Tracking feature analysis

    "eligible_tracking_features": (
        eda_eligible_tracking_features
    ),

    "representative_tracking_features": (
        eda_representative_tracking_features
    ),

    # Drill duration analysis

    "drill_duration_statistics": (
        eda_drill_duration_statistics
    ),

    "duration_outliers": eda_duration_outliers,

    # Correlation analysis

    "traditional_correlations": (
        eda_traditional_correlations
    ),

    "tracking_correlations": (
        eda_tracking_correlations
    ),

    "combined_correlations": (
        eda_combined_correlations
    ),

    "paired_observation_counts": (
        eda_paired_observation_counts
    ),

    "high_correlation_pairs": (
        eda_high_correlation_pairs
    ),

    "correlation_summary": eda_correlation_summary,

    "movement_redundancy_summary": (
        eda_movement_redundancy_summary
    ),

    # Variance and dimensionality

    "variance_summary": eda_variance_summary,

    "dimensionality_summary": (
        eda_dimensionality_summary
    ),

    # Draft class comparison

    "draft_class_means": eda_draft_class_means,

    "draft_class_counts": eda_draft_class_counts,

    "tracking_year_variation": (
        eda_tracking_year_variation
    ),

    # Final summary

    "final_summary": eda_final_summary,

    # Exploratory parameters

    "parameters": {
        "minimum_coverage": EDA_MIN_COVERAGE,

        "correlation_threshold": (
            EDA_CORRELATION_THRESHOLD
        ),

        "minimum_paired_observations": (
            EDA_MIN_PAIRED_OBSERVATIONS
        ),

        "iqr_multiplier": EDA_IQR_MULTIPLIER,

        "dominant_value_threshold": (
            EDA_DOMINANT_VALUE_THRESHOLD
        )
    }
})

# Store results alongside preprocessing results

preprocessing_results["eda_results"] = eda_results

# Validate preservation of the original dataset

pd.testing.assert_frame_equal(
    eda_features,
    combined_player_features
)

assert len(eda_features) == 510

assert len(all_athletic_feature_columns) == 942

print("\nFinal Dataset Validation:")

print(f"Players retained: {len(eda_features)}")

print(
    f"Candidate athletic features retained: "
    f"{len(all_athletic_feature_columns)}"
)

print(f"Total dataset columns: {eda_features.shape[1]}")

print("Original dataset preserved: True")
print("Features permanently removed: 0")
print("Missing values imputed: 0")
print("Outliers removed: 0")

print("\nExploratory analysis results stored successfully.")

print("Section 4 completed successfully.")