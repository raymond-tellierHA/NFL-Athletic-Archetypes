# ============================================================
# Section 7: Archetype Interpretation and Visualization
# ============================================================
# Interpret the finalized primary clustering models without
# using career success or draft selection outcomes.


# ============================================================
# 7.1 - Initialization and Primary Model Retrieval
# ============================================================

from itertools import combinations

section7_start_time = time.perf_counter()

section7_results = {}

INT_RANDOM_SEED = 42

INT_TOP_FEATURES = 10

INT_HEATMAP_FEATURES = 15

INT_REPRESENTATIVE_PLAYERS = 3

INT_PERIPHERAL_PLAYERS = 2

INT_MIN_OBSERVATIONS = 5

INT_MIN_COVERAGE = 70.0

INT_MIN_FEATURE_DEVIATION = 0.50

INT_MIN_SUBSAMPLE_ARI = 0.60

INT_MIN_INITIALIZATION_ARI = 0.50

INT_LOW_SILHOUETTE = 0.10

INT_MAX_CRAMERS_V = 0.30

int_parameters = {
    "random_seed": INT_RANDOM_SEED,
    "top_features": INT_TOP_FEATURES,
    "heatmap_features": INT_HEATMAP_FEATURES,
    "representative_players": INT_REPRESENTATIVE_PLAYERS,
    "peripheral_players": INT_PERIPHERAL_PLAYERS,
    "minimum_observations": INT_MIN_OBSERVATIONS,
    "minimum_coverage": INT_MIN_COVERAGE,
    "minimum_feature_deviation": INT_MIN_FEATURE_DEVIATION,
    "minimum_subsample_ari": INT_MIN_SUBSAMPLE_ARI,
    "minimum_initialization_ari": INT_MIN_INITIALIZATION_ARI,
    "low_silhouette_threshold": INT_LOW_SILHOUETTE,
    "maximum_cramers_v": INT_MAX_CRAMERS_V
}

int_primary = section6_results["primary_clustering"]

int_models = int_primary["models"]

int_feature_sets = int_primary["feature_sets"]

int_experiments = int_primary["experiments"]

int_positions = sorted(int_models.keys())

int_original_assignments = (
    int_primary["assignments"].copy(deep=True)
)

int_original_features = (
    combined_player_features.copy(deep=True)
)

int_metadata = (
    combined_player_features[
        [
            "nfl_id",
            "display_name",
            "combine_position",
            "nfl_position",
            "draft_year",
            "birth_date",
            "college_name",
            "college_conference"
        ]
    ]
    .set_index("nfl_id")
    .copy()
)

int_original_measurements = (
    combined_player_features
    .set_index("nfl_id")[
        all_athletic_feature_columns
    ]
    .copy()
)

# Exact combine dates are not assumed to be available.
# Approximate age is calculated as of March 1 of the
# player's draft year and is explicitly labeled.

int_reference_dates = pd.to_datetime(
    int_metadata["draft_year"].astype(int).astype(str)
    + "-03-01"
)

int_birth_dates = pd.to_datetime(
    int_metadata["birth_date"],
    errors="coerce"
)

int_metadata["Approximate Combine Age"] = (
    (int_reference_dates - int_birth_dates)
    .dt.days / 365.25
)

int_cluster_records = []

int_demographic_records = []

int_original_profile_records = []

int_adjusted_profile_records = []

int_standardized_profile_records = []

int_feature_difference_records = []

int_player_records = []

int_representative_records = []

int_projection_records = []

int_comparison_records = []

int_contingency_tables = {}

int_cluster_overlap_records = []

int_robustness_records = []

int_catalog_records = []

int_profile_matrices = {}

print("SECTION 7: ARCHETYPE INTERPRETATION")
print("=" * 70)

print(f"Position groups: {len(int_positions)}")

print(f"Primary experiments: {len(int_experiments)}")

print(
    f"Primary models: "
    f"{sum(len(v) for v in int_models.values())}"
)

print(
    f"Candidate archetypes: "
    f"{int_primary['model_summary']['K'].sum()}"
)

display(
    pd.DataFrame(
        list(int_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 7.2 - Cluster Demographics and Composition
# ============================================================

def create_archetype_id(
    position,
    experiment,
    cluster
):

    return (
        f"{position}_{experiment}_C{int(cluster)}"
    )


for position in int_positions:

    for experiment, model_data in (
        int_models[position].items()
    ):

        feature_set = (
            int_feature_sets[position][experiment]
        )

        assignments = (
            model_data["assignments"]
            .set_index("nfl_id")
            .copy()
        )

        player_ids = assignments.index

        assert set(player_ids) == set(
            fs_common_players[position]
        )

        metadata = (
            int_metadata.loc[player_ids].copy()
        )

        metadata["Cluster"] = (
            assignments["Cluster"]
        )

        metadata["Centroid Distance"] = (
            assignments["Centroid Distance"]
        )

        metadata["Measurement Coverage"] = (

            feature_set["selected_matrix"]
            .loc[player_ids]
            .notna()
            .mean(axis=1) * 100
        )

        selection = model_data["selection_record"]

        for cluster in sorted(
            metadata["Cluster"].unique()
        ):

            members = metadata[
                metadata["Cluster"] == cluster
            ]

            archetype_id = create_archetype_id(
                position,
                experiment,
                cluster
            )

            review_flags = []

            if selection["Subsample ARI Mean"] < (
                INT_MIN_SUBSAMPLE_ARI
            ):

                review_flags.append(
                    "Low subsampling stability"
                )

            if selection["Initialization ARI Mean"] < (
                INT_MIN_INITIALIZATION_ARI
            ):

                review_flags.append(
                    "Low initialization stability"
                )

            if selection["Silhouette"] < (
                INT_LOW_SILHOUETTE
            ):

                review_flags.append(
                    "Low silhouette"
                )

            if selection["Draft-Year Cramers V"] > (
                INT_MAX_CRAMERS_V
            ):

                review_flags.append(
                    "Draft-year association"
                )

            if len(members) < 10:

                review_flags.append(
                    "Small cluster"
                )

            int_cluster_records.append({

                "Archetype ID": archetype_id,

                "Position": position,

                "Experiment": experiment,

                "Cluster": int(cluster),

                "Players": len(members),

                "Percentage": (
                    len(members) / len(metadata) * 100
                ),

                "Mean Approximate Age": (
                    members["Approximate Combine Age"]
                    .mean()
                ),

                "Mean Measurement Coverage": (
                    members["Measurement Coverage"]
                    .mean()
                ),

                "Mean Centroid Distance": (
                    members["Centroid Distance"]
                    .mean()
                ),

                "Representation": (
                    model_data["representation"]
                ),

                "Silhouette": selection["Silhouette"],

                "Initialization ARI": (
                    selection["Initialization ARI Mean"]
                ),

                "Subsample ARI": (
                    selection["Subsample ARI Mean"]
                ),

                "Draft-Year Cramers V": (
                    selection["Draft-Year Cramers V"]
                ),

                "Review Flag Count": len(review_flags),

                "Review Flags": (
                    "; ".join(review_flags)
                    if review_flags
                    else "None"
                )
            })

            for variable in [
                "draft_year",
                "nfl_position",
                "college_conference"
            ]:

                counts = (
                    members[variable]
                    .fillna("Unknown")
                    .value_counts()
                )

                for category, count in counts.items():

                    int_demographic_records.append({

                        "Archetype ID": archetype_id,

                        "Position": position,

                        "Experiment": experiment,

                        "Cluster": int(cluster),

                        "Variable": variable,

                        "Category": str(category),

                        "Players": int(count),

                        "Percentage": (
                            count / len(members) * 100
                        )
                    })

        metadata = metadata.reset_index()

        metadata["Position"] = position

        metadata["Experiment"] = experiment

        metadata["Archetype ID"] = [

            create_archetype_id(
                position,
                experiment,
                cluster
            )

            for cluster in metadata["Cluster"]
        ]

        int_player_records.append(metadata)

int_cluster_summary = pd.DataFrame(
    int_cluster_records
)

int_demographic_summary = pd.DataFrame(
    int_demographic_records
)

int_player_profiles = pd.concat(
    int_player_records,
    ignore_index=True
)

print("\nCLUSTER DEMOGRAPHICS AND COMPOSITION")
print("=" * 70)

display(
    int_cluster_summary.round(4)
)

print("\nDraft-Year Composition:")

display(

    int_demographic_summary[
        int_demographic_summary["Variable"]
        == "draft_year"
    ]

    .pivot_table(

        index=[
            "Position",
            "Experiment",
            "Cluster"
        ],

        columns="Category",

        values="Players",

        aggfunc="sum",

        fill_value=0
    )
)


# ============================================================
# 7.3 - Original Athletic Measurement Profiles
# ============================================================

def calculate_cluster_feature_profiles(
    matrix,
    labels,
    position,
    experiment,
    profile_type
):

    records = []

    labels = labels.reindex(matrix.index)

    assert labels.notna().all()

    for cluster in sorted(labels.unique()):

        cluster_matrix = matrix.loc[
            labels == cluster
        ]

        archetype_id = create_archetype_id(
            position,
            experiment,
            cluster
        )

        for feature in matrix.columns:

            values = (
                cluster_matrix[feature]
                .dropna()
            )

            positional_values = (
                matrix[feature].dropna()
            )

            positional_std = (
                positional_values.std(ddof=0)
            )

            if (

                np.isfinite(positional_std)

                and positional_std > 1e-8
            ):

                standardized_deviation = (

                    values.mean()
                    - positional_values.mean()

                ) / positional_std

            else:

                standardized_deviation = np.nan

            records.append({

                "Archetype ID": archetype_id,

                "Position": position,

                "Experiment": experiment,

                "Cluster": int(cluster),

                "Profile Type": profile_type,

                "Feature": feature,

                "Cluster Players": len(cluster_matrix),

                "Observed Players": len(values),

                "Coverage (%)": (
                    len(values)
                    / len(cluster_matrix) * 100
                ),

                "Mean": values.mean(),

                "Median": values.median(),

                "Standard Deviation": (
                    values.std(ddof=1)
                ),

                "Minimum": values.min(),

                "Maximum": values.max(),

                "Q1": values.quantile(0.25),

                "Q3": values.quantile(0.75),

                "IQR": (
                    values.quantile(0.75)
                    - values.quantile(0.25)
                ),

                "Position Mean": (
                    positional_values.mean()
                ),

                "Position Standard Deviation": (
                    positional_std
                ),

                "Mean Difference": (

                    values.mean()
                    - positional_values.mean()
                ),

                "Standardized Deviation": (
                    standardized_deviation
                )
            })

    return records


for position in int_positions:

    for experiment, model_data in (
        int_models[position].items()
    ):

        feature_set = (
            int_feature_sets[position][experiment]
        )

        labels = (

            model_data["assignments"]
            .set_index("nfl_id")["Cluster"]
        )

        selected_features = (
            feature_set["selected_features"]
        )

        original_matrix = (

            int_original_measurements.loc[
                labels.index,
                selected_features
            ].copy()
        )

        int_original_profile_records.extend(

            calculate_cluster_feature_profiles(

                original_matrix,

                labels,

                position,

                experiment,

                "Original Observed"
            )
        )

int_original_profiles = pd.DataFrame(
    int_original_profile_records
)

print("\nORIGINAL ATHLETIC MEASUREMENT PROFILES")
print("=" * 70)

display(

    int_original_profiles[

        int_original_profiles["Feature"].isin(
            traditional_feature_columns
        )

    ][
        [
            "Archetype ID",
            "Feature",
            "Observed Players",
            "Mean",
            "Median",
            "Standard Deviation",
            "Position Mean",
            "Standardized Deviation"
        ]

    ].round(4)
)


# ============================================================
# 7.4 - Adjusted and Standardized Feature Profiles
# ============================================================

for position in int_positions:

    int_profile_matrices[position] = {}

    for experiment, model_data in (
        int_models[position].items()
    ):

        feature_set = (
            int_feature_sets[position][experiment]
        )

        labels = (

            model_data["assignments"]
            .set_index("nfl_id")["Cluster"]
        )

        observed_matrix = (

            feature_set["selected_matrix"]
            .loc[labels.index]
            .copy()
        )

        standardized_matrix = (

            feature_set["standardized_matrix"]
            .loc[labels.index]
            .copy()
        )

        int_adjusted_profile_records.extend(

            calculate_cluster_feature_profiles(

                observed_matrix,

                labels,

                position,

                experiment,

                "Model Input Observed"
            )
        )

        # Standardized profiles use the actual
        # imputed and scaled clustering features.

        int_standardized_profile_records.extend(

            calculate_cluster_feature_profiles(

                standardized_matrix,

                labels,

                position,

                experiment,

                "Model Input Standardized"
            )
        )

        # Mask imputed entries to create an additional
        # standardized profile based on observed values.

        observed_standardized = (
            standardized_matrix.where(
                observed_matrix.notna()
            )
        )

        int_profile_matrices[position][experiment] = {

            "observed": observed_matrix,

            "standardized": standardized_matrix,

            "observed_standardized": (
                observed_standardized
            ),

            "labels": labels
        }

int_adjusted_profiles = pd.DataFrame(
    int_adjusted_profile_records
)

int_standardized_profiles = pd.DataFrame(
    int_standardized_profile_records
)

print("\nADJUSTED AND STANDARDIZED PROFILES")
print("=" * 70)

display(
    int_standardized_profiles.head(30).round(4)
)


# ============================================================
# 7.5 - Distinguishing Athletic Characteristics
# ============================================================

# Hedges' g describes the standardized difference
# between a cluster and all remaining players in the
# same position and experiment.
#
# These are descriptive differences, not independent
# statistical tests of cluster validity.


def calculate_hedges_g(group_a, group_b):

    group_a = np.asarray(
        group_a,
        dtype=float
    )

    group_b = np.asarray(
        group_b,
        dtype=float
    )

    group_a = group_a[
        np.isfinite(group_a)
    ]

    group_b = group_b[
        np.isfinite(group_b)
    ]

    n_a = len(group_a)

    n_b = len(group_b)

    if min(n_a, n_b) < 2:

        return np.nan

    degrees_freedom = n_a + n_b - 2

    pooled_variance = (

        (n_a - 1) * np.var(group_a, ddof=1)

        +

        (n_b - 1) * np.var(group_b, ddof=1)

    ) / degrees_freedom

    if pooled_variance <= 1e-16:

        return np.nan

    cohens_d = (

        np.mean(group_a) - np.mean(group_b)

    ) / np.sqrt(pooled_variance)

    correction = (

        1 - 3 / (4 * degrees_freedom - 1)
    )

    return float(
        correction * cohens_d
    )


for position in int_positions:

    for experiment, profile_data in (
        int_profile_matrices[position].items()
    ):

        matrix = profile_data["observed"]

        standardized = (
            profile_data["standardized"]
        )

        observed_standardized = (
            profile_data["observed_standardized"]
        )

        labels = profile_data["labels"]

        for cluster in sorted(labels.unique()):

            mask = labels == cluster

            archetype_id = create_archetype_id(
                position,
                experiment,
                cluster
            )

            for feature in matrix.columns:

                cluster_values = (
                    matrix.loc[mask, feature]
                    .dropna()
                )

                remaining_values = (
                    matrix.loc[~mask, feature]
                    .dropna()
                )

                coverage = (

                    len(cluster_values)
                    / mask.sum() * 100
                )

                remaining_coverage = (

                    len(remaining_values)
                    / (~mask).sum() * 100
                )

                observed_z = (

                    observed_standardized.loc[
                        mask,
                        feature
                    ].dropna()
                )

                mean_z = observed_z.mean()

                model_mean_z = (

                    standardized.loc[
                        mask,
                        feature
                    ].mean()
                )

                hedges_g = calculate_hedges_g(

                    cluster_values,

                    remaining_values
                )

                eligible = bool(

                    len(cluster_values)
                    >= INT_MIN_OBSERVATIONS

                    and

                    len(remaining_values)
                    >= INT_MIN_OBSERVATIONS

                    and

                    coverage >= INT_MIN_COVERAGE

                    and

                    remaining_coverage
                    >= INT_MIN_COVERAGE

                    and

                    np.isfinite(mean_z)
                )

                int_feature_difference_records.append({

                    "Archetype ID": archetype_id,

                    "Position": position,

                    "Experiment": experiment,

                    "Cluster": int(cluster),

                    "Feature": feature,

                    "Observed Cluster Players": (
                        len(cluster_values)
                    ),

                    "Observed Remaining Players": (
                        len(remaining_values)
                    ),

                    "Cluster Coverage (%)": coverage,

                    "Remaining Coverage (%)": (
                        remaining_coverage
                    ),

                    "Cluster Mean": (
                        cluster_values.mean()
                    ),

                    "Remaining Mean": (
                        remaining_values.mean()
                    ),

                    "Observed Mean Z": mean_z,

                    "Model Mean Z": model_mean_z,

                    "Absolute Mean Z": abs(mean_z),

                    "Within-Cluster Z SD": (
                        observed_z.std(ddof=1)
                    ),

                    "Hedges G": hedges_g,

                    "Absolute Hedges G": (
                        abs(hedges_g)
                    ),

                    "Eligible": eligible,

                    "Distinguishing Feature": bool(

                        eligible

                        and

                        abs(mean_z)
                        >= INT_MIN_FEATURE_DEVIATION
                    )
                })

int_feature_differences = pd.DataFrame(
    int_feature_difference_records
)


# ------------------------------------------------------------
# Feature interpretation metadata
# ------------------------------------------------------------

int_traditional_categories = {

    "combine_height": "Physical Dimensions",

    "combine_weight": "Physical Dimensions",

    "hand_size": "Physical Dimensions",

    "arm_length": "Physical Dimensions",

    "wing_span": "Physical Dimensions",

    "ten_yd_split": "Sprint Performance",

    "forty": "Sprint Performance",

    "vertical": "Explosiveness",

    "broad_jump": "Explosiveness",

    "three_cone": "Agility",

    "short_shuttle": "Agility",

    "bench_reps": "Strength"
}

int_tracking_categories = {

    "max_speed": "Speed",

    "mean_speed": "Speed",

    "p95_speed": "Speed",

    "std_speed": "Movement Variability",

    "max_acceleration": "Acceleration",

    "mean_acceleration": "Acceleration",

    "std_acceleration": "Movement Variability",

    "max_deceleration": "Deceleration",

    "total_distance": "Distance and Displacement",

    "net_displacement": "Distance and Displacement",

    "path_efficiency": "Path Efficiency",

    "mean_direction_change": "Directional Movement",

    "total_direction_change": "Directional Movement",

    "direction_change_rate": "Directional Movement",

    "drill_duration": "Recording Duration"
}

int_tracking_lookup = (

    tracking_feature_catalog

    .set_index("column_name")

    .to_dict("index")
)

int_lower_is_faster = {

    "forty",

    "ten_yd_split",

    "three_cone",

    "short_shuttle"
}


def get_interpretation_metadata(feature):

    if feature in traditional_feature_columns:

        return {

            "Feature Source": "Traditional",

            "Category": (
                int_traditional_categories.get(
                    feature,
                    "Other"
                )
            ),

            "Drill Type": "Traditional Combine",

            "Drill Name": "Traditional Combine",

            "Metric": feature,

            "Interpretation Direction": (

                "Lower time indicates faster performance"

                if feature in int_lower_is_faster

                else "Interpret in athletic context"
            )
        }

    tracking_info = (
        int_tracking_lookup.get(feature, {})
    )

    metric = tracking_info.get(
        "feature",
        feature
    )

    return {

        "Feature Source": "Tracking",

        "Category": int_tracking_categories.get(
            metric,
            "Other"
        ),

        "Drill Type": tracking_info.get(
            "drill_type",
            "Unknown"
        ),

        "Drill Name": tracking_info.get(
            "drill_name",
            "Unknown"
        ),

        "Metric": metric,

        "Interpretation Direction": (
            "Higher or lower relative measurement; "
            "not automatically better or worse"
        )
    }


int_feature_metadata = pd.DataFrame([

    {

        "Feature": feature,

        **get_interpretation_metadata(feature)
    }

    for feature in (
        int_feature_differences["Feature"].unique()
    )
])

int_feature_differences = (

    int_feature_differences.merge(

        int_feature_metadata,

        on="Feature",

        how="left",

        validate="many_to_one"
    )
)

int_feature_differences["Relative Direction"] = (

    np.where(

        int_feature_differences["Observed Mean Z"] > 0,

        "Above positional average",

        np.where(

            int_feature_differences["Observed Mean Z"] < 0,

            "Below positional average",

            "At positional average"
        )
    )
)

int_eligible_features = (

    int_feature_differences[

        int_feature_differences["Eligible"]

    ]

    .sort_values(

        [

            "Archetype ID",

            "Absolute Mean Z"
        ],

        ascending=[True, False]
    )
)

int_top_features = (

    int_eligible_features

    .groupby(
        "Archetype ID",
        group_keys=False
    )

    .head(INT_TOP_FEATURES)

    .copy()
)

int_top_features["Feature Rank"] = (

    int_top_features

    .groupby("Archetype ID")

    .cumcount() + 1
)

int_distinguishing_features = (

    int_feature_differences[

        int_feature_differences[
            "Distinguishing Feature"
        ]

    ].copy()
)

int_top_positive_features = (

    int_eligible_features[

        int_eligible_features["Observed Mean Z"] > 0

    ]

    .groupby("Archetype ID")

    .head(5)
)

int_top_negative_features = (

    int_eligible_features[

        int_eligible_features["Observed Mean Z"] < 0

    ]

    .groupby("Archetype ID")

    .head(5)
)

print("\nDISTINGUISHING ATHLETIC CHARACTERISTICS")
print("=" * 70)

for position in int_positions:

    print(f"\nPOSITION: {position}")

    display(

        int_top_features[

            int_top_features["Position"] == position

        ][

            [

                "Archetype ID",

                "Feature Rank",

                "Feature Source",

                "Drill Name",

                "Metric",

                "Observed Mean Z",

                "Hedges G",

                "Within-Cluster Z SD",

                "Cluster Coverage (%)",

                "Distinguishing Feature"
            ]

        ].round(4)
    )


# ============================================================
# 7.6 - Drill-Level and Movement-Category Profiles
# ============================================================

# Category profiles summarize signed measurement
# deviations, not overall athletic ability.
#
# Opposing feature deviations can cancel, so absolute
# deviations and feature counts are retained as well.

int_category_profiles = (

    int_eligible_features

    .groupby(

        [

            "Archetype ID",

            "Position",

            "Experiment",

            "Cluster",

            "Feature Source",

            "Category"
        ],

        as_index=False
    )

    .agg(

        Features=("Feature", "count"),

        Mean_Z=("Observed Mean Z", "mean"),

        Mean_Absolute_Z=("Absolute Mean Z", "mean"),

        Maximum_Absolute_Z=("Absolute Mean Z", "max"),

        Distinguishing_Features=(
            "Distinguishing Feature",
            "sum"
        ),

        Mean_Coverage=(
            "Cluster Coverage (%)",
            "mean"
        )
    )
)

int_drill_profiles = (

    int_eligible_features[

        int_eligible_features["Feature Source"]
        == "Tracking"
    ]

    .groupby(

        [

            "Archetype ID",

            "Position",

            "Experiment",

            "Cluster",

            "Drill Type",

            "Drill Name"
        ],

        as_index=False
    )

    .agg(

        Features=("Feature", "count"),

        Mean_Z=("Observed Mean Z", "mean"),

        Mean_Absolute_Z=("Absolute Mean Z", "mean"),

        Maximum_Absolute_Z=("Absolute Mean Z", "max"),

        Distinguishing_Features=(
            "Distinguishing Feature",
            "sum"
        )
    )
)

# Evaluate whether a particular movement metric
# exhibits consistent deviations across drills.

int_tracking_metric_profiles = (

    int_eligible_features[

        int_eligible_features["Feature Source"]
        == "Tracking"
    ]

    .groupby(

        [

            "Archetype ID",

            "Position",

            "Experiment",

            "Cluster",

            "Metric"
        ],

        as_index=False
    )

    .agg(

        Features=("Feature", "count"),

        Drills=("Drill Name", "nunique"),

        Mean_Z=("Observed Mean Z", "mean"),

        Mean_Absolute_Z=("Absolute Mean Z", "mean"),

        Positive_Deviations=(

            "Observed Mean Z",

            lambda x: int((x > 0).sum())
        ),

        Negative_Deviations=(

            "Observed Mean Z",

            lambda x: int((x < 0).sum())
        )
    )
)

int_tracking_metric_profiles[
    "Directional Consistency"
] = (

    int_tracking_metric_profiles[

        [

            "Positive_Deviations",

            "Negative_Deviations"
        ]

    ].max(axis=1)

    /

    int_tracking_metric_profiles["Features"]
)

int_top_drills = (

    int_drill_profiles

    .sort_values(

        [

            "Archetype ID",

            "Mean_Absolute_Z"
        ],

        ascending=[True, False]
    )

    .groupby("Archetype ID")

    .head(5)
)

print("\nMOVEMENT-CATEGORY PROFILES")
print("=" * 70)

display(
    int_category_profiles.round(4)
)

print("\nMost Distinguishing Tracking Drills:")

display(
    int_top_drills.round(4)
)

print("\nRecurring Tracking Metric Characteristics:")

display(

    int_tracking_metric_profiles

    .sort_values(

        [

            "Archetype ID",

            "Mean_Absolute_Z"
        ],

        ascending=[True, False]
    )

    .groupby("Archetype ID")

    .head(5)

    .round(4)
)


# ============================================================
# 7.7 - Representative Player Identification
# ============================================================

for archetype_id, members in (

    int_player_profiles.groupby("Archetype ID")
):

    members = members.sort_values(

        [

            "Centroid Distance",

            "nfl_id"
        ],

        ascending=[True, True]
    ).copy()

    members["Centroid Distance Rank"] = (

        np.arange(1, len(members) + 1)
    )

    representative_players = (

        members.head(
            INT_REPRESENTATIVE_PLAYERS
        ).copy()
    )

    representative_players["Player Role"] = (
        "Representative"
    )

    peripheral_players = (

        members[

            ~members["nfl_id"].isin(

                representative_players["nfl_id"]
            )

        ]

        .tail(INT_PERIPHERAL_PLAYERS)

        .copy()
    )

    peripheral_players["Player Role"] = (
        "Peripheral"
    )

    int_representative_records.extend(

        representative_players.to_dict("records")
    )

    int_representative_records.extend(

        peripheral_players.to_dict("records")
    )

int_representative_players = pd.DataFrame(
    int_representative_records
)

int_representative_measurements = (

    int_representative_players[

        [

            "Archetype ID",

            "Position",

            "Experiment",

            "Cluster",

            "nfl_id",

            "display_name",

            "Player Role"
        ]
    ]

    .merge(

        int_original_measurements[
            traditional_feature_columns
        ].reset_index(),

        on="nfl_id",

        how="left",

        validate="many_to_one"
    )
)

print("\nREPRESENTATIVE PLAYERS")
print("=" * 70)

display(

    int_representative_players[

        int_representative_players["Player Role"]
        == "Representative"

    ][

        [

            "Archetype ID",

            "display_name",

            "nfl_position",

            "draft_year",

            "Centroid Distance",

            "Centroid Distance Rank"
        ]

    ].round(4)
)

print("\nPeripheral Players:")

display(

    int_representative_players[

        int_representative_players["Player Role"]
        == "Peripheral"

    ][

        [

            "Archetype ID",

            "display_name",

            "Centroid Distance"
        ]

    ].round(4)
)


# ============================================================
# 7.8 - PCA Cluster Visualizations
# ============================================================

int_projection_centroids = {}

int_projection_summary_records = []

for position in int_positions:

    fig, axes = plt.subplots(

        2,

        len(int_experiments),

        figsize=(18, 10),

        squeeze=False
    )

    for column_index, experiment in enumerate(
        int_experiments
    ):

        model_data = int_models[
            position
        ][experiment]

        matrix = model_data["matrix"]

        assignments = (

            model_data["assignments"]

            .set_index("nfl_id")

            .loc[matrix.index]
        )

        X = matrix.to_numpy(dtype=float)

        # Project the actual selected clustering
        # representation, including balanced inputs.

        n_components = min(
            2,
            X.shape[1]
        )

        projection_model = PCA(
            n_components=n_components
        )

        coordinates = (
            projection_model.fit_transform(X)
        )

        projected_centroids = (

            projection_model.transform(

                model_data["model"].cluster_centers_
            )
        )

        if n_components == 1:

            coordinates = np.column_stack([

                coordinates[:, 0],

                np.zeros(len(coordinates))
            ])

            projected_centroids = np.column_stack([

                projected_centroids[:, 0],

                np.zeros(len(projected_centroids))
            ])

        explained_variance = (

            projection_model.explained_variance_ratio_
        )

        projection = pd.DataFrame({

            "nfl_id": matrix.index,

            "Position": position,

            "Experiment": experiment,

            "PC1": coordinates[:, 0],

            "PC2": coordinates[:, 1],

            "Cluster": (

                assignments["Cluster"]
                .to_numpy()
            ),

            "Draft Year": (

                int_metadata.loc[
                    matrix.index,
                    "draft_year"
                ]

                .astype(str)

                .to_numpy()
            ),

            "Player": (

                int_metadata.loc[
                    matrix.index,
                    "display_name"
                ].to_numpy()
            )
        })

        int_projection_records.append(
            projection
        )

        int_projection_centroids[
            (position, experiment)
        ] = projected_centroids

        int_projection_summary_records.append({

            "Position": position,

            "Experiment": experiment,

            "Representation": (
                model_data["representation"]
            ),

            "PC1 Explained Variance": (
                explained_variance[0]
            ),

            "PC2 Explained Variance": (

                explained_variance[1]

                if n_components == 2

                else 0
            ),

            "Total Explained Variance": (
                explained_variance.sum()
            )
        })

        # Cluster-colored projection.

        ax = axes[0, column_index]

        sns.scatterplot(

            data=projection,

            x="PC1",

            y="PC2",

            hue="Cluster",

            palette="tab10",

            alpha=0.75,

            s=55,

            ax=ax
        )

        ax.scatter(

            projected_centroids[:, 0],

            projected_centroids[:, 1],

            marker="X",

            color="black",

            s=160,

            label="Projected Centroids"
        )

        representatives = (

            int_representative_players[

                (

                    int_representative_players[
                        "Position"
                    ] == position
                )

                &

                (

                    int_representative_players[
                        "Experiment"
                    ] == experiment
                )

                &

                (

                    int_representative_players[
                        "Player Role"
                    ] == "Representative"
                )

                &

                (

                    int_representative_players[
                        "Centroid Distance Rank"
                    ] == 1
                )
            ]
        )

        representative_points = projection[

            projection["nfl_id"].isin(
                representatives["nfl_id"]
            )
        ]

        for _, player in (
            representative_points.iterrows()
        ):

            ax.annotate(

                str(player["Player"]),

                (

                    player["PC1"],

                    player["PC2"]
                ),

                fontsize=8,

                xytext=(4, 4),

                textcoords="offset points"
            )

        ax.set_title(

            f"{experiment}: Cluster Assignments"
        )

        ax.set_xlabel(

            f"PC1 ({explained_variance[0]:.1%})"
        )

        pc2_variance = (

            explained_variance[1]

            if n_components == 2

            else 0
        )

        ax.set_ylabel(

            f"PC2 ({pc2_variance:.1%})"
        )

        # Draft-year-colored projection.

        ax = axes[1, column_index]

        sns.scatterplot(

            data=projection,

            x="PC1",

            y="PC2",

            hue="Draft Year",

            palette="Set1",

            alpha=0.75,

            s=55,

            ax=ax
        )

        ax.set_title(

            f"{experiment}: Draft-Year Composition"
        )

        ax.set_xlabel(

            f"PC1 ({explained_variance[0]:.1%})"
        )

        ax.set_ylabel(

            f"PC2 ({pc2_variance:.1%})"
        )

    fig.suptitle(

        f"{position}: Primary Archetype PCA Projections",

        fontsize=17
    )

    plt.tight_layout()

    plt.show()

int_pca_projections = pd.concat(

    int_projection_records,

    ignore_index=True
)

int_projection_summary = pd.DataFrame(
    int_projection_summary_records
)

print("\nPCA VISUALIZATION EXPLAINED VARIANCE")

display(
    int_projection_summary.round(4)
)


# ============================================================
# 7.9 - Archetype Profile Visualizations
# ============================================================

def create_short_feature_label(feature):

    metadata = get_interpretation_metadata(
        feature
    )

    if metadata["Feature Source"] == "Traditional":

        return feature.replace("_", " ")

    return (

        str(metadata["Drill Name"])

        .replace("_", " ")

        + " | "

        + str(metadata["Metric"])

        .replace("_", " ")
    )


# ------------------------------------------------------------
# Visualization 1: Distinguishing feature heatmaps
# ------------------------------------------------------------

for position in int_positions:

    for experiment in int_experiments:

        profiles = int_eligible_features[

            (

                int_eligible_features["Position"]
                == position
            )

            &

            (

                int_eligible_features["Experiment"]
                == experiment
            )
        ]

        if profiles.empty:

            continue

        # Select features that distinguish at least
        # one cluster within the model.

        top_feature_names = (

            profiles.groupby("Feature")[

                "Absolute Mean Z"
            ]

            .max()

            .nlargest(INT_HEATMAP_FEATURES)

            .index
        )

        heatmap_data = (

            profiles[

                profiles["Feature"].isin(
                    top_feature_names
                )
            ]

            .pivot(

                index="Feature",

                columns="Archetype ID",

                values="Observed Mean Z"
            )

            .reindex(top_feature_names)
        )

        heatmap_data.index = [

            create_short_feature_label(feature)

            for feature in heatmap_data.index
        ]

        plt.figure(

            figsize=(

                9,

                max(5, len(heatmap_data) * 0.45)
            )
        )

        sns.heatmap(

            heatmap_data,

            annot=True,

            fmt=".2f",

            cmap="RdBu_r",

            center=0,

            vmin=-2,

            vmax=2,

            linewidths=0.5,

            cbar_kws={

                "label": "Observed Mean Z"
            }
        )

        plt.title(

            f"{position} - {experiment}: "
            "Distinguishing Athletic Characteristics"
        )

        plt.xlabel("Archetype")

        plt.ylabel("Athletic Measurement")

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.show()


# ------------------------------------------------------------
# Visualization 2: Movement-category heatmaps
# ------------------------------------------------------------

for position in int_positions:

    category_data = (

        int_category_profiles[

            int_category_profiles["Position"]
            == position
        ].copy()
    )

    category_data["Profile Category"] = (

        category_data["Feature Source"]

        + ": "

        + category_data["Category"]
    )

    heatmap_data = (

        category_data.pivot(

            index="Profile Category",

            columns="Archetype ID",

            values="Mean_Z"
        )
    )

    plt.figure(

        figsize=(

            13,

            max(6, len(heatmap_data) * 0.45)
        )
    )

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

            "label": "Mean Signed Z Deviation"
        }
    )

    plt.title(

        f"{position}: Athletic Category Profiles"
    )

    plt.xlabel("Archetype")

    plt.ylabel("Measurement Category")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 3: Original measurement distributions
# ------------------------------------------------------------

for position in int_positions:

    # Focus on combined archetypes for original
    # measurement distribution comparisons.

    experiment = "C2"

    model_data = int_models[
        position
    ][experiment]

    assignments = (

        model_data["assignments"]

        .set_index("nfl_id")
    )

    # Select the most distinguishing eligible
    # traditional features in the combined model.

    features = (

        int_eligible_features[

            (

                int_eligible_features["Position"]
                == position
            )

            &

            (

                int_eligible_features["Experiment"]
                == experiment
            )

            &

            (

                int_eligible_features["Feature Source"]
                == "Traditional"
            )
        ]

        .groupby("Feature")["Absolute Mean Z"]

        .max()

        .nlargest(4)

        .index.tolist()
    )

    if not features:

        continue

    plot_data = (

        int_original_measurements.loc[

            assignments.index,

            features
        ].copy()
    )

    plot_data["Cluster"] = assignments["Cluster"]

    fig, axes = plt.subplots(

        1,

        len(features),

        figsize=(4.5 * len(features), 5),

        squeeze=False
    )

    for i, feature in enumerate(features):

        sns.boxplot(

            data=plot_data,

            x="Cluster",

            y=feature,

            ax=axes[0, i]
        )

        sns.stripplot(

            data=plot_data,

            x="Cluster",

            y=feature,

            color="black",

            alpha=0.35,

            size=3,

            ax=axes[0, i]
        )

        axes[0, i].set_title(

            feature.replace("_", " ").title()
        )

        axes[0, i].set_ylabel(
            "Original Measurement"
        )

    fig.suptitle(

        f"{position}: Combined Archetype "
        "Original Athletic Measurements"
    )

    plt.tight_layout()

    plt.show()


# ------------------------------------------------------------
# Visualization 4: Cluster size distributions
# ------------------------------------------------------------

plt.figure(figsize=(15, 7))

sns.barplot(

    data=int_cluster_summary,

    x="Archetype ID",

    y="Players",

    hue="Experiment",

    dodge=False
)

plt.title("Primary Archetype Sizes")

plt.xlabel("Archetype")

plt.ylabel("Players")

plt.xticks(rotation=90)

plt.tight_layout()

plt.show()


# ============================================================
# 7.10 - Cross-Experiment Archetype Comparisons
# ============================================================

for position in int_positions:

    for experiment_a, experiment_b in combinations(

        int_experiments.keys(),

        2
    ):

        assignments_a = (

            int_models[position][experiment_a][
                "assignments"
            ]

            .set_index("nfl_id")
        )

        assignments_b = (

            int_models[position][experiment_b][
                "assignments"
            ]

            .set_index("nfl_id")
        )

        assert set(assignments_a.index) == set(
            assignments_b.index
        )

        labels_a = assignments_a["Cluster"]

        labels_b = (

            assignments_b.loc[
                labels_a.index,
                "Cluster"
            ]
        )

        agreement = adjusted_rand_score(

            labels_a,

            labels_b
        )

        contingency = pd.crosstab(

            labels_a,

            labels_b
        )

        comparison_name = (

            f"{experiment_a} vs {experiment_b}"
        )

        int_contingency_tables[

            (

                position,

                experiment_a,

                experiment_b
            )

        ] = contingency

        int_comparison_records.append({

            "Position": position,

            "Comparison": comparison_name,

            "Experiment A": experiment_a,

            "Experiment B": experiment_b,

            "Players": len(labels_a),

            "Clusters A": labels_a.nunique(),

            "Clusters B": labels_b.nunique(),

            "Agreement ARI": agreement
        })

        # Cluster correspondence is based on
        # overlapping membership, not cluster numbers.

        for cluster_a in contingency.index:

            for cluster_b in contingency.columns:

                overlap = int(

                    contingency.loc[
                        cluster_a,
                        cluster_b
                    ]
                )

                size_a = int(

                    contingency.loc[
                        cluster_a
                    ].sum()
                )

                size_b = int(

                    contingency[
                        cluster_b
                    ].sum()
                )

                union = size_a + size_b - overlap

                int_cluster_overlap_records.append({

                    "Position": position,

                    "Comparison": comparison_name,

                    "Archetype A": create_archetype_id(

                        position,

                        experiment_a,

                        cluster_a
                    ),

                    "Archetype B": create_archetype_id(

                        position,

                        experiment_b,

                        cluster_b
                    ),

                    "Shared Players": overlap,

                    "Archetype A Players": size_a,

                    "Archetype B Players": size_b,

                    "Percentage of A": (

                        overlap / size_a * 100
                    ),

                    "Percentage of B": (

                        overlap / size_b * 100
                    ),

                    "Jaccard Similarity": (

                        overlap / union

                        if union > 0

                        else np.nan
                    )
                })

int_experiment_comparison = pd.DataFrame(
    int_comparison_records
)

int_cluster_overlap = pd.DataFrame(
    int_cluster_overlap_records
)

int_best_archetype_matches = (

    int_cluster_overlap

    .sort_values(

        [

            "Position",

            "Comparison",

            "Archetype A",

            "Jaccard Similarity"
        ],

        ascending=[True, True, True, False]
    )

    .groupby(

        [

            "Position",

            "Comparison",

            "Archetype A"
        ]
    )

    .head(1)
)

print("\nCROSS-EXPERIMENT ARCHETYPE COMPARISON")
print("=" * 70)

display(

    int_experiment_comparison.pivot(

        index="Position",

        columns="Comparison",

        values="Agreement ARI"

    ).round(4)
)

print("\nStrongest Cross-Experiment Archetype Matches:")

display(
    int_best_archetype_matches.round(4)
)


# ------------------------------------------------------------
# Compare primary mean-centered models against
# supplementary year-standardized models.
# ------------------------------------------------------------

for position in int_positions:

    for primary_experiment, robustness_experiment in [

        ("B2", "B3"),

        ("C2", "C3")
    ]:

        primary_assignment = (

            int_models[position][primary_experiment][
                "assignments"
            ]

            .set_index("nfl_id")
        )

        robustness_assignment = (

            adj_final_models[position][
                robustness_experiment
            ]["assignments"]

            .set_index("nfl_id")
        )

        assert set(primary_assignment.index) == set(
            robustness_assignment.index
        )

        robustness_labels = (

            robustness_assignment.loc[

                primary_assignment.index,

                "Cluster"
            ]
        )

        agreement = adjusted_rand_score(

            primary_assignment["Cluster"],

            robustness_labels
        )

        int_robustness_records.append({

            "Position": position,

            "Primary Experiment": primary_experiment,

            "Robustness Experiment": (
                robustness_experiment
            ),

            "Primary Clusters": (

                primary_assignment[
                    "Cluster"
                ].nunique()
            ),

            "Robustness Clusters": (

                robustness_labels.nunique()
            ),

            "Agreement ARI": agreement
        })

int_robustness_comparison = pd.DataFrame(
    int_robustness_records
)

print("\nAdjustment Method Robustness Comparison:")

display(
    int_robustness_comparison.round(4)
)


# ------------------------------------------------------------
# Visualization: Cross-experiment agreement
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.heatmap(

    int_experiment_comparison.pivot(

        index="Position",

        columns="Comparison",

        values="Agreement ARI"
    ),

    annot=True,

    fmt=".3f",

    cmap="RdBu_r",

    center=0,

    vmin=-1,

    vmax=1,

    linewidths=0.5
)

plt.title("Agreement Between Primary Experiments")

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# Visualization: Cluster membership correspondence
# ------------------------------------------------------------

for position in int_positions:

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(16, 5)
    )

    for i, (experiment_a, experiment_b) in enumerate(

        combinations(
            int_experiments.keys(),
            2
        )
    ):

        contingency = int_contingency_tables[

            (

                position,

                experiment_a,

                experiment_b
            )
        ]

        sns.heatmap(

            contingency,

            annot=True,

            fmt="d",

            cmap="Blues",

            cbar=False,

            linewidths=0.5,

            ax=axes[i]
        )

        axes[i].set_title(

            f"{experiment_a} vs {experiment_b}"
        )

        axes[i].set_ylabel(

            f"{experiment_a} Cluster"
        )

        axes[i].set_xlabel(

            f"{experiment_b} Cluster"
        )

    fig.suptitle(

        f"{position}: Cross-Experiment Cluster Membership"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# 7.11 - Preliminary Archetype Catalog
# ============================================================
# Prepare evidence for manual archetype interpretation.
# Final names and descriptions will be assigned only
# after reviewing the generated athletic profiles.


for _, cluster_record in (
    int_cluster_summary.iterrows()
):

    archetype_id = cluster_record["Archetype ID"]

    features = (

        int_top_features[

            int_top_features["Archetype ID"]
            == archetype_id

        ].copy()
    )

    distinguishing = (

        int_distinguishing_features[

            int_distinguishing_features[
                "Archetype ID"
            ] == archetype_id

        ]

        .sort_values(

            "Absolute Mean Z",

            ascending=False
        )
    )

    representatives = (

        int_representative_players[

            (

                int_representative_players[
                    "Archetype ID"
                ] == archetype_id
            )

            &

            (

                int_representative_players[
                    "Player Role"
                ] == "Representative"
            )
        ]

        .sort_values(
            "Centroid Distance Rank"
        )
    )

    top_characteristics = []

    for _, feature in features.head(5).iterrows():

        feature_label = create_short_feature_label(

            feature["Feature"]
        )

        z_value = feature["Observed Mean Z"]

        top_characteristics.append(

            f"{feature_label} ({z_value:+.2f} SD)"
        )

    representative_names = (

        representatives["display_name"]

        .fillna("Unknown")

        .astype(str)

        .tolist()
    )

    int_catalog_records.append({

        **cluster_record.to_dict(),

        "Archetype Name": "Pending Interpretation",

        "Archetype Description": "Pending Interpretation",

        "Distinguishing Feature Count": len(
            distinguishing
        ),

        "Top Characteristics": (

            "; ".join(top_characteristics)

            if top_characteristics

            else "Insufficient eligible measurements"
        ),

        "Representative Players": (

            "; ".join(representative_names)
        ),

        "Football Interpretation": (
            "Pending Interpretation"
        ),

        "Interpretation Status": "Pending Review"
    })

int_archetype_catalog = pd.DataFrame(
    int_catalog_records
)

print("\nPRELIMINARY ARCHETYPE CATALOG")
print("=" * 70)

for position in int_positions:

    print(f"\nPOSITION: {position}")

    display(

        int_archetype_catalog[

            int_archetype_catalog["Position"]
            == position

        ][

            [

                "Archetype ID",

                "Players",

                "Percentage",

                "Distinguishing Feature Count",

                "Top Characteristics",

                "Representative Players",

                "Subsample ARI",

                "Review Flags"
            ]

        ].round(4)
    )


# ============================================================
# 7.12 - Preliminary Validation and Results Storage
# ============================================================

int_validation_records = []

for position in int_positions:

    for experiment, model_data in (
        int_models[position].items()
    ):

        expected_players = set(
            fs_common_players[position]
        )

        assignments = (

            int_player_profiles[

                (

                    int_player_profiles["Position"]
                    == position
                )

                &

                (

                    int_player_profiles["Experiment"]
                    == experiment
                )
            ]
        )

        expected_clusters = model_data["k"]

        actual_clusters = assignments[
            "Cluster"
        ].nunique()

        model_catalog = int_archetype_catalog[

            (

                int_archetype_catalog["Position"]
                == position
            )

            &

            (

                int_archetype_catalog["Experiment"]
                == experiment
            )
        ]

        valid_players = (

            set(assignments["nfl_id"])
            == expected_players
        )

        valid_clusters = (

            actual_clusters
            == expected_clusters
        )

        valid_catalog = (

            len(model_catalog)
            == expected_clusters
        )

        athletic_features_only = set(

            int_feature_sets[position][experiment][
                "selected_features"
            ]

        ).issubset(

            set(all_athletic_feature_columns)
        )

        # Confirm each player retained the original
        # cluster assignment.

        original_labels = (

            model_data["assignments"]

            .set_index("nfl_id")["Cluster"]

            .sort_index()
        )

        interpreted_labels = (

            assignments

            .set_index("nfl_id")["Cluster"]

            .sort_index()
        )

        unchanged_assignments = (

            original_labels.equals(
                interpreted_labels
            )
        )

        assert valid_players

        assert valid_clusters

        assert valid_catalog

        assert athletic_features_only

        assert unchanged_assignments

        int_validation_records.append({

            "Position": position,

            "Experiment": experiment,

            "Players": len(assignments),

            "Clusters": actual_clusters,

            "Player Sample Valid": valid_players,

            "Cluster Count Valid": valid_clusters,

            "Catalog Valid": valid_catalog,

            "Athletic Features Only": (
                athletic_features_only
            ),

            "Assignments Unchanged": (
                unchanged_assignments
            )
        })

int_validation_summary = pd.DataFrame(
    int_validation_records
)

assert len(int_validation_summary) == 15

assert len(int_archetype_catalog) == 33

assert int_archetype_catalog[
    "Archetype ID"
].is_unique

assert len(int_player_profiles) == 1437

assert int_player_profiles[
    "nfl_id"
].nunique() == 479

assert not int_player_profiles.duplicated(

    subset=[

        "nfl_id",

        "Position",

        "Experiment"
    ]

).any()

pd.testing.assert_frame_equal(

    int_original_assignments,

    int_primary["assignments"]
)

pd.testing.assert_frame_equal(

    int_original_features,

    combined_player_features
)

# Store preliminary interpretation results.

section7_results.update({

    "parameters": int_parameters,

    "primary_experiments": int_experiments,

    "cluster_summary": int_cluster_summary,

    "demographic_summary": (
        int_demographic_summary
    ),

    "player_profiles": int_player_profiles,

    "original_profiles": int_original_profiles,

    "adjusted_profiles": int_adjusted_profiles,

    "standardized_profiles": (
        int_standardized_profiles
    ),

    "profile_matrices": int_profile_matrices,

    "feature_metadata": int_feature_metadata,

    "feature_differences": int_feature_differences,

    "eligible_features": int_eligible_features,

    "top_features": int_top_features,

    "distinguishing_features": (
        int_distinguishing_features
    ),

    "top_positive_features": (
        int_top_positive_features
    ),

    "top_negative_features": (
        int_top_negative_features
    ),

    "category_profiles": int_category_profiles,

    "drill_profiles": int_drill_profiles,

    "tracking_metric_profiles": (
        int_tracking_metric_profiles
    ),

    "top_drills": int_top_drills,

    "representative_players": (
        int_representative_players
    ),

    "representative_measurements": (
        int_representative_measurements
    ),

    "pca_projections": int_pca_projections,

    "projection_centroids": (
        int_projection_centroids
    ),

    "projection_summary": int_projection_summary,

    "experiment_comparison": (
        int_experiment_comparison
    ),

    "contingency_tables": int_contingency_tables,

    "cluster_overlap": int_cluster_overlap,

    "best_archetype_matches": (
        int_best_archetype_matches
    ),

    "robustness_comparison": (
        int_robustness_comparison
    ),

    "archetype_catalog": int_archetype_catalog,

    "validation_summary": int_validation_summary,

    "interpretation_complete": False,

    "elapsed_seconds": (

        time.perf_counter()
        - section7_start_time
    )
})

preprocessing_results[
    "section7_results"
] = section7_results


# ------------------------------------------------------------
# Preliminary Section 7 summary
# ------------------------------------------------------------

print("\nSECTION 7 PRELIMINARY SUMMARY")
print("=" * 70)

print(

    f"Position groups analyzed: "
    f"{len(int_positions)}"
)

print(

    f"Primary experiments: "
    f"{len(int_experiments)}"
)

print(

    f"Primary models evaluated: "
    f"{len(int_validation_summary)}"
)

print(

    f"Candidate archetypes evaluated: "
    f"{len(int_archetype_catalog)}"
)

print(

    f"Unique players: "
    f"{int_player_profiles['nfl_id'].nunique()}"
)

print(

    f"Player assignments: "
    f"{len(int_player_profiles)}"
)

print(

    f"Original measurement profiles: "
    f"{len(int_original_profiles)}"
)

print(

    f"Adjusted measurement profiles: "
    f"{len(int_adjusted_profiles)}"
)

print(

    f"Standardized measurement profiles: "
    f"{len(int_standardized_profiles)}"
)

print(

    f"Feature comparisons evaluated: "
    f"{len(int_feature_differences)}"
)

print(

    f"Distinguishing feature effects: "
    f"{len(int_distinguishing_features)}"
)

print(

    f"Movement-category profiles: "
    f"{len(int_category_profiles)}"
)

print(

    f"Drill-level profiles: "
    f"{len(int_drill_profiles)}"
)

print(

    f"Representative players identified: "
    f"{(int_representative_players['Player Role'] == 'Representative').sum()}"
)

print(

    f"Cross-experiment comparisons: "
    f"{len(int_experiment_comparison)}"
)

print(

    f"Adjustment robustness comparisons: "
    f"{len(int_robustness_comparison)}"
)

print(

    f"Archetypes requiring additional caution: "
    f"{(int_archetype_catalog['Review Flag Count'] > 0).sum()}"
)

print("Original clustering assignments preserved: True")

print("Original engineered features preserved: True")

print("Career outcomes excluded: True")

print("Preliminary validation passed: True")

print("Archetype naming complete: False")

print(

    f"Execution time: "
    f"{section7_results['elapsed_seconds']:.2f} seconds"
)

print("\nPreliminary Section 7 results stored successfully.")

print("Ready for manual archetype interpretation.")
