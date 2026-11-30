# Section 5: Feature Selection and Standardization
# Construct position-specific experimental feature matrices
# for player archetype clustering.


# ============================================================
# 5.1 - Initialization and Preprocessing Parameters
# ============================================================

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

section5_features = combined_player_features.copy()

section5_results = {}

# Preprocessing parameters

FS_RANDOM_SEED = 42

FS_MIN_POSITION_COVERAGE = 80
FS_MIN_YEAR_COVERAGE = 60
FS_MIN_PLAYER_COVERAGE = 70
FS_MIN_POSITION_PLAYERS = 30

FS_CORRELATION_THRESHOLD = 0.90
FS_MIN_PAIRED_OBSERVATIONS = 20
FS_DOMINANT_VALUE_THRESHOLD = 0.95

FS_COVERAGE_THRESHOLDS = [70, 80, 90]
FS_PCA_THRESHOLDS = [0.80, 0.90, 0.95]

fs_positions = sorted(
    section5_features["combine_position"].unique()
)

# Experimental feature sets

fs_experiment_names = {
    "A": "Traditional",
    "B": "Tracking",
    "C": "Combined"
}

fs_parameters = {
    "random_seed": FS_RANDOM_SEED,
    "minimum_position_coverage": FS_MIN_POSITION_COVERAGE,
    "minimum_year_coverage": FS_MIN_YEAR_COVERAGE,
    "minimum_player_coverage": FS_MIN_PLAYER_COVERAGE,
    "minimum_position_players": FS_MIN_POSITION_PLAYERS,
    "correlation_threshold": FS_CORRELATION_THRESHOLD,
    "minimum_paired_observations": FS_MIN_PAIRED_OBSERVATIONS,
    "dominant_value_threshold": FS_DOMINANT_VALUE_THRESHOLD,
    "coverage_thresholds": FS_COVERAGE_THRESHOLDS,
    "pca_thresholds": FS_PCA_THRESHOLDS
}

# Initialize result containers

fs_feature_sets = {}

fs_feature_exclusions = []
fs_player_exclusions = []

fs_coverage_records = []
fs_player_coverage_records = []

fs_redundancy_records = []
fs_imputation_records = []

fs_summary_records = []
fs_pca_records = []

fs_sensitivity_records = []
fs_skipped_positions = []

print("SECTION 5: FEATURE SELECTION AND STANDARDIZATION")
print("=" * 65)

print(f"Players: {len(section5_features)}")
print(f"Candidate features: {len(all_athletic_feature_columns)}")
print(f"Position groups: {fs_positions}")

display(
    pd.DataFrame(
        list(fs_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 5.2 - Feature Eligibility and Methodological Exclusions
# ============================================================

print("\nFEATURE ELIGIBILITY")
print("-" * 60)

# Traditional features excluded from primary experiments
# because of substantial overall missingness.

fs_excluded_traditional = [
    "three_cone",
    "short_shuttle",
    "bench_reps"
]

# Tracking metrics excluded from primary experiments.
# Recording duration has not been verified as actual
# drill completion time.

fs_excluded_tracking_metrics = [
    "drill_duration"
]

# Duration-dependent features requiring further evaluation.
# These are flagged but not automatically removed.

fs_duration_sensitive_metrics = [
    "mean_speed",
    "mean_acceleration",
    "total_distance",
    "total_direction_change"
]

# Identify tracking columns associated with excluded metrics

fs_excluded_tracking = (
    tracking_feature_catalog.loc[
        tracking_feature_catalog["feature"].isin(
            fs_excluded_tracking_metrics
        ),
        "column_name"
    ].tolist()
)

fs_duration_sensitive_features = (
    tracking_feature_catalog.loc[
        tracking_feature_catalog["feature"].isin(
            fs_duration_sensitive_metrics
        ),
        "column_name"
    ].tolist()
)

# Eligible candidate features before coverage filtering

fs_traditional_candidates = [
    feature
    for feature in traditional_feature_columns
    if feature not in fs_excluded_traditional
]

fs_tracking_candidates = [
    feature
    for feature in tracking_feature_columns
    if feature not in fs_excluded_tracking
]

fs_all_candidates = (
    fs_traditional_candidates +
    fs_tracking_candidates
)

# Record global methodological exclusions

for feature in fs_excluded_traditional:

    fs_feature_exclusions.append({
        "Position": "All",
        "Experiment": "A/C",
        "Feature": feature,
        "Stage": "Methodological",
        "Reason": "High overall traditional feature missingness"
    })

for feature in fs_excluded_tracking:

    fs_feature_exclusions.append({
        "Position": "All",
        "Experiment": "B/C",
        "Feature": feature,
        "Stage": "Methodological",
        "Reason": "Unverified interpretation of recording duration"
    })

# Identify duration-sensitive features for later diagnostics

fs_duration_sensitive_catalog = (
    tracking_feature_catalog[
        tracking_feature_catalog["column_name"].isin(
            fs_duration_sensitive_features
        )
    ].copy()
)

print(f"Traditional candidates: {len(fs_traditional_candidates)}")
print(f"Tracking candidates: {len(fs_tracking_candidates)}")

print("\nTraditional features excluded:")
print(fs_excluded_traditional)

print("\nTracking metrics excluded:")
print(fs_excluded_tracking_metrics)

print("\nDuration-sensitive metrics flagged:")
print(fs_duration_sensitive_metrics)

print("\nExcluded features remain in the original dataset.")


# ============================================================
# 5.3 - Positional and Draft-Year Coverage Filtering
# ============================================================

print("\nPOSITIONAL AND DRAFT-YEAR COVERAGE FILTERING")
print("-" * 60)

fs_position_candidates = {}


def calculate_fs_coverage(data, feature_columns):

    # Overall coverage within a position

    position_coverage = (
        data[feature_columns].notna().mean() * 100
    )

    # Coverage within individual draft classes

    year_coverage = (
        data.groupby("draft_year")[feature_columns]
        .agg(lambda x: x.notna().mean() * 100)
    )

    minimum_year_coverage = year_coverage.min(axis=0)

    coverage_summary = pd.DataFrame({
        "Position Coverage": position_coverage,
        "Minimum Year Coverage": minimum_year_coverage,
        "Maximum Year Coverage": year_coverage.max(axis=0)
    })

    coverage_summary["Year Coverage Difference"] = (
        coverage_summary["Maximum Year Coverage"] -
        coverage_summary["Minimum Year Coverage"]
    )

    return coverage_summary


for position in fs_positions:

    position_data = section5_features[
        section5_features["combine_position"] == position
    ].copy()

    coverage = calculate_fs_coverage(
        position_data,
        fs_all_candidates
    )

    coverage["Position Eligible"] = (
        coverage["Position Coverage"] >=
        FS_MIN_POSITION_COVERAGE
    )

    coverage["Year Eligible"] = (
        coverage["Minimum Year Coverage"] >=
        FS_MIN_YEAR_COVERAGE
    )

    coverage["Eligible"] = (
        coverage["Position Eligible"] &
        coverage["Year Eligible"]
    )

    coverage["Feature Type"] = [
        "Traditional"
        if feature in fs_traditional_candidates
        else "Tracking"
        for feature in coverage.index
    ]

    coverage["Position"] = position

    coverage.index.name = "Feature"

    fs_coverage_records.append(
        coverage.reset_index()
    )

    eligible_features = coverage[
        coverage["Eligible"]
    ].index.tolist()

    eligible_traditional = [
        feature
        for feature in fs_traditional_candidates
        if feature in eligible_features
    ]

    eligible_tracking = [
        feature
        for feature in fs_tracking_candidates
        if feature in eligible_features
    ]

    fs_position_candidates[position] = {
        "A": eligible_traditional,
        "B": eligible_tracking,
        "C": eligible_traditional + eligible_tracking
    }

    # Record coverage-based exclusions

    excluded_features = coverage[
        ~coverage["Eligible"]
    ]

    for feature, row in excluded_features.iterrows():

        reasons = []

        if not row["Position Eligible"]:

            reasons.append(
                "Insufficient positional coverage"
            )

        if not row["Year Eligible"]:

            reasons.append(
                "Insufficient draft-year coverage"
            )

        fs_feature_exclusions.append({
            "Position": position,
            "Experiment": (
                "A/C"
                if feature in fs_traditional_candidates
                else "B/C"
            ),
            "Feature": feature,
            "Stage": "Coverage",
            "Reason": "; ".join(reasons)
        })

    print(f"\n{position}")

    print(
        f"Traditional features retained: "
        f"{len(eligible_traditional)}"
    )

    print(
        f"Tracking features retained: "
        f"{len(eligible_tracking)}"
    )

    print(
        f"Combined features retained: "
        f"{len(eligible_features)}"
    )

fs_coverage_summary = pd.concat(
    fs_coverage_records,
    ignore_index=True
)

# Summarize initial eligible feature counts

fs_initial_feature_counts = pd.DataFrame([
    {
        "Position": position,
        "Traditional": len(
            fs_position_candidates[position]["A"]
        ),
        "Tracking": len(
            fs_position_candidates[position]["B"]
        ),
        "Combined": len(
            fs_position_candidates[position]["C"]
        )
    }
    for position in fs_positions
])

print("\nInitial Feature Counts:")

display(fs_initial_feature_counts)


# ============================================================
# 5.4 - Common Player Sample Construction
# ============================================================

print("\nCOMMON PLAYER SAMPLE CONSTRUCTION")
print("-" * 60)

fs_common_players = {}

fs_common_sample_candidates = {}

fs_sample_summary_records = []

for position in fs_positions:

    position_data = (
        section5_features[
            section5_features["combine_position"] == position
        ]
        .sort_values("nfl_id")
        .set_index("nfl_id")
    )

    candidate_sets = fs_position_candidates[position]

    # All three experiments require eligible features.

    if any(
        len(candidate_sets[experiment]) == 0
        for experiment in ["A", "B", "C"]
    ):

        fs_skipped_positions.append({
            "Position": position,
            "Reason": "At least one feature set is empty"
        })

        continue

    # Calculate player measurement coverage separately
    # for traditional and tracking features.

    player_coverage = pd.DataFrame(
        index=position_data.index
    )

    for experiment in ["A", "B", "C"]:

        columns = candidate_sets[experiment]

        player_coverage[experiment] = (
            position_data[columns]
            .notna()
            .mean(axis=1) * 100
        )

    # Require sufficient coverage in all feature sets.

    common_eligible = (
        player_coverage >= FS_MIN_PLAYER_COVERAGE
    ).all(axis=1)

    common_ids = (
        player_coverage.index[
            common_eligible
        ].tolist()
    )

    player_coverage["Eligible"] = common_eligible

    player_coverage["Position"] = position

    fs_player_coverage_records.append(
        player_coverage.reset_index()
    )

    # Record player exclusions

    for player_id in player_coverage.index[
        ~common_eligible
    ]:

        failed_experiments = [
            experiment
            for experiment in ["A", "B", "C"]
            if player_coverage.loc[
                player_id,
                experiment
            ] < FS_MIN_PLAYER_COVERAGE
        ]

        fs_player_exclusions.append({
            "Position": position,
            "nfl_id": player_id,
            "Reason": (
                "Insufficient player coverage in "
                + ", ".join(failed_experiments)
            )
        })

    sample_accepted = (
        len(common_ids) >= FS_MIN_POSITION_PLAYERS
    )

    fs_sample_summary_records.append({
        "Position": position,
        "Original Players": len(position_data),
        "Eligible Players": len(common_ids),
        "Excluded Players": (
            len(position_data) - len(common_ids)
        ),
        "Retention (%)": (
            len(common_ids) / len(position_data) * 100
        ),
        "Minimum Sample Satisfied": sample_accepted
    })

    if not sample_accepted:

        fs_skipped_positions.append({
            "Position": position,
            "Reason": "Insufficient common eligible players"
        })

        continue

    common_data = position_data.loc[common_ids]

    # Recalculate feature coverage using the common sample.

    common_coverage = calculate_fs_coverage(
        common_data,
        candidate_sets["C"]
    )

    # Require representation from every original draft class.

    if set(common_data["draft_year"].unique()) != set(
        position_data["draft_year"].unique()
    ):

        fs_skipped_positions.append({
            "Position": position,
            "Reason": "Common sample excludes an entire draft class"
        })

        continue

    retained_features = common_coverage[
        (
            common_coverage["Position Coverage"] >=
            FS_MIN_POSITION_COVERAGE
        ) &
        (
            common_coverage["Minimum Year Coverage"] >=
            FS_MIN_YEAR_COVERAGE
        )
    ].index.tolist()

    final_traditional = [
        feature
        for feature in candidate_sets["A"]
        if feature in retained_features
    ]

    final_tracking = [
        feature
        for feature in candidate_sets["B"]
        if feature in retained_features
    ]

    # Record additional feature exclusions

    for feature in candidate_sets["C"]:

        if feature not in retained_features:

            fs_feature_exclusions.append({
                "Position": position,
                "Experiment": (
                    "A/C"
                    if feature in candidate_sets["A"]
                    else "B/C"
                ),
                "Feature": feature,
                "Stage": "Common Sample Coverage",
                "Reason": (
                    "Coverage requirement failed after "
                    "common player selection"
                )
            })

    if not final_traditional or not final_tracking:

        fs_skipped_positions.append({
            "Position": position,
            "Reason": "Empty feature set after coverage revalidation"
        })

        continue

    fs_common_players[position] = common_ids

    fs_common_sample_candidates[position] = {
        "A": final_traditional,
        "B": final_tracking,
        "C": final_traditional + final_tracking
    }

fs_sample_summary = pd.DataFrame(
    fs_sample_summary_records
)

fs_player_coverage_summary = (
    pd.concat(
        fs_player_coverage_records,
        ignore_index=True
    )
    if fs_player_coverage_records
    else pd.DataFrame()
)

print("\nCommon Player Sample Summary:")

display(fs_sample_summary.round(2))

print("\nPositions eligible for preprocessing:")

print(list(fs_common_players.keys()))

if fs_skipped_positions:

    print("\nPositions requiring further investigation:")

    display(pd.DataFrame(fs_skipped_positions))

assert fs_common_players, "No eligible position groups remain."


# ============================================================
# 5.5 - Constant and Near-Constant Feature Removal
# ============================================================

print("\nINITIALIZING FEATURE REDUCTION FUNCTIONS")
print("-" * 60)


def remove_constant_features(data):

    retained = []
    removed = []

    for feature in data.columns:

        values = data[feature].dropna()

        unique_count = values.nunique()

        dominant_frequency = (
            values.value_counts(normalize=True).max()
            if not values.empty
            else 1.0
        )

        if unique_count <= 1:

            removed.append({
                "Feature": feature,
                "Reason": "Constant or unavailable feature"
            })

        elif dominant_frequency >= FS_DOMINANT_VALUE_THRESHOLD:

            removed.append({
                "Feature": feature,
                "Reason": "Near-constant feature"
            })

        else:

            retained.append(feature)

    return retained, removed


# ============================================================
# 5.6 - Correlation-Based Redundancy Reduction
# ============================================================

# Feature priorities favor:
# 1. Less duration-sensitive measurements
# 2. Higher observed coverage
# 3. More interpretable representative metrics
# 4. Deterministic alphabetical tie-breaking

fs_metric_priority = {
    "p95_speed": 0,
    "max_speed": 1,
    "max_acceleration": 0,
    "max_deceleration": 0,
    "direction_change_rate": 0,
    "mean_direction_change": 1,
    "net_displacement": 0,
    "path_efficiency": 0,
    "total_distance": 1,
    "total_direction_change": 1
}


def get_feature_priority(data, feature):

    duration_sensitive = int(
        feature in fs_duration_sensitive_features
    )

    coverage = data[feature].notna().mean()

    metric = feature.split("__")[-1]

    metric_priority = fs_metric_priority.get(
        metric,
        0
    )

    return (
        duration_sensitive,
        -coverage,
        metric_priority,
        feature
    )


def reduce_correlated_features(data):

    available = data.notna().astype(int)

    paired_counts = available.T.dot(available)

    correlation_matrix = data.corr(
        method="pearson",
        min_periods=FS_MIN_PAIRED_OBSERVATIONS
    )

    # Prioritize features before greedy selection.

    ordered_features = sorted(
        data.columns,
        key=lambda feature: get_feature_priority(
            data,
            feature
        )
    )

    retained = []
    removed = []

    for feature in ordered_features:

        correlated_with = None

        for retained_feature in retained:

            correlation = correlation_matrix.loc[
                feature,
                retained_feature
            ]

            paired_observations = paired_counts.loc[
                feature,
                retained_feature
            ]

            if (
                pd.notna(correlation) and
                abs(correlation) >= FS_CORRELATION_THRESHOLD and
                paired_observations >= FS_MIN_PAIRED_OBSERVATIONS
            ):

                correlated_with = retained_feature

                removed.append({
                    "Removed Feature": feature,
                    "Retained Feature": retained_feature,
                    "Correlation": correlation,
                    "Paired Observations": paired_observations
                })

                break

        if correlated_with is None:

            retained.append(feature)

    # Preserve original feature ordering.

    retained_set = set(retained)

    retained = [
        feature
        for feature in data.columns
        if feature in retained_set
    ]

    return retained, removed


# ============================================================
# 5.7 - Missing Value Imputation
# ============================================================

def impute_selected_features(data):

    imputer = SimpleImputer(
        strategy="median"
    )

    imputed_array = imputer.fit_transform(data)

    imputed_data = pd.DataFrame(
        imputed_array,
        index=data.index,
        columns=data.columns
    )

    assert not imputed_data.isna().any().any()

    assert np.isfinite(
        imputed_data.to_numpy()
    ).all()

    return imputed_data, imputer


# ============================================================
# 5.8 - Feature Standardization
# ============================================================

def standardize_selected_features(data):

    scaler = StandardScaler()

    standardized_array = scaler.fit_transform(data)

    standardized_data = pd.DataFrame(
        standardized_array,
        index=data.index,
        columns=data.columns
    )

    assert np.isfinite(
        standardized_data.to_numpy()
    ).all()

    assert np.allclose(
        standardized_data.mean(axis=0),
        0,
        atol=1e-8
    )

    assert np.allclose(
        standardized_data.std(axis=0, ddof=0),
        1,
        atol=1e-8
    )

    return standardized_data, scaler


# ============================================================
# 5.9 - Combined Feature Category Balancing
# ============================================================

def balance_combined_features(data):

    balanced_data = data.copy()

    traditional_columns = [
        feature
        for feature in data.columns
        if feature in traditional_feature_columns
    ]

    tracking_columns = [
        feature
        for feature in data.columns
        if feature in tracking_feature_columns
    ]

    if not traditional_columns or not tracking_columns:

        return None, {}

    # Scale each feature block by the inverse square
    # root of its number of features.
    #
    # This gives each standardized feature category
    # approximately equal total variance.

    traditional_weight = (
        1 / np.sqrt(len(traditional_columns))
    )

    tracking_weight = (
        1 / np.sqrt(len(tracking_columns))
    )

    balanced_data[traditional_columns] *= (
        traditional_weight
    )

    balanced_data[tracking_columns] *= (
        tracking_weight
    )

    balancing_parameters = {
        "traditional_features": len(traditional_columns),
        "tracking_features": len(tracking_columns),
        "traditional_weight": traditional_weight,
        "tracking_weight": tracking_weight
    }

    return balanced_data, balancing_parameters


# ============================================================
# 5.10 - Principal Component Analysis
# ============================================================

def calculate_pca_representations(data):

    maximum_components = min(
        data.shape[0] - 1,
        data.shape[1]
    )

    pca = PCA(
        n_components=maximum_components,
        svd_solver="full"
    )

    transformed = pca.fit_transform(data)

    explained_variance = (
        pca.explained_variance_ratio_
    )

    cumulative_variance = np.cumsum(
        explained_variance
    )

    representations = {}

    variance_summary = []

    for threshold in FS_PCA_THRESHOLDS:

        component_count = (
            np.searchsorted(
                cumulative_variance,
                threshold
            ) + 1
        )

        component_count = min(
            component_count,
            maximum_components
        )

        representation_name = (
            f"PCA_{int(threshold * 100)}"
        )

        component_names = [
            f"PC{i + 1}"
            for i in range(component_count)
        ]

        representations[representation_name] = (
            pd.DataFrame(
                transformed[:, :component_count],
                index=data.index,
                columns=component_names
            )
        )

        variance_summary.append({
            "Representation": representation_name,
            "Target Variance": threshold,
            "Components": component_count,
            "Explained Variance": (
                cumulative_variance[
                    component_count - 1
                ]
            )
        })

    # Eigenvector coefficients for component interpretation

    loadings = pd.DataFrame(
        pca.components_.T,
        index=data.columns,
        columns=[
            f"PC{i + 1}"
            for i in range(maximum_components)
        ]
    )

    return {
        "model": pca,
        "representations": representations,
        "explained_variance": explained_variance,
        "cumulative_variance": cumulative_variance,
        "variance_summary": pd.DataFrame(
            variance_summary
        ),
        "loadings": loadings
    }


# ============================================================
# Execute Position-Specific Experimental Preprocessing
# ============================================================

print("\nEXECUTING EXPERIMENTAL PREPROCESSING")
print("=" * 65)

for position, common_ids in fs_common_players.items():

    print(f"\nPOSITION: {position}")
    print("=" * 50)

    fs_feature_sets[position] = {}

    position_data = (
        section5_features[
            section5_features["combine_position"] == position
        ]
        .set_index("nfl_id")
        .loc[common_ids]
    )

    for experiment in ["A", "B", "C"]:

        print(
            f"\nExperiment {experiment}: "
            f"{fs_experiment_names[experiment]}"
        )

        print("-" * 40)

        candidate_columns = (
            fs_common_sample_candidates[
                position
            ][experiment]
        )

        # Preserve the original selected feature matrix.

        original_matrix = position_data[
            candidate_columns
        ].copy()

        # --------------------------------------------
        # Remove constant and near-constant features
        # --------------------------------------------

        nonconstant_features, constant_removals = (
            remove_constant_features(original_matrix)
        )

        for removal in constant_removals:

            fs_feature_exclusions.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": removal["Feature"],
                "Stage": "Variance",
                "Reason": removal["Reason"]
            })

        nonconstant_matrix = original_matrix[
            nonconstant_features
        ]

        if nonconstant_matrix.shape[1] == 0:

            raise ValueError(
                f"{position}-{experiment}: "
                "No nonconstant features remain."
            )

        # --------------------------------------------
        # Reduce correlated features
        # --------------------------------------------

        if experiment == "C":

            # Use the union of the independently reduced
            # traditional and tracking feature sets.
            #
            # This ensures the combined experiment adds
            # tracking information to the same baseline.

            selected_features = (
                fs_feature_sets[position]["A"][
                    "selected_features"
                ] +
                fs_feature_sets[position]["B"][
                    "selected_features"
                ]
            )

            # Preserve cross-category correlations for
            # diagnostic analysis rather than deleting
            # baseline features from Experiment C.

            selected_set = set(selected_features)

            correlation_removals = []

            for feature in nonconstant_features:

                if feature not in selected_set:

                    fs_feature_exclusions.append({
                        "Position": position,
                        "Experiment": experiment,
                        "Feature": feature,
                        "Stage": "Redundancy",
                        "Reason": (
                            "Excluded during independent "
                            "traditional or tracking reduction"
                        )
                    })

            redundant_count = (
                len(nonconstant_features) -
                len(selected_features)
            )

        else:

            selected_features, correlation_removals = (
                reduce_correlated_features(
                    nonconstant_matrix
                )
            )

            for removal in correlation_removals:

                fs_redundancy_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    **removal
                })

                fs_feature_exclusions.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Feature": removal["Removed Feature"],
                    "Stage": "Redundancy",
                    "Reason": (
                        "Highly correlated with "
                        + removal["Retained Feature"]
                    )
                })

            redundant_count = len(
                correlation_removals
            )

        selected_matrix = original_matrix[
            selected_features
        ].copy()

        assert selected_matrix.shape[1] > 0

        # --------------------------------------------
        # Impute missing measurements
        # --------------------------------------------

        missing_counts = selected_matrix.isna().sum()

        total_missing = int(
            missing_counts.sum()
        )

        imputed_matrix, imputer = (
            impute_selected_features(
                selected_matrix
            )
        )

        for feature, median in zip(
            selected_features,
            imputer.statistics_
        ):

            fs_imputation_records.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": feature,
                "Missing Values Imputed": int(
                    missing_counts[feature]
                ),
                "Imputation Median": median
            })

        # --------------------------------------------
        # Standardize selected measurements
        # --------------------------------------------

        standardized_matrix, scaler = (
            standardize_selected_features(
                imputed_matrix
            )
        )

        # --------------------------------------------
        # Construct experimental representations
        # --------------------------------------------

        representations = {
            "Standardized": standardized_matrix
        }

        balanced_matrix = None
        balancing_parameters = {}

        if experiment == "C":

            balanced_matrix, balancing_parameters = (
                balance_combined_features(
                    standardized_matrix
                )
            )

            if balanced_matrix is not None:

                representations["Balanced"] = (
                    balanced_matrix
                )

        # --------------------------------------------
        # Fit PCA on standardized features
        # --------------------------------------------

        pca_results = calculate_pca_representations(
            standardized_matrix
        )

        representations.update(
            pca_results["representations"]
        )

        # Store PCA results for each threshold.

        for _, row in (
            pca_results["variance_summary"].iterrows()
        ):

            fs_pca_records.append({
                "Position": position,
                "Experiment": experiment,
                "Input": "Standardized",
                **row.to_dict()
            })

        # Evaluate PCA on the balanced combined matrix.

        balanced_pca_results = None

        if balanced_matrix is not None:

            balanced_pca_results = (
                calculate_pca_representations(
                    balanced_matrix
                )
            )

            for name, matrix in (
                balanced_pca_results[
                    "representations"
                ].items()
            ):

                representations[
                    f"Balanced_{name}"
                ] = matrix

            for _, row in (
                balanced_pca_results[
                    "variance_summary"
                ].iterrows()
            ):

                fs_pca_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Input": "Balanced",
                    **row.to_dict()
                })

        # --------------------------------------------
        # Store experimental feature set
        # --------------------------------------------

        fs_feature_sets[position][experiment] = {
            "experiment_name": (
                fs_experiment_names[experiment]
            ),
            "player_ids": list(common_ids),
            "candidate_features": candidate_columns,
            "selected_features": selected_features,
            "excluded_features": [
                feature
                for feature in candidate_columns
                if feature not in selected_features
            ],
            "original_matrix": original_matrix,
            "selected_matrix": selected_matrix,
            "imputed_matrix": imputed_matrix,
            "standardized_matrix": standardized_matrix,
            "balanced_matrix": balanced_matrix,
            "representations": representations,
            "imputer": imputer,
            "scaler": scaler,
            "pca_results": pca_results,
            "balanced_pca_results": balanced_pca_results,
            "balancing_parameters": balancing_parameters,
            "constant_removals": constant_removals,
            "correlation_removals": correlation_removals,
            "missing_counts": missing_counts,
            "parameters": fs_parameters.copy()
        }

        # --------------------------------------------
        # Summarize preprocessing results
        # --------------------------------------------

        traditional_count = sum(
            feature in traditional_feature_columns
            for feature in selected_features
        )

        tracking_count = sum(
            feature in tracking_feature_columns
            for feature in selected_features
        )

        fs_summary_records.append({
            "Position": position,
            "Experiment": experiment,
            "Players": len(common_ids),
            "Initial Features": len(candidate_columns),
            "Constant/Near-Constant Removed": len(
                constant_removals
            ),
            "Redundant Features Removed": redundant_count,
            "Final Traditional Features": traditional_count,
            "Final Tracking Features": tracking_count,
            "Final Features": len(selected_features),
            "Missing Values Imputed": total_missing,
            "Imputed (%)": (
                total_missing / selected_matrix.size * 100
            ),
            "Feature-to-Player Ratio": (
                len(selected_features) / len(common_ids)
            ),
            "Representations": len(representations)
        })

        print(f"Players: {len(common_ids)}")

        print(
            f"Initial features: "
            f"{len(candidate_columns)}"
        )

        print(
            f"Constant/near-constant removed: "
            f"{len(constant_removals)}"
        )

        print(
            f"Redundant features removed: "
            f"{redundant_count}"
        )

        print(
            f"Final features: "
            f"{len(selected_features)}"
        )

        print(
            f"Missing measurements imputed: "
            f"{total_missing}"
        )

        print(
            f"Available representations: "
            f"{list(representations.keys())}"
        )

        display(
            pca_results["variance_summary"].round(4)
        )


# ============================================================
# PCA Visualizations
# ============================================================

print("\nPCA EXPLAINED VARIANCE ANALYSIS")
print("-" * 60)

for position in fs_feature_sets:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 9)
    )

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        results = fs_feature_sets[
            position
        ][experiment]["pca_results"]

        explained = results["explained_variance"]

        cumulative = results["cumulative_variance"]

        components = np.arange(
            1,
            len(explained) + 1
        )

        # Scree plot

        axes[0, column_index].plot(
            components,
            explained,
            marker=".",
            markersize=4
        )

        axes[0, column_index].set_title(
            f"{experiment}: "
            f"{fs_experiment_names[experiment]}"
        )

        axes[0, column_index].set_xlabel(
            "Principal Component"
        )

        axes[0, column_index].set_ylabel(
            "Explained Variance Ratio"
        )

        # Cumulative explained variance

        axes[1, column_index].plot(
            components,
            cumulative
        )

        for threshold in FS_PCA_THRESHOLDS:

            axes[1, column_index].axhline(
                threshold,
                linestyle="--",
                alpha=0.6,
                label=f"{threshold:.0%}"
            )

        # Compare balanced PCA for Experiment C.

        if experiment == "C":

            balanced_results = fs_feature_sets[
                position
            ][experiment]["balanced_pca_results"]

            if balanced_results is not None:

                balanced_cumulative = (
                    balanced_results[
                        "cumulative_variance"
                    ]
                )

                axes[1, column_index].plot(
                    np.arange(
                        1,
                        len(balanced_cumulative) + 1
                    ),
                    balanced_cumulative,
                    linestyle=":",
                    label="Balanced PCA"
                )

        axes[1, column_index].set_xlabel(
            "Number of Components"
        )

        axes[1, column_index].set_ylabel(
            "Cumulative Explained Variance"
        )

        axes[1, column_index].set_ylim(0, 1.05)

        axes[1, column_index].legend()

    fig.suptitle(
        f"{position}: Principal Component Analysis",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# PCA Feature Loading Analysis
# ============================================================

fs_loading_records = []

for position in fs_feature_sets:

    for experiment in ["A", "B", "C"]:

        loadings = fs_feature_sets[
            position
        ][experiment]["pca_results"]["loadings"]

        # Examine the first three principal components.

        for component in loadings.columns[:3]:

            strongest_features = (
                loadings[component]
                .abs()
                .sort_values(ascending=False)
                .head(5)
                .index
            )

            for feature in strongest_features:

                fs_loading_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Component": component,
                    "Feature": feature,
                    "Loading": loadings.loc[
                        feature,
                        component
                    ],
                    "Absolute Loading": abs(
                        loadings.loc[
                            feature,
                            component
                        ]
                    )
                })

fs_loading_summary = pd.DataFrame(
    fs_loading_records
)

print("\nRepresentative PCA Feature Loadings:")

display(
    fs_loading_summary.head(30).round(4)
)


# ============================================================
# Duration-Dependent Feature Diagnostics
# ============================================================

fs_duration_diagnostic_records = []

for position in fs_feature_sets:

    tracking_result = fs_feature_sets[
        position
    ]["B"]

    selected_tracking = tracking_result[
        "selected_features"
    ]

    position_data = (
        section5_features
        .set_index("nfl_id")
        .loc[fs_common_players[position]]
    )

    for feature in selected_tracking:

        if feature not in fs_duration_sensitive_features:

            continue

        # Identify recording duration for the same drill.

        duration_feature = (
            feature.rsplit("__", 1)[0]
            + "__drill_duration"
        )

        if duration_feature not in position_data.columns:

            continue

        paired_data = position_data[
            [feature, duration_feature]
        ].dropna()

        if len(paired_data) >= FS_MIN_PAIRED_OBSERVATIONS:

            correlation = paired_data[
                feature
            ].corr(
                paired_data[duration_feature]
            )

            fs_duration_diagnostic_records.append({
                "Position": position,
                "Feature": feature,
                "Duration Feature": duration_feature,
                "Paired Observations": len(paired_data),
                "Duration Correlation": correlation,
                "Absolute Correlation": abs(correlation)
            })

fs_duration_diagnostics = pd.DataFrame(
    fs_duration_diagnostic_records
)

if not fs_duration_diagnostics.empty:

    print("\nStrongest Recording Duration Relationships:")

    display(
        fs_duration_diagnostics
        .sort_values(
            "Absolute Correlation",
            ascending=False
        )
        .head(20)
        .round(3)
    )


# ============================================================
# 5.11 - Coverage Sensitivity Analysis
# ============================================================

print("\nCOVERAGE SENSITIVITY ANALYSIS")
print("-" * 60)

for position in fs_positions:

    position_data = section5_features[
        section5_features["combine_position"] == position
    ]

    coverage = calculate_fs_coverage(
        position_data,
        fs_all_candidates
    )

    for threshold in FS_COVERAGE_THRESHOLDS:

        eligible_features = coverage[
            (
                coverage["Position Coverage"] >= threshold
            ) &
            (
                coverage["Minimum Year Coverage"] >=
                FS_MIN_YEAR_COVERAGE
            )
        ].index.tolist()

        traditional = [
            feature
            for feature in eligible_features
            if feature in fs_traditional_candidates
        ]

        tracking = [
            feature
            for feature in eligible_features
            if feature in fs_tracking_candidates
        ]

        if traditional and tracking:

            traditional_player_coverage = (
                position_data[traditional]
                .notna()
                .mean(axis=1) * 100
            )

            tracking_player_coverage = (
                position_data[tracking]
                .notna()
                .mean(axis=1) * 100
            )

            eligible_players = int(
                (
                    (
                        traditional_player_coverage >=
                        FS_MIN_PLAYER_COVERAGE
                    ) &
                    (
                        tracking_player_coverage >=
                        FS_MIN_PLAYER_COVERAGE
                    )
                ).sum()
            )

        else:

            eligible_players = 0

        fs_sensitivity_records.append({
            "Position": position,
            "Coverage Threshold": threshold,
            "Traditional Features": len(traditional),
            "Tracking Features": len(tracking),
            "Combined Features": len(eligible_features),
            "Eligible Players": eligible_players,
            "Original Players": len(position_data),
            "Player Retention (%)": (
                eligible_players / len(position_data) * 100
            )
        })

fs_sensitivity_summary = pd.DataFrame(
    fs_sensitivity_records
)

display(
    fs_sensitivity_summary.round(2)
)

# Visualize coverage threshold sensitivity

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5)
)

sns.lineplot(
    data=fs_sensitivity_summary,
    x="Coverage Threshold",
    y="Combined Features",
    hue="Position",
    marker="o",
    ax=axes[0]
)

axes[0].set_title(
    "Feature Retention by Coverage Threshold"
)

sns.lineplot(
    data=fs_sensitivity_summary,
    x="Coverage Threshold",
    y="Player Retention (%)",
    hue="Position",
    marker="o",
    ax=axes[1]
)

axes[1].set_title(
    "Player Retention by Coverage Threshold"
)

axes[1].set_ylim(0, 105)

plt.tight_layout()
plt.show()


# ============================================================
# 5.12 - Preprocessing Summary and Validation
# ============================================================

print("\nFINAL PREPROCESSING SUMMARY")
print("=" * 65)

fs_preprocessing_summary = pd.DataFrame(
    fs_summary_records
)

fs_pca_summary = pd.DataFrame(
    fs_pca_records
)

fs_exclusion_summary = pd.DataFrame(
    fs_feature_exclusions
)

fs_player_exclusion_summary = pd.DataFrame(
    fs_player_exclusions
)

fs_redundancy_summary = pd.DataFrame(
    fs_redundancy_records
)

fs_imputation_summary = pd.DataFrame(
    fs_imputation_records
)

print("\nExperimental Preprocessing Summary:")

display(
    fs_preprocessing_summary.round(3)
)

print("\nPCA Dimensionality Summary:")

display(
    fs_pca_summary.round(4)
)

print("\nFeature Exclusion Reasons:")

display(
    fs_exclusion_summary
    .groupby(["Stage", "Reason"])
    .size()
    .rename("Count")
    .reset_index()
    .sort_values(
        "Count",
        ascending=False
    )
    .head(20)
)

print("\nRemoved Redundant Features:")

display(
    fs_redundancy_summary.head(30)
)

print("\nPlayer Exclusions:")

display(
    fs_player_exclusion_summary
)

print("\nImputation Summary:")

display(
    fs_imputation_summary[
        fs_imputation_summary[
            "Missing Values Imputed"
        ] > 0
    ]
    .sort_values(
        "Missing Values Imputed",
        ascending=False
    )
    .head(20)
    .round(3)
)


# ============================================================
# Feature Retention Visualizations
# ============================================================

plt.figure(figsize=(12, 6))

sns.barplot(
    data=fs_preprocessing_summary,
    x="Position",
    y="Final Features",
    hue="Experiment"
)

plt.title(
    "Final Selected Features by Position and Experiment"
)

plt.ylabel("Selected Features")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))

sns.barplot(
    data=fs_preprocessing_summary,
    x="Position",
    y="Feature-to-Player Ratio",
    hue="Experiment"
)

plt.axhline(
    1,
    linestyle="--",
    label="Equal Features and Players"
)

plt.title(
    "Feature-to-Player Ratio After Feature Reduction"
)

plt.tight_layout()
plt.show()

# PCA component counts at the 90% variance threshold

fs_pca_90_summary = fs_pca_summary[
    (
        fs_pca_summary["Representation"] == "PCA_90"
    ) &
    (
        fs_pca_summary["Input"] == "Standardized"
    )
]

plt.figure(figsize=(12, 6))

sns.barplot(
    data=fs_pca_90_summary,
    x="Position",
    y="Components",
    hue="Experiment"
)

plt.title(
    "Principal Components Required for 90% Explained Variance"
)

plt.ylabel("Principal Components")
plt.tight_layout()
plt.show()


# ============================================================
# Selected Feature Catalog
# ============================================================

fs_selected_feature_records = []

for position in fs_feature_sets:

    for experiment, results in (
        fs_feature_sets[position].items()
    ):

        for feature in results["selected_features"]:

            fs_selected_feature_records.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": feature,
                "Feature Type": (
                    "Traditional"
                    if feature in traditional_feature_columns
                    else "Tracking"
                )
            })

fs_selected_feature_catalog = pd.DataFrame(
    fs_selected_feature_records
)

print("\nSelected Feature Catalog:")

display(
    fs_selected_feature_catalog.head(30)
)


# ============================================================
# Final Model Input Validation
# ============================================================

print("\nFINAL MODEL INPUT VALIDATION")
print("-" * 60)

fs_validation_records = []

for position in fs_feature_sets:

    expected_ids = fs_common_players[position]

    # Verify that Experiment C preserves A and B features.

    expected_combined_features = (
        fs_feature_sets[position]["A"]["selected_features"] +
        fs_feature_sets[position]["B"]["selected_features"]
    )

    assert (
        fs_feature_sets[position]["C"]["selected_features"]
        == expected_combined_features
    )

    for experiment, results in (
        fs_feature_sets[position].items()
    ):

        assert results["player_ids"] == expected_ids

        selected_features = results["selected_features"]

        # Only approved athletic features are permitted.

        assert set(selected_features).issubset(
            set(all_athletic_feature_columns)
        )

        assert len(selected_features) == len(
            set(selected_features)
        )

        for name, matrix in (
            results["representations"].items()
        ):

            # Validate player ordering and model inputs.

            assert matrix.index.tolist() == expected_ids

            assert matrix.index.is_unique

            assert matrix.shape[1] > 0

            assert not matrix.isna().any().any()

            assert np.isfinite(
                matrix.to_numpy()
            ).all()

            fs_validation_records.append({
                "Position": position,
                "Experiment": experiment,
                "Representation": name,
                "Players": matrix.shape[0],
                "Dimensions": matrix.shape[1],
                "Missing Values": int(
                    matrix.isna().sum().sum()
                ),
                "Finite Values": True,
                "Player Ordering Valid": True
            })

fs_validation_summary = pd.DataFrame(
    fs_validation_records
)

# Confirm original engineered dataset was not modified.

pd.testing.assert_frame_equal(
    section5_features,
    combined_player_features
)

print("\nModel Input Validation Summary:")

display(
    fs_validation_summary
)

# Player retention by position and draft year

fs_retention_data = section5_features[
    ["nfl_id", "combine_position", "draft_year"]
].copy()

fs_retained_ids = {
    player_id
    for player_ids in fs_common_players.values()
    for player_id in player_ids
}

fs_retention_data["Retained"] = (
    fs_retention_data["nfl_id"]
    .isin(fs_retained_ids)
)

fs_retention_by_year = (
    fs_retention_data
    .groupby(["combine_position", "draft_year"])
    .agg(
        Original_Players=("nfl_id", "count"),
        Retained_Players=("Retained", "sum")
    )
    .reset_index()
)

fs_retention_by_year["Excluded_Players"] = (
    fs_retention_by_year["Original_Players"] -
    fs_retention_by_year["Retained_Players"]
)

fs_retention_by_year["Retention_Pct"] = (
    fs_retention_by_year["Retained_Players"] /
    fs_retention_by_year["Original_Players"] * 100
)

print("\nPlayer Retention by Position and Draft Year:")

display(fs_retention_by_year.round(2))

section5_results["retention_by_year"] = (
    fs_retention_by_year
)

# Validate final observed player measurement coverage

fs_final_player_coverage_records = []

for position, experiments in fs_feature_sets.items():

    for experiment, results in experiments.items():

        observed_matrix = results["selected_matrix"]

        player_coverage = (
            observed_matrix.notna().mean(axis=1) * 100
        )

        fs_final_player_coverage_records.append({
            "Position": position,
            "Experiment": experiment,
            "Minimum Coverage (%)": player_coverage.min(),
            "Median Coverage (%)": player_coverage.median(),
            "Mean Coverage (%)": player_coverage.mean(),
            "Players Below Threshold": int(
                (
                    player_coverage <
                    FS_MIN_PLAYER_COVERAGE
                ).sum()
            )
        })

fs_final_player_coverage = pd.DataFrame(
    fs_final_player_coverage_records
)

print("\nFinal Player Measurement Coverage:")

display(fs_final_player_coverage.round(2))

section5_results["final_player_coverage"] = (
    fs_final_player_coverage
)


# ============================================================
# Store Section 5 Results
# ============================================================

section5_results.update({

    "parameters": fs_parameters,

    "feature_sets": fs_feature_sets,

    "position_candidates": fs_position_candidates,

    "common_sample_candidates": (
        fs_common_sample_candidates
    ),

    "common_players": fs_common_players,

    "initial_feature_counts": fs_initial_feature_counts,

    "coverage_summary": fs_coverage_summary,

    "player_coverage_summary": (
        fs_player_coverage_summary
    ),

    "sample_summary": fs_sample_summary,

    "selected_feature_catalog": (
        fs_selected_feature_catalog
    ),

    "feature_exclusions": fs_exclusion_summary,

    "player_exclusions": (
        fs_player_exclusion_summary
    ),

    "redundancy_summary": fs_redundancy_summary,

    "imputation_summary": fs_imputation_summary,

    "preprocessing_summary": (
        fs_preprocessing_summary
    ),

    "pca_summary": fs_pca_summary,

    "pca_loading_summary": fs_loading_summary,

    "duration_diagnostics": fs_duration_diagnostics,

    "sensitivity_summary": fs_sensitivity_summary,

    "validation_summary": fs_validation_summary,

    "skipped_positions": pd.DataFrame(
        fs_skipped_positions
    )
})

preprocessing_results["section5_results"] = (
    section5_results
)

print("\nSECTION 5 FINAL VALIDATION")
print("=" * 65)

print(
    f"Original players preserved: "
    f"{len(section5_features)}"
)

print(
    f"Original candidate features preserved: "
    f"{len(all_athletic_feature_columns)}"
)

print(
    f"Position groups prepared: "
    f"{len(fs_feature_sets)}"
)

print(
    f"Primary experimental feature sets: "
    f"{sum(len(v) for v in fs_feature_sets.values())}"
)

print(
    f"Total model input representations: "
    f"{len(fs_validation_summary)}"
)

print(
    f"Players eligible for common-sample clustering: "
    f"{sum(len(v) for v in fs_common_players.values())}"
)

print("Original engineered dataset preserved: True")
print("Career outcomes excluded from model inputs: True")
print("Model input validation passed: True")

if fs_skipped_positions:

    print(
        "\nWARNING: Some position groups require "
        "additional investigation."
    )

    display(pd.DataFrame(fs_skipped_positions))

print("\nSection 5 results stored successfully.")
print("Section 5 completed successfully.")
