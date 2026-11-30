# Section 6: Player Archetype Clustering
# Identify position-specific athletic archetypes using
# traditional, tracking, and combined feature representations.


# ============================================================
# 6.1 - Initialization and Clustering Parameters
# ============================================================

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)
from sklearn.decomposition import PCA
from scipy.stats import chi2_contingency, kruskal
from itertools import combinations
from threadpoolctl import threadpool_limits

import time

section6_start_time = time.perf_counter()

section6_results = {}

CL_RANDOM_SEED = 42

CL_K_VALUES = list(range(2, 7))

CL_N_INIT = 20
CL_MAX_ITER = 300

CL_INITIALIZATION_REPEATS = 10
CL_SUBSAMPLE_REPEATS = 30
CL_SUBSAMPLE_FRACTION = 0.80

CL_MIN_CLUSTER_PLAYERS = 5
CL_MIN_CLUSTER_FRACTION = 0.05

CL_SHORTLIST_SIZE = 5

# Provisional model selection weights

CL_SELECTION_WEIGHTS = {
    "internal_quality": 0.30,
    "initialization_stability": 0.20,
    "sample_stability": 0.50
}

cl_parameters = {
    "random_seed": CL_RANDOM_SEED,
    "candidate_k_values": CL_K_VALUES,
    "n_init": CL_N_INIT,
    "maximum_iterations": CL_MAX_ITER,
    "initialization_repeats": CL_INITIALIZATION_REPEATS,
    "subsample_repeats": CL_SUBSAMPLE_REPEATS,
    "subsample_fraction": CL_SUBSAMPLE_FRACTION,
    "minimum_cluster_players": CL_MIN_CLUSTER_PLAYERS,
    "minimum_cluster_fraction": CL_MIN_CLUSTER_FRACTION,
    "shortlist_size": CL_SHORTLIST_SIZE,
    "selection_weights": CL_SELECTION_WEIGHTS
}

cl_feature_sets = section5_results["feature_sets"]

cl_positions = sorted(cl_feature_sets.keys())

cl_experiment_names = {
    "A": "Traditional",
    "B": "Tracking",
    "C": "Combined"
}

# Initialize result containers

cl_candidate_records = []
cl_candidate_models = {}

cl_shortlist_records = []

cl_initialization_records = []
cl_subsample_records = []

cl_stability_records = []
cl_bias_records = []

cl_final_models = {}
cl_final_assignment_records = []

cl_hierarchical_records = []
cl_hierarchical_models = {}

cl_comparison_records = []

cl_skipped_records = []

print("SECTION 6: PLAYER ARCHETYPE CLUSTERING")
print("=" * 65)

print(f"Position groups: {cl_positions}")

print(
    f"Eligible players: "
    f"{sum(len(v) for v in fs_common_players.values())}"
)

print(
    f"Experimental feature sets: "
    f"{sum(len(v) for v in cl_feature_sets.values())}"
)

print(
    f"Available representations: "
    f"{sum(len(r['representations']) for p in cl_feature_sets.values() for r in p.values())}"
)

display(
    pd.DataFrame(
        list(cl_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 6.2 - Clustering Evaluation Functions
# ============================================================

def get_minimum_cluster_size(n_players):

    return max(
        CL_MIN_CLUSTER_PLAYERS,
        int(np.ceil(
            n_players * CL_MIN_CLUSTER_FRACTION
        ))
    )


def fit_kmeans_model(X, k, seed, n_init=CL_N_INIT):

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        max_iter=CL_MAX_ITER,
        random_state=seed
    )

    # Limit unnecessary thread overhead for small datasets.

    with threadpool_limits(limits=1):

        labels = model.fit_predict(X)

    return model, labels


def evaluate_cluster_labels(X, labels):

    labels = np.asarray(labels)

    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    n_clusters = len(unique_labels)

    n_players = len(labels)

    minimum_required = get_minimum_cluster_size(
        n_players
    )

    valid_partition = (
        2 <= n_clusters < n_players
    )

    if valid_partition:

        silhouette = silhouette_score(
            X,
            labels
        )

        davies_bouldin = davies_bouldin_score(
            X,
            labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X,
            labels
        )

    else:

        silhouette = np.nan
        davies_bouldin = np.nan
        calinski_harabasz = np.nan

    cluster_sizes = {
        int(label): int(count)
        for label, count in zip(
            unique_labels,
            counts
        )
    }

    return {
        "Actual Clusters": n_clusters,
        "Silhouette": silhouette,
        "Davies-Bouldin": davies_bouldin,
        "Calinski-Harabasz": calinski_harabasz,
        "Minimum Cluster Size": int(counts.min()),
        "Maximum Cluster Size": int(counts.max()),
        "Required Minimum Size": minimum_required,
        "Small Cluster Count": int(
            (counts < minimum_required).sum()
        ),
        "Size Requirement Met": bool(
            counts.min() >= minimum_required
        ),
        "Cluster Sizes": cluster_sizes,
        "Valid Partition": valid_partition
    }


# ============================================================
# 6.3 - Initial K-Means Experiments
# ============================================================

print("\nINITIAL K-MEANS EXPERIMENTS")
print("=" * 65)

for position in cl_positions:

    print(f"\nEvaluating position: {position}")

    for experiment, feature_results in (
        cl_feature_sets[position].items()
    ):

        representations = feature_results[
            "representations"
        ]

        expected_ids = fs_common_players[position]

        for representation, matrix in (
            representations.items()
        ):

            assert matrix.index.tolist() == expected_ids

            assert matrix.index.is_unique

            assert np.isfinite(
                matrix.to_numpy()
            ).all()

            X = matrix.to_numpy(dtype=float)

            n_players, n_features = X.shape

            minimum_size = get_minimum_cluster_size(
                n_players
            )

            for k in CL_K_VALUES:

                # Skip mathematically infeasible cluster counts.

                if (
                    k >= n_players or
                    k * minimum_size > n_players
                ):

                    cl_skipped_records.append({
                        "Position": position,
                        "Experiment": experiment,
                        "Representation": representation,
                        "K": k,
                        "Reason": "Infeasible cluster size"
                    })

                    continue

                model, labels = fit_kmeans_model(
                    X,
                    k,
                    CL_RANDOM_SEED
                )

                metrics = evaluate_cluster_labels(
                    X,
                    labels
                )

                candidate_key = (
                    position,
                    experiment,
                    representation,
                    k
                )

                candidate_record = {
                    "Position": position,
                    "Experiment": experiment,
                    "Representation": representation,
                    "K": k,
                    "Players": n_players,
                    "Dimensions": n_features,
                    "Inertia": model.inertia_,
                    "Iterations": model.n_iter_,
                    **metrics
                }

                candidate_record["Eligible"] = (
                    metrics["Valid Partition"] and
                    metrics["Size Requirement Met"] and
                    metrics["Actual Clusters"] == k
                )

                cl_candidate_records.append(
                    candidate_record
                )

                cl_candidate_models[candidate_key] = {
                    "model": model,
                    "labels": labels.copy(),
                    "player_ids": expected_ids.copy(),
                    "metrics": candidate_record
                }

        print(
            f"Experiment {experiment} completed: "
            f"{len(representations)} representations"
        )

cl_candidate_summary = pd.DataFrame(
    cl_candidate_records
)

assert not cl_candidate_summary.empty

print("\nInitial Clustering Summary:")

display(
    cl_candidate_summary
    .groupby(["Position", "Experiment"])
    .agg(
        Configurations=("K", "count"),
        Eligible_Configurations=("Eligible", "sum"),
        Best_Silhouette=("Silhouette", "max"),
        Lowest_Davies_Bouldin=("Davies-Bouldin", "min")
    )
    .reset_index()
    .round(4)
)

print(
    f"\nConfigurations evaluated: "
    f"{len(cl_candidate_summary)}"
)

print(
    f"Configurations satisfying requirements: "
    f"{cl_candidate_summary['Eligible'].sum()}"
)


# ============================================================
# 6.4 - Candidate Model Shortlisting
# ============================================================

print("\nCANDIDATE MODEL SHORTLISTING")
print("=" * 65)

cl_eligible_candidates = (
    cl_candidate_summary[
        cl_candidate_summary["Eligible"]
    ].copy()
)

# Rank internal metrics within each representation.
# This reduces direct comparison of raw metrics calculated
# in substantially different feature spaces.

cl_ranking_groups = [
    "Position",
    "Experiment",
    "Representation"
]

cl_eligible_candidates["Silhouette Rank"] = (
    cl_eligible_candidates
    .groupby(cl_ranking_groups)["Silhouette"]
    .rank(pct=True, ascending=True)
)

cl_eligible_candidates["Davies-Bouldin Rank"] = (
    cl_eligible_candidates
    .groupby(cl_ranking_groups)["Davies-Bouldin"]
    .rank(pct=True, ascending=False)
)

cl_eligible_candidates["Calinski-Harabasz Rank"] = (
    cl_eligible_candidates
    .groupby(cl_ranking_groups)["Calinski-Harabasz"]
    .rank(pct=True, ascending=True)
)

cl_eligible_candidates["Internal Quality Score"] = (
    0.50 * cl_eligible_candidates["Silhouette Rank"] +
    0.25 * cl_eligible_candidates["Davies-Bouldin Rank"] +
    0.25 * cl_eligible_candidates["Calinski-Harabasz Rank"]
)

# Preserve representation diversity by initially selecting
# the strongest candidate from each representation.

for position in cl_positions:

    for experiment in ["A", "B", "C"]:

        group = cl_eligible_candidates[
            (
                cl_eligible_candidates["Position"] ==
                position
            ) &
            (
                cl_eligible_candidates["Experiment"] ==
                experiment
            )
        ].copy()

        if group.empty:

            print(
                f"WARNING: No eligible candidates for "
                f"{position}-{experiment}"
            )

            continue

        group = group.sort_values(
            [
                "Internal Quality Score",
                "Silhouette",
                "K",
                "Dimensions"
            ],
            ascending=[False, False, True, True]
        )

        representation_best = group.drop_duplicates(
            subset="Representation"
        )

        shortlist = representation_best.head(
            CL_SHORTLIST_SIZE
        ).copy()

        # Ensure the standardized baseline is evaluated.

        standardized_candidates = group[
            group["Representation"] == "Standardized"
        ]

        if (
            not standardized_candidates.empty and
            "Standardized" not in
            shortlist["Representation"].values
        ):

            shortlist = pd.concat(
                [
                    shortlist.head(CL_SHORTLIST_SIZE - 1),
                    standardized_candidates.head(1)
                ]
            )

        # Fill unused shortlist slots with alternative K values.

        if len(shortlist) < CL_SHORTLIST_SIZE:

            remaining = group.loc[
                ~group.index.isin(shortlist.index)
            ]

            shortlist = pd.concat(
                [
                    shortlist,
                    remaining.head(
                        CL_SHORTLIST_SIZE - len(shortlist)
                    )
                ]
            )

        cl_shortlist_records.extend(
            shortlist.to_dict("records")
        )

cl_shortlist_summary = pd.DataFrame(
    cl_shortlist_records
)

assert not cl_shortlist_summary.empty

print(
    f"Shortlisted configurations: "
    f"{len(cl_shortlist_summary)}"
)

display(
    cl_shortlist_summary[
        [
            "Position",
            "Experiment",
            "Representation",
            "K",
            "Dimensions",
            "Silhouette",
            "Internal Quality Score"
        ]
    ].round(4)
)


# ============================================================
# 6.5 - Random Initialization Stability
# ============================================================

def evaluate_initialization_stability(
    X,
    k,
    reference_labels
):

    repeated_labels = []

    reference_ari_scores = []

    minimum_sizes = []

    for repetition in range(
        CL_INITIALIZATION_REPEATS
    ):

        seed = CL_RANDOM_SEED + repetition + 1

        # Single initialization tests sensitivity to
        # individual random centroid starting points.

        model, labels = fit_kmeans_model(
            X,
            k,
            seed,
            n_init=1
        )

        repeated_labels.append(
            labels.copy()
        )

        ari = adjusted_rand_score(
            reference_labels,
            labels
        )

        reference_ari_scores.append(ari)

        _, counts = np.unique(
            labels,
            return_counts=True
        )

        minimum_sizes.append(
            counts.min()
            if len(counts) == k
            else 0
        )

    pairwise_ari = [
        adjusted_rand_score(
            repeated_labels[i],
            repeated_labels[j]
        )
        for i, j in combinations(
            range(len(repeated_labels)),
            2
        )
    ]

    return {
        "Initialization ARI Mean": float(
            np.mean(reference_ari_scores)
        ),
        "Initialization ARI Std": float(
            np.std(reference_ari_scores)
        ),
        "Initialization ARI Minimum": float(
            np.min(reference_ari_scores)
        ),
        "Initialization Pairwise ARI": float(
            np.mean(pairwise_ari)
        ),
        "Initialization Minimum Cluster Mean": float(
            np.mean(minimum_sizes)
        ),
        "scores": reference_ari_scores
    }


# ============================================================
# 6.6 - Player Subsampling Stability
# ============================================================

def evaluate_subsample_stability(
    X,
    k,
    reference_labels
):

    rng = np.random.default_rng(
        CL_RANDOM_SEED
    )

    n_players = len(X)

    subsample_size = int(
        np.floor(
            n_players * CL_SUBSAMPLE_FRACTION
        )
    )

    subsample_size = max(
        k + 1,
        subsample_size
    )

    ari_scores = []

    minimum_cluster_sizes = []

    size_requirement_results = []

    for repetition in range(
        CL_SUBSAMPLE_REPEATS
    ):

        indices = np.sort(
            rng.choice(
                n_players,
                size=subsample_size,
                replace=False
            )
        )

        X_subsample = X[indices]

        model, labels = fit_kmeans_model(
            X_subsample,
            k,
            CL_RANDOM_SEED + repetition + 100
        )

        # Compare assignments only for players present
        # in both the reference and subsample clustering.

        reference_subset = reference_labels[
            indices
        ]

        ari = adjusted_rand_score(
            reference_subset,
            labels
        )

        ari_scores.append(ari)

        _, counts = np.unique(
            labels,
            return_counts=True
        )

        minimum_size = (
            int(counts.min())
            if len(counts) == k
            else 0
        )

        minimum_cluster_sizes.append(
            minimum_size
        )

        required_size = max(
            2,
            int(np.ceil(
                get_minimum_cluster_size(n_players) *
                CL_SUBSAMPLE_FRACTION
            ))
        )

        size_requirement_results.append(
            minimum_size >= required_size
        )

    return {
        "Subsample ARI Mean": float(
            np.mean(ari_scores)
        ),
        "Subsample ARI Std": float(
            np.std(ari_scores)
        ),
        "Subsample ARI Minimum": float(
            np.min(ari_scores)
        ),
        "Subsample ARI Median": float(
            np.median(ari_scores)
        ),
        "Subsample Minimum Cluster Mean": float(
            np.mean(minimum_cluster_sizes)
        ),
        "Subsample Size Pass Rate": float(
            np.mean(size_requirement_results)
        ),
        "Subsample Players": subsample_size,
        "scores": ari_scores
    }


# ============================================================
# 6.7 - Draft-Year and Measurement Coverage Diagnostics
# ============================================================

def calculate_cramers_v(contingency_table):

    observed = contingency_table.to_numpy()

    n = observed.sum()

    rows, columns = observed.shape

    if min(rows, columns) <= 1 or n <= 1:

        return np.nan, np.nan, np.nan

    chi2, p_value, _, expected = chi2_contingency(
        observed,
        correction=False
    )

    # Bias-corrected Cramer's V

    phi_squared = chi2 / n

    corrected_phi = max(
        0,
        phi_squared -
        ((columns - 1) * (rows - 1)) / (n - 1)
    )

    corrected_rows = (
        rows - ((rows - 1) ** 2) / (n - 1)
    )

    corrected_columns = (
        columns - ((columns - 1) ** 2) / (n - 1)
    )

    denominator = min(
        corrected_rows - 1,
        corrected_columns - 1
    )

    cramers_v = (
        np.sqrt(corrected_phi / denominator)
        if denominator > 0
        else np.nan
    )

    expected_below_five = float(
        (expected < 5).mean()
    )

    return (
        float(cramers_v),
        float(p_value),
        expected_below_five
    )


def evaluate_cluster_bias(
    position,
    experiment,
    player_ids,
    labels
):

    metadata = (
        combined_player_features
        .set_index("nfl_id")
        .loc[player_ids, ["draft_year"]]
        .copy()
    )

    metadata["Cluster"] = labels

    observed_matrix = cl_feature_sets[
        position
    ][experiment]["selected_matrix"]

    assert observed_matrix.index.tolist() == player_ids

    metadata["Measurement Coverage"] = (
        observed_matrix.notna().mean(axis=1) * 100
    )

    # Draft-year composition

    draft_year_table = pd.crosstab(
        metadata["Cluster"],
        metadata["draft_year"]
    )

    (
        cramers_v,
        draft_year_p,
        sparse_expected_fraction
    ) = calculate_cramers_v(
        draft_year_table
    )

    # Measurement coverage differences

    coverage_groups = [
        group["Measurement Coverage"].to_numpy()
        for _, group in metadata.groupby("Cluster")
    ]

    coverage_means = (
        metadata.groupby("Cluster")[
            "Measurement Coverage"
        ].mean()
    )

    coverage_difference = (
        coverage_means.max() -
        coverage_means.min()
    )

    if metadata["Measurement Coverage"].nunique() > 1:

        coverage_statistic, coverage_p = kruskal(
            *coverage_groups
        )

    else:

        coverage_statistic = 0.0
        coverage_p = 1.0

    return {
        "Draft-Year Cramers V": cramers_v,
        "Draft-Year P-Value": draft_year_p,
        "Sparse Expected Cell Fraction": (
            sparse_expected_fraction
        ),
        "Coverage Mean Difference": float(
            coverage_difference
        ),
        "Coverage Kruskal Statistic": float(
            coverage_statistic
        ),
        "Coverage P-Value": float(
            coverage_p
        ),
        "draft_year_table": draft_year_table,
        "player_diagnostics": metadata
    }


# ============================================================
# Execute Stability and Bias Diagnostics
# ============================================================

print("\nSTABILITY AND BIAS EVALUATION")
print("=" * 65)

cl_detailed_diagnostics = {}

for position in cl_positions:

    position_shortlist = cl_shortlist_summary[
        cl_shortlist_summary["Position"] == position
    ]

    print(f"\nEvaluating stability: {position}")

    for _, candidate in position_shortlist.iterrows():

        experiment = candidate["Experiment"]

        representation = candidate["Representation"]

        k = int(candidate["K"])

        key = (
            position,
            experiment,
            representation,
            k
        )

        matrix = cl_feature_sets[
            position
        ][experiment]["representations"][
            representation
        ]

        X = matrix.to_numpy(dtype=float)

        reference_labels = cl_candidate_models[
            key
        ]["labels"]

        player_ids = matrix.index.tolist()

        initialization_results = (
            evaluate_initialization_stability(
                X,
                k,
                reference_labels
            )
        )

        subsample_results = (
            evaluate_subsample_stability(
                X,
                k,
                reference_labels
            )
        )

        bias_results = evaluate_cluster_bias(
            position,
            experiment,
            player_ids,
            reference_labels
        )

        identifiers = {
            "Position": position,
            "Experiment": experiment,
            "Representation": representation,
            "K": k
        }

        initialization_summary = {
            name: value
            for name, value in initialization_results.items()
            if name != "scores"
        }

        subsample_summary = {
            name: value
            for name, value in subsample_results.items()
            if name != "scores"
        }

        bias_summary = {
            name: value
            for name, value in bias_results.items()
            if name not in [
                "draft_year_table",
                "player_diagnostics"
            ]
        }

        cl_stability_records.append({
            **identifiers,
            **initialization_summary,
            **subsample_summary
        })

        cl_bias_records.append({
            **identifiers,
            **bias_summary
        })

        for repetition, score in enumerate(
            initialization_results["scores"]
        ):

            cl_initialization_records.append({
                **identifiers,
                "Repetition": repetition + 1,
                "ARI": score
            })

        for repetition, score in enumerate(
            subsample_results["scores"]
        ):

            cl_subsample_records.append({
                **identifiers,
                "Repetition": repetition + 1,
                "ARI": score
            })

        cl_detailed_diagnostics[key] = {
            "initialization": initialization_results,
            "subsampling": subsample_results,
            "bias": bias_results
        }

    print(
        f"{position}: "
        f"{len(position_shortlist)} candidates evaluated"
    )

cl_stability_summary = pd.DataFrame(
    cl_stability_records
)

cl_bias_summary = pd.DataFrame(
    cl_bias_records
)

cl_initialization_summary = pd.DataFrame(
    cl_initialization_records
)

cl_subsample_summary = pd.DataFrame(
    cl_subsample_records
)

print("\nClustering Stability Summary:")

display(
    cl_stability_summary.round(4)
)

print("\nPotential Cluster Bias Summary:")

display(
    cl_bias_summary.round(4)
)


# ============================================================
# 6.8 - Provisional Model Selection
# ============================================================

print("\nPROVISIONAL MODEL SELECTION")
print("=" * 65)

cl_merge_columns = [
    "Position",
    "Experiment",
    "Representation",
    "K"
]

cl_model_selection = (
    cl_shortlist_summary
    .merge(
        cl_stability_summary,
        on=cl_merge_columns,
        validate="one_to_one"
    )
    .merge(
        cl_bias_summary,
        on=cl_merge_columns,
        validate="one_to_one"
    )
)

# Convert ARI from its possible [-1, 1] range to [0, 1].
# Internal quality is already represented on a [0, 1] scale.

cl_model_selection["Initialization Score"] = (
    (
        cl_model_selection["Initialization ARI Mean"] + 1
    ) / 2
).clip(0, 1)

cl_model_selection["Sample Stability Score"] = (
    (
        cl_model_selection["Subsample ARI Mean"] + 1
    ) / 2
).clip(0, 1)

# Composite score prioritizes stability over internal metrics.

cl_model_selection["Selection Score"] = (
    CL_SELECTION_WEIGHTS["internal_quality"] *
    cl_model_selection["Internal Quality Score"] +

    CL_SELECTION_WEIGHTS["initialization_stability"] *
    cl_model_selection["Initialization Score"] +

    CL_SELECTION_WEIGHTS["sample_stability"] *
    cl_model_selection["Sample Stability Score"]
)

# Flag potential methodological concerns.
# These are diagnostic thresholds, not formal rejection rules.

cl_model_selection["Draft-Year Association Flag"] = (
    cl_model_selection["Draft-Year Cramers V"] >= 0.30
)

cl_model_selection["Coverage Difference Flag"] = (
    cl_model_selection["Coverage Mean Difference"] >= 5
)

cl_model_selection["Low Stability Flag"] = (
    cl_model_selection["Subsample ARI Mean"] < 0.50
)

cl_model_selection["Cluster Size Stability Flag"] = (
    cl_model_selection["Subsample Size Pass Rate"] < 0.80
)

cl_model_selection = (
    cl_model_selection.sort_values(
        [
            "Position",
            "Experiment",
            "Selection Score",
            "Subsample ARI Mean",
            "K",
            "Dimensions"
        ],
        ascending=[
            True,
            True,
            False,
            False,
            True,
            True
        ]
    )
)

# Select one provisional model per position-experiment.
# Final interpretation will occur in Section 7.

cl_selected_models = (
    cl_model_selection
    .drop_duplicates(
        subset=["Position", "Experiment"]
    )
    .copy()
    .reset_index(drop=True)
)

for _, selected in cl_selected_models.iterrows():

    position = selected["Position"]

    experiment = selected["Experiment"]

    representation = selected["Representation"]

    k = int(selected["K"])

    key = (
        position,
        experiment,
        representation,
        k
    )

    matrix = cl_feature_sets[
        position
    ][experiment]["representations"][
        representation
    ]

    X = matrix.to_numpy(dtype=float)

    # Refit the selected configuration.

    final_model, final_labels = fit_kmeans_model(
        X,
        k,
        CL_RANDOM_SEED
    )

    final_metrics = evaluate_cluster_labels(
        X,
        final_labels
    )

    assert final_metrics["Size Requirement Met"]

    assert final_metrics["Actual Clusters"] == k

    assert np.isclose(
        adjusted_rand_score(
            cl_candidate_models[key]["labels"],
            final_labels
        ),
        1.0
    )

    # Store centroids in the selected representation.

    centroids = pd.DataFrame(
        final_model.cluster_centers_,
        columns=matrix.columns
    )

    centroids.index.name = "Cluster"

    # Create player-level cluster assignments.

    assignments = pd.DataFrame({
        "nfl_id": matrix.index.tolist(),
        "combine_position": position,
        "Experiment": experiment,
        "Representation": representation,
        "Cluster": final_labels
    })

    # Store distance to assigned cluster centroid.

    centroid_distances = final_model.transform(X)

    assignments["Centroid Distance"] = (
        centroid_distances[
            np.arange(len(X)),
            final_labels
        ]
    )

    selection_justification = (
        f"Selected provisionally using composite score "
        f"{selected['Selection Score']:.4f}, "
        f"silhouette {selected['Silhouette']:.4f}, "
        f"initialization ARI "
        f"{selected['Initialization ARI Mean']:.4f}, "
        f"subsample ARI "
        f"{selected['Subsample ARI Mean']:.4f}, "
        f"and minimum cluster size "
        f"{selected['Minimum Cluster Size']}."
    )

    if position not in cl_final_models:

        cl_final_models[position] = {}

    cl_final_models[position][experiment] = {
        "model": final_model,
        "representation": representation,
        "k": k,
        "matrix": matrix.copy(),
        "labels": final_labels.copy(),
        "assignments": assignments,
        "centroids": centroids,
        "metrics": final_metrics,
        "selection_record": selected.to_dict(),
        "selection_justification": (
            selection_justification
        ),
        "diagnostics": cl_detailed_diagnostics[key],
        "selected_features": cl_feature_sets[
            position
        ][experiment]["selected_features"]
    }

    cl_final_assignment_records.append(
        assignments
    )

cl_final_assignments = pd.concat(
    cl_final_assignment_records,
    ignore_index=True
)

print("\nSelected Clustering Models:")

display(
    cl_selected_models[
        [
            "Position",
            "Experiment",
            "Representation",
            "K",
            "Dimensions",
            "Silhouette",
            "Initialization ARI Mean",
            "Subsample ARI Mean",
            "Minimum Cluster Size",
            "Selection Score"
        ]
    ].round(4)
)

print("\nSelected Models Requiring Additional Review:")

cl_flagged_models = cl_selected_models[
    (
        cl_selected_models["Draft-Year Association Flag"]
    ) |
    (
        cl_selected_models["Coverage Difference Flag"]
    ) |
    (
        cl_selected_models["Low Stability Flag"]
    ) |
    (
        cl_selected_models["Cluster Size Stability Flag"]
    )
]

display(
    cl_flagged_models[
        [
            "Position",
            "Experiment",
            "Representation",
            "K",
            "Draft-Year Cramers V",
            "Coverage Mean Difference",
            "Subsample ARI Mean",
            "Subsample Size Pass Rate"
        ]
    ].round(4)
)


# ============================================================
# 6.9 - Hierarchical Clustering Comparison
# ============================================================

print("\nHIERARCHICAL CLUSTERING COMPARISON")
print("=" * 65)

for position, experiments in cl_final_models.items():

    cl_hierarchical_models[position] = {}

    for experiment, results in experiments.items():

        matrix = results["matrix"]

        X = matrix.to_numpy(dtype=float)

        k = results["k"]

        kmeans_labels = results["labels"]

        hierarchical_model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        hierarchical_labels = (
            hierarchical_model.fit_predict(X)
        )

        hierarchical_metrics = (
            evaluate_cluster_labels(
                X,
                hierarchical_labels
            )
        )

        algorithm_agreement = adjusted_rand_score(
            kmeans_labels,
            hierarchical_labels
        )

        cl_hierarchical_records.append({
            "Position": position,
            "Experiment": experiment,
            "Representation": results["representation"],
            "K": k,
            "K-Means Silhouette": (
                results["metrics"]["Silhouette"]
            ),
            "Hierarchical Silhouette": (
                hierarchical_metrics["Silhouette"]
            ),
            "K-Means Davies-Bouldin": (
                results["metrics"]["Davies-Bouldin"]
            ),
            "Hierarchical Davies-Bouldin": (
                hierarchical_metrics["Davies-Bouldin"]
            ),
            "K-Means Calinski-Harabasz": (
                results["metrics"]["Calinski-Harabasz"]
            ),
            "Hierarchical Calinski-Harabasz": (
                hierarchical_metrics["Calinski-Harabasz"]
            ),
            "Algorithm Agreement ARI": algorithm_agreement,
            "Hierarchical Minimum Cluster Size": (
                hierarchical_metrics["Minimum Cluster Size"]
            ),
            "Hierarchical Size Requirement Met": (
                hierarchical_metrics["Size Requirement Met"]
            )
        })

        hierarchical_assignments = pd.DataFrame({
            "nfl_id": matrix.index.tolist(),
            "combine_position": position,
            "Experiment": experiment,
            "Cluster": hierarchical_labels
        })

        cl_hierarchical_models[position][experiment] = {
            "model": hierarchical_model,
            "labels": hierarchical_labels,
            "assignments": hierarchical_assignments,
            "metrics": hierarchical_metrics,
            "agreement_ari": algorithm_agreement
        }

cl_hierarchical_summary = pd.DataFrame(
    cl_hierarchical_records
)

display(
    cl_hierarchical_summary.round(4)
)


# ============================================================
# 6.10 - Cross-Experiment Cluster Comparison
# ============================================================

print("\nCROSS-EXPERIMENT CLUSTER COMPARISON")
print("=" * 65)

cl_experiment_pairs = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C")
]

cl_experiment_contingencies = {}

for position, experiments in cl_final_models.items():

    for experiment_1, experiment_2 in (
        cl_experiment_pairs
    ):

        if (
            experiment_1 not in experiments or
            experiment_2 not in experiments
        ):

            continue

        results_1 = experiments[experiment_1]

        results_2 = experiments[experiment_2]

        assert (
            results_1["matrix"].index.tolist() ==
            results_2["matrix"].index.tolist()
        )

        labels_1 = results_1["labels"]

        labels_2 = results_2["labels"]

        agreement = adjusted_rand_score(
            labels_1,
            labels_2
        )

        contingency = pd.crosstab(
            pd.Series(
                labels_1,
                name=f"Experiment {experiment_1}"
            ),
            pd.Series(
                labels_2,
                name=f"Experiment {experiment_2}"
            )
        )

        cl_experiment_contingencies[
            (
                position,
                experiment_1,
                experiment_2
            )
        ] = contingency

        cl_comparison_records.append({
            "Position": position,
            "Comparison": (
                f"{experiment_1} vs {experiment_2}"
            ),
            "Experiment 1": experiment_1,
            "Experiment 2": experiment_2,
            "K1": results_1["k"],
            "K2": results_2["k"],
            "Players": len(labels_1),
            "Adjusted Rand Index": agreement
        })

cl_experiment_comparison = pd.DataFrame(
    cl_comparison_records
)

display(
    cl_experiment_comparison.round(4)
)

# Compare representation choices at the same K.
# This helps separate the effect of feature representation
# from differences in the selected number of clusters.

cl_representation_comparison_records = []

for position, experiments in cl_final_models.items():

    for experiment, results in experiments.items():

        k = results["k"]

        representations = cl_feature_sets[
            position
        ][experiment]["representations"]

        reference_key = (
            position,
            experiment,
            "Standardized",
            k
        )

        if reference_key not in cl_candidate_models:

            continue

        reference_labels = cl_candidate_models[
            reference_key
        ]["labels"]

        for representation in representations:

            if representation == "Standardized":

                continue

            comparison_key = (
                position,
                experiment,
                representation,
                k
            )

            if comparison_key not in cl_candidate_models:

                continue

            comparison = cl_candidate_models[
                comparison_key
            ]

            agreement = adjusted_rand_score(
                reference_labels,
                comparison["labels"]
            )

            cl_representation_comparison_records.append({
                "Position": position,
                "Experiment": experiment,
                "K": k,
                "Reference": "Standardized",
                "Comparison": representation,
                "Adjusted Rand Index": agreement,
                "Size Requirement Met": (
                    comparison["metrics"][
                        "Size Requirement Met"
                    ]
                )
            })

cl_representation_comparison = pd.DataFrame(
    cl_representation_comparison_records
)

print("\nRepresentation Comparisons at Fixed K:")

display(
    cl_representation_comparison.round(4)
)


# ============================================================
# Final Cluster Composition
# ============================================================

cl_assignment_metadata = (
    cl_final_assignments
    .merge(
        combined_player_features[
            [
                "nfl_id",
                "display_name",
                "draft_year",
                "nfl_position"
            ]
        ],
        on="nfl_id",
        how="left",
        validate="many_to_one"
    )
)

cl_cluster_size_summary = (
    cl_final_assignments
    .groupby(
        [
            "combine_position",
            "Experiment",
            "Cluster"
        ]
    )
    .size()
    .rename("Players")
    .reset_index()
)

cl_cluster_size_summary["Cluster Percentage"] = (
    cl_cluster_size_summary["Players"] /
    cl_cluster_size_summary
    .groupby(
        ["combine_position", "Experiment"]
    )["Players"]
    .transform("sum") * 100
)

cl_draft_year_composition = (
    cl_assignment_metadata
    .groupby(
        [
            "combine_position",
            "Experiment",
            "Cluster",
            "draft_year"
        ]
    )
    .size()
    .rename("Players")
    .reset_index()
)

print("\nFinal Cluster Sizes:")

display(
    cl_cluster_size_summary.round(2)
)

print("\nFinal Cluster Draft-Year Composition:")

display(
    cl_draft_year_composition
)


# ============================================================
# 6.11 - Clustering Visualizations
# ============================================================

print("\nCLUSTERING VISUALIZATIONS")
print("=" * 65)


# ------------------------------------------------------------
# Visualization 1: Best silhouette by representation
# ------------------------------------------------------------

cl_best_representation_scores = (
    cl_eligible_candidates
    .groupby(
        [
            "Position",
            "Experiment",
            "Representation"
        ]
    )["Silhouette"]
    .max()
    .reset_index()
)

fig, axes = plt.subplots(
    1,
    len(cl_positions),
    figsize=(22, 6),
    sharey=True
)

for ax, position in zip(
    np.atleast_1d(axes),
    cl_positions
):

    plot_data = cl_best_representation_scores[
        cl_best_representation_scores["Position"] ==
        position
    ]

    sns.barplot(
        data=plot_data,
        x="Representation",
        y="Silhouette",
        hue="Experiment",
        ax=ax
    )

    ax.set_title(position)

    ax.tick_params(
        axis="x",
        rotation=90
    )

    ax.set_xlabel("")

fig.suptitle(
    "Best Eligible Silhouette Score by Representation",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 2: Representative elbow curves
# ------------------------------------------------------------

fig, axes = plt.subplots(
    len(cl_positions),
    3,
    figsize=(15, 3.5 * len(cl_positions)),
    squeeze=False
)

for row_index, position in enumerate(cl_positions):

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        ax = axes[row_index, column_index]

        if experiment not in cl_final_models.get(
            position, {}
        ):

            ax.set_visible(False)

            continue

        selected = cl_final_models[
            position
        ][experiment]

        representation = selected["representation"]

        curve = cl_candidate_summary[
            (
                cl_candidate_summary["Position"] ==
                position
            ) &
            (
                cl_candidate_summary["Experiment"] ==
                experiment
            ) &
            (
                cl_candidate_summary["Representation"] ==
                representation
            )
        ].sort_values("K")

        ax.plot(
            curve["K"],
            curve["Inertia"],
            marker="o"
        )

        ax.axvline(
            selected["k"],
            linestyle="--",
            label="Selected K"
        )

        ax.set_title(
            f"{position}-{experiment}: "
            f"{representation}"
        )

        ax.set_xlabel("K")

        ax.set_ylabel("Inertia")

        ax.legend()

fig.suptitle(
    "Elbow Curves for Selected Feature Representations",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 3: Selected model quality
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

for ax, metric in zip(
    axes,
    [
        "Silhouette",
        "Davies-Bouldin",
        "Calinski-Harabasz"
    ]
):

    sns.barplot(
        data=cl_selected_models,
        x="Position",
        y=metric,
        hue="Experiment",
        ax=ax
    )

    ax.set_title(metric)

fig.suptitle(
    "Selected Model Internal Clustering Metrics",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 4: Stability comparison
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5)
)

sns.barplot(
    data=cl_selected_models,
    x="Position",
    y="Initialization ARI Mean",
    hue="Experiment",
    ax=axes[0]
)

axes[0].set_title(
    "Random Initialization Stability"
)

axes[0].set_ylim(-0.1, 1.05)

sns.barplot(
    data=cl_selected_models,
    x="Position",
    y="Subsample ARI Mean",
    hue="Experiment",
    ax=axes[1]
)

axes[1].set_title(
    "Player Subsampling Stability"
)

axes[1].set_ylim(-0.1, 1.05)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 5: Subsample stability distributions
# ------------------------------------------------------------

cl_selected_subsamples = (
    cl_subsample_summary.merge(
        cl_selected_models[cl_merge_columns],
        on=cl_merge_columns,
        how="inner",
        validate="many_to_one"
    )
)

plt.figure(figsize=(13, 6))

sns.boxplot(
    data=cl_selected_subsamples,
    x="Position",
    y="ARI",
    hue="Experiment"
)

plt.title(
    "Selected Model Subsampling Stability Distributions"
)

plt.ylabel("Adjusted Rand Index")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 6: Cross-experiment agreement
# ------------------------------------------------------------

cl_agreement_heatmap = (
    cl_experiment_comparison.pivot(
        index="Position",
        columns="Comparison",
        values="Adjusted Rand Index"
    )
)

plt.figure(figsize=(8, 5))

sns.heatmap(
    cl_agreement_heatmap,
    annot=True,
    fmt=".3f",
    vmin=-1,
    vmax=1,
    center=0,
    cmap="coolwarm"
)

plt.title(
    "Agreement Between Experimental Cluster Assignments"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 7: Algorithm agreement
# ------------------------------------------------------------

cl_algorithm_heatmap = (
    cl_hierarchical_summary.pivot(
        index="Position",
        columns="Experiment",
        values="Algorithm Agreement ARI"
    )
)

plt.figure(figsize=(8, 5))

sns.heatmap(
    cl_algorithm_heatmap,
    annot=True,
    fmt=".3f",
    vmin=-1,
    vmax=1,
    center=0,
    cmap="coolwarm"
)

plt.title(
    "K-Means vs Hierarchical Clustering Agreement"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 8: Final cluster size distributions
# ------------------------------------------------------------

fig, axes = plt.subplots(
    len(cl_positions),
    3,
    figsize=(14, 3 * len(cl_positions)),
    squeeze=False
)

for row_index, position in enumerate(cl_positions):

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        ax = axes[row_index, column_index]

        plot_data = cl_cluster_size_summary[
            (
                cl_cluster_size_summary[
                    "combine_position"
                ] == position
            ) &
            (
                cl_cluster_size_summary[
                    "Experiment"
                ] == experiment
            )
        ]

        if plot_data.empty:

            ax.set_visible(False)

            continue

        sns.barplot(
            data=plot_data,
            x="Cluster",
            y="Players",
            ax=ax
        )

        minimum_size = get_minimum_cluster_size(
            len(fs_common_players[position])
        )

        ax.axhline(
            minimum_size,
            linestyle="--",
            label="Minimum size"
        )

        ax.set_title(
            f"{position}: Experiment {experiment}"
        )

        ax.legend()

fig.suptitle(
    "Selected Cluster Size Distributions",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 9: Preliminary two-dimensional projections
# ------------------------------------------------------------

cl_projection_records = []

fig, axes = plt.subplots(
    len(cl_positions),
    3,
    figsize=(16, 4 * len(cl_positions)),
    squeeze=False
)

for row_index, position in enumerate(cl_positions):

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        ax = axes[row_index, column_index]

        if experiment not in cl_final_models.get(
            position, {}
        ):

            ax.set_visible(False)

            continue

        results = cl_final_models[
            position
        ][experiment]

        matrix = results["matrix"]

        X = matrix.to_numpy(dtype=float)

        # PCA is used here only for visualization.
        # Clustering assignments are not recalculated.

        if X.shape[1] >= 2:

            visualization_pca = PCA(
                n_components=2
            )

            coordinates = (
                visualization_pca.fit_transform(X)
            )

            variance = (
                visualization_pca.explained_variance_ratio_
            )

        else:

            coordinates = np.column_stack(
                [X[:, 0], np.zeros(len(X))]
            )

            variance = np.array([1.0, 0.0])

        projection = pd.DataFrame({
            "nfl_id": matrix.index.tolist(),
            "Position": position,
            "Experiment": experiment,
            "PC1": coordinates[:, 0],
            "PC2": coordinates[:, 1],
            "Cluster": results["labels"].astype(str)
        })

        cl_projection_records.append(
            projection
        )

        sns.scatterplot(
            data=projection,
            x="PC1",
            y="PC2",
            hue="Cluster",
            palette="tab10",
            s=45,
            alpha=0.8,
            ax=ax
        )

        ax.set_title(
            f"{position}-{experiment} | "
            f"K={results['k']}"
        )

        ax.set_xlabel(
            f"PC1 ({variance[0]:.1%})"
        )

        ax.set_ylabel(
            f"PC2 ({variance[1]:.1%})"
        )

fig.suptitle(
    "Preliminary Two-Dimensional Cluster Projections",
    fontsize=16
)

plt.tight_layout()
plt.show()

cl_cluster_projections = pd.concat(
    cl_projection_records,
    ignore_index=True
)


# ------------------------------------------------------------
# Visualization 10: Draft-year cluster composition
# ------------------------------------------------------------

fig, axes = plt.subplots(
    len(cl_positions),
    3,
    figsize=(15, 3.5 * len(cl_positions)),
    squeeze=False
)

for row_index, position in enumerate(cl_positions):

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        ax = axes[row_index, column_index]

        subset = cl_assignment_metadata[
            (
                cl_assignment_metadata[
                    "combine_position"
                ] == position
            ) &
            (
                cl_assignment_metadata[
                    "Experiment"
                ] == experiment
            )
        ]

        if subset.empty:

            ax.set_visible(False)

            continue

        composition = pd.crosstab(
            subset["Cluster"],
            subset["draft_year"],
            normalize="index"
        ) * 100

        composition.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            legend=False
        )

        ax.set_title(
            f"{position}-{experiment}"
        )

        ax.set_ylabel("Draft-Year Composition (%)")

        ax.set_ylim(0, 100)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        ax.legend(
            title="Draft Year",
            fontsize=8
        )

fig.suptitle(
    "Draft-Year Composition of Selected Clusters",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ============================================================
# 6.12 - Final Validation and Results Storage
# ============================================================

print("\nFINAL CLUSTERING VALIDATION")
print("=" * 65)

cl_validation_records = []

for position, experiments in cl_final_models.items():

    expected_ids = fs_common_players[position]

    for experiment, results in experiments.items():

        assignments = results["assignments"]

        assert assignments["nfl_id"].is_unique

        assert assignments["nfl_id"].tolist() == expected_ids

        assert len(assignments) == len(expected_ids)

        assert assignments["Cluster"].notna().all()

        assert (
            assignments["Cluster"].nunique() ==
            results["k"]
        )

        assert (
            assignments["Cluster"]
            .value_counts()
            .min() >=
            get_minimum_cluster_size(
                len(expected_ids)
            )
        )

        assert set(
            results["selected_features"]
        ).issubset(
            set(all_athletic_feature_columns)
        )

        cl_validation_records.append({
            "Position": position,
            "Experiment": experiment,
            "Players": len(assignments),
            "Clusters": results["k"],
            "Unique Player IDs": True,
            "Player Ordering Valid": True,
            "Cluster Size Valid": True,
            "Athletic Features Only": True
        })

cl_validation_summary = pd.DataFrame(
    cl_validation_records
)

# Check for duplicate player assignments within experiments.

assert not cl_final_assignments.duplicated(
    subset=[
        "nfl_id",
        "combine_position",
        "Experiment"
    ]
).any()

# Verify original engineered dataset remains unchanged.

pd.testing.assert_frame_equal(
    section5_features,
    combined_player_features
)

# Summarize experiment completion.

cl_expected_model_count = sum(
    len(experiments)
    for experiments in cl_feature_sets.values()
)

cl_actual_model_count = sum(
    len(experiments)
    for experiments in cl_final_models.values()
)

cl_all_models_completed = (
    cl_expected_model_count ==
    cl_actual_model_count
)

print("\nModel Validation Summary:")

display(cl_validation_summary)

print("\nFinal Selected Model Summary:")

display(
    cl_selected_models[
        [
            "Position",
            "Experiment",
            "Representation",
            "K",
            "Players",
            "Dimensions",
            "Silhouette",
            "Davies-Bouldin",
            "Calinski-Harabasz",
            "Initialization ARI Mean",
            "Subsample ARI Mean",
            "Minimum Cluster Size",
            "Selection Score"
        ]
    ].round(4)
)

# Store all clustering outputs.

section6_results.update({

    "parameters": cl_parameters,

    "candidate_summary": cl_candidate_summary,

    "candidate_models": cl_candidate_models,

    "eligible_candidates": cl_eligible_candidates,

    "shortlist_summary": cl_shortlist_summary,

    "initialization_summary": (
        cl_initialization_summary
    ),

    "subsample_summary": cl_subsample_summary,

    "stability_summary": cl_stability_summary,

    "bias_summary": cl_bias_summary,

    "detailed_diagnostics": (
        cl_detailed_diagnostics
    ),

    "model_selection": cl_model_selection,

    "selected_models": cl_selected_models,

    "flagged_models": cl_flagged_models,

    "final_models": cl_final_models,

    "final_assignments": cl_final_assignments,

    "assignment_metadata": cl_assignment_metadata,

    "hierarchical_models": cl_hierarchical_models,

    "hierarchical_summary": cl_hierarchical_summary,

    "experiment_comparison": (
        cl_experiment_comparison
    ),

    "experiment_contingencies": (
        cl_experiment_contingencies
    ),

    "representation_comparison": (
        cl_representation_comparison
    ),

    "cluster_size_summary": cl_cluster_size_summary,

    "draft_year_composition": (
        cl_draft_year_composition
    ),

    "cluster_projections": cl_cluster_projections,

    "validation_summary": cl_validation_summary,

    "skipped_configurations": pd.DataFrame(
        cl_skipped_records
    ),

    "all_models_completed": cl_all_models_completed
})

preprocessing_results["section6_results"] = (
    section6_results
)

section6_elapsed_time = (
    time.perf_counter() - section6_start_time
)

section6_results["elapsed_seconds"] = (
    section6_elapsed_time
)

print("\nSECTION 6 FINAL SUMMARY")
print("=" * 65)

print(
    f"Initial configurations evaluated: "
    f"{len(cl_candidate_summary)}"
)

print(
    f"Eligible configurations: "
    f"{len(cl_eligible_candidates)}"
)

print(
    f"Configurations evaluated for stability: "
    f"{len(cl_shortlist_summary)}"
)

print(
    f"Provisional models selected: "
    f"{cl_actual_model_count} / "
    f"{cl_expected_model_count}"
)

print(
    f"Unique players assigned: "
    f"{cl_final_assignments['nfl_id'].nunique()}"
)

print(
    f"Total player-experiment assignments: "
    f"{len(cl_final_assignments)}"
)

print(
    f"Hierarchical models evaluated: "
    f"{len(cl_hierarchical_summary)}"
)

print(
    f"Selected models requiring review: "
    f"{len(cl_flagged_models)}"
)

print(
    f"Execution time: "
    f"{section6_elapsed_time:.2f} seconds"
)

print("Original engineered dataset preserved: True")
print("Career outcomes excluded from clustering: True")
print("Selected model validation passed: True")

if cl_all_models_completed:

    print("All position-experiment models completed.")

else:

    print(
        "WARNING: Some position-experiment models "
        "require additional investigation."
    )

print("\nSection 6 results stored successfully.")
print("Section 6 execution completed.")
