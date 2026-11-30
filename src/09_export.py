# ============================================================
# Section 9: Final Results, Conclusions and Export
# ============================================================


# ============================================================
# 9.1 - Initialization and Results Consolidation
# ============================================================

import json
import sys
import platform
import hashlib
import time

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

section9_start_time = time.perf_counter()

section9_results = {}

FINAL_RANDOM_SEED = 42
FINAL_FIGURE_DPI = 300

# Use a separate directory for each export run.

final_run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

FINAL_OUTPUT_DIR = (
    OUTPUT_DIR / "final_results" / final_run_id
)

FINAL_DATA_DIR = FINAL_OUTPUT_DIR / "datasets"
FINAL_TABLE_DIR = FINAL_OUTPUT_DIR / "tables"
FINAL_FIGURE_DIR = FINAL_OUTPUT_DIR / "figures"
FINAL_DOC_DIR = FINAL_OUTPUT_DIR / "documentation"

for directory in [
    FINAL_OUTPUT_DIR,
    FINAL_DATA_DIR,
    FINAL_TABLE_DIR,
    FINAL_FIGURE_DIR,
    FINAL_DOC_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# Verify completion of previous analytical stages.

assert section7_results["interpretation_complete"]
assert section7_results["final_validation_passed"]

assert section8_results["validation_passed"]
assert section8_results["interpretation_complete"]

assert not section7_results["career_outcomes_used"]

final_primary = section6_results["primary_clustering"]

final_catalog = (
    section7_results["final_archetype_catalog"]
    .copy(deep=True)
)

final_assignments = (
    section7_results["named_assignments"]
    .copy(deep=True)
)

final_career_data = (
    section8_results["integrated_career_data"]
    .copy(deep=True)
)

final_original_features = (
    combined_player_features.copy(deep=True)
)

final_original_catalog = final_catalog.copy(deep=True)

final_original_assignments = (
    final_assignments.copy(deep=True)
)

final_experiments = {
    "A": "Traditional",
    "B2": "Mean-Centered Tracking",
    "C2": "Combined"
}

final_experiment_order = ["A", "B2", "C2"]

final_positions = sorted(
    final_assignments["Position"].unique()
)

final_export_manifest = []

print("SECTION 9: FINAL RESULTS AND EXPORT")
print("=" * 70)

print("Section 7 interpretation complete: True")
print("Section 8 interpretation complete: True")

print(f"Output directory: {FINAL_OUTPUT_DIR}")


# ============================================================
# 9.2 - Dataset and Methodology Summary
# ============================================================

final_dataset_summary = pd.DataFrame([
    {
        "Dataset": "Combine Results",
        "Original Rows": len(combine_results),
        "Cleaned Rows": len(combine_results_clean),
        "Original Columns": combine_results.shape[1],
        "Cleaned Columns": combine_results_clean.shape[1]
    },
    {
        "Dataset": "Combine Tracking",
        "Original Rows": len(combine_tracking),
        "Cleaned Rows": len(combine_tracking_clean),
        "Original Columns": combine_tracking.shape[1],
        "Cleaned Columns": combine_tracking_clean.shape[1]
    },
    {
        "Dataset": "Players",
        "Original Rows": len(players),
        "Cleaned Rows": len(players_clean),
        "Original Columns": players.shape[1],
        "Cleaned Columns": players_clean.shape[1]
    },
    {
        "Dataset": "Career Success",
        "Original Rows": len(career_success),
        "Cleaned Rows": len(career_success_clean),
        "Original Columns": career_success.shape[1],
        "Cleaned Columns": career_success_clean.shape[1]
    }
])

final_dataset_summary["Rows Removed"] = (
    final_dataset_summary["Original Rows"]
    - final_dataset_summary["Cleaned Rows"]
)

# Summarize analytical scale.

final_project_summary = pd.DataFrame([
    {
        "Measurement": "Original Players",
        "Value": combined_player_features["nfl_id"].nunique()
    },
    {
        "Measurement": "Analytical Players",
        "Value": final_assignments["nfl_id"].nunique()
    },
    {
        "Measurement": "Excluded Players",
        "Value": (
            combined_player_features["nfl_id"].nunique()
            - final_assignments["nfl_id"].nunique()
        )
    },
    {
        "Measurement": "Position Groups",
        "Value": len(final_positions)
    },
    {
        "Measurement": "Draft Classes",
        "Value": combined_player_features["draft_year"].nunique()
    },
    {
        "Measurement": "Cleaned Tracking Observations",
        "Value": len(combine_tracking_clean)
    },
    {
        "Measurement": "Tracking Attempts",
        "Value": len(attempt_features)
    },
    {
        "Measurement": "Traditional Athletic Features",
        "Value": len(traditional_feature_columns)
    },
    {
        "Measurement": "Engineered Tracking Features",
        "Value": len(tracking_feature_columns)
    },
    {
        "Measurement": "Total Athletic Features",
        "Value": len(all_athletic_feature_columns)
    },
    {
        "Measurement": "Original Clustering Configurations",
        "Value": len(cl_candidate_summary)
    },
    {
        "Measurement": "Adjusted Clustering Configurations",
        "Value": len(adj_candidate_summary)
    },
    {
        "Measurement": "Primary Clustering Models",
        "Value": len(final_primary["model_summary"])
    },
    {
        "Measurement": "Final Athletic Archetypes",
        "Value": len(final_catalog)
    },
    {
        "Measurement": "Player-Archetype Assignments",
        "Value": len(final_assignments)
    },
    {
        "Measurement": "Career Association Models",
        "Value": len(cs_regression_summary)
    },
    {
        "Measurement": "Available Sensitivity Models",
        "Value": int(
            cs_sensitivity_summary["Model Available"].sum()
        )
    }
])

# Analytical sample retention by position.

final_original_counts = (
    combined_player_features
    .groupby("combine_position")["nfl_id"]
    .nunique()
    .rename("Original Players")
)

final_retained_counts = (
    final_assignments
    .groupby("Position")["nfl_id"]
    .nunique()
    .rename("Retained Players")
)

final_retention_summary = pd.concat(
    [
        final_original_counts,
        final_retained_counts
    ],
    axis=1
).rename_axis("Position").reset_index()

final_retention_summary["Excluded Players"] = (
    final_retention_summary["Original Players"]
    - final_retention_summary["Retained Players"]
)

final_retention_summary["Retention Percentage"] = (
    final_retention_summary["Retained Players"]
    / final_retention_summary["Original Players"]
    * 100
)

# Analytical sample retention by draft year.

final_retained_ids = set(
    final_assignments["nfl_id"]
)

final_year_retention = (
    combined_player_features
    .assign(
        Retained=lambda data: data["nfl_id"].isin(
            final_retained_ids
        )
    )
    .groupby("draft_year")
    .agg(
        Original_Players=("nfl_id", "nunique"),
        Retained_Players=("Retained", "sum")
    )
    .reset_index()
)

final_year_retention["Retention Percentage"] = (
    final_year_retention["Retained_Players"]
    / final_year_retention["Original_Players"]
    * 100
)

# Final selected feature counts.

final_feature_records = []

for position in final_positions:

    for experiment in final_experiment_order:

        feature_set = (
            final_primary["feature_sets"]
            [position][experiment]
        )

        model = (
            final_primary["models"]
            [position][experiment]
        )

        selected = feature_set["selected_features"]

        final_feature_records.append({
            "Position": position,
            "Experiment": experiment,
            "Players": len(feature_set["player_ids"]),
            "Traditional Features": sum(
                feature in traditional_feature_columns
                for feature in selected
            ),
            "Tracking Features": sum(
                feature in tracking_feature_columns
                for feature in selected
            ),
            "Total Selected Features": len(selected),
            "Representation": model["representation"],
            "Model Dimensions": model["matrix"].shape[1],
            "Clusters": model["k"]
        })

final_feature_summary = pd.DataFrame(
    final_feature_records
)

print("\nDATASET SUMMARY")
print("=" * 70)

display(final_dataset_summary)

print("\nPROJECT SCALE")

display(final_project_summary)

print("\nPLAYER RETENTION")

display(final_retention_summary.round(2))

print("\nFINAL SELECTED FEATURE SETS")

display(final_feature_summary)


# ============================================================
# 9.3 - Final Experimental Comparison
# ============================================================

# One row per position-specific clustering model.
# Do not average model metrics across repeated archetype rows.

final_model_comparison = (
    final_catalog.groupby(
        ["Position", "Experiment"],
        as_index=False
    )
    .agg(
        Players=("Players", "sum"),
        Archetypes=("Archetype ID", "nunique"),
        Representation=("Representation", "first"),
        Silhouette=("Silhouette", "first"),
        Initialization_ARI=("Initialization ARI", "first"),
        Subsample_ARI=("Subsample ARI", "first"),
        Draft_Year_Cramers_V=(
            "Draft-Year Cramers V",
            "first"
        ),
        Flagged_Archetypes=(
            "Review Flag Count",
            lambda values: int((values > 0).sum())
        )
    )
)

final_model_comparison["Experiment Name"] = (
    final_model_comparison["Experiment"]
    .map(final_experiments)
)

final_clustering_summary = (
    final_model_comparison.groupby("Experiment")
    .agg(
        Position_Models=("Position", "count"),
        Archetypes=("Archetypes", "sum"),
        Player_Assignments=("Players", "sum"),
        Mean_Silhouette=("Silhouette", "mean"),
        Mean_Initialization_ARI=(
            "Initialization_ARI",
            "mean"
        ),
        Mean_Subsample_ARI=("Subsample_ARI", "mean"),
        Mean_Draft_Year_Cramers_V=(
            "Draft_Year_Cramers_V",
            "mean"
        ),
        Flagged_Archetypes=("Flagged_Archetypes", "sum")
    )
    .reindex(final_experiment_order)
    .reset_index()
)

# Compare draft-year association before and after adjustment.

final_confounding_records = []

for position in final_positions:

    for original, adjusted in [
        ("B", "B2"),
        ("C", "C2")
    ]:

        original_model = (
            cl_final_models[position][original]
        )

        adjusted_model = (
            adj_final_models[position][adjusted]
        )

        original_v = float(
            original_model["selection_record"][
                "Draft-Year Cramers V"
            ]
        )

        adjusted_v = float(
            adjusted_model["selection_record"][
                "Draft-Year Cramers V"
            ]
        )

        final_confounding_records.append({
            "Position": position,
            "Original Experiment": original,
            "Adjusted Experiment": adjusted,
            "Original Cramers V": original_v,
            "Adjusted Cramers V": adjusted_v,
            "Absolute Reduction": original_v - adjusted_v
        })

final_confounding_comparison = pd.DataFrame(
    final_confounding_records
)

final_confounding_summary = (
    final_confounding_comparison.groupby(
        [
            "Original Experiment",
            "Adjusted Experiment"
        ],
        as_index=False
    )
    .agg(
        Mean_Original_Cramers_V=(
            "Original Cramers V",
            "mean"
        ),
        Mean_Adjusted_Cramers_V=(
            "Adjusted Cramers V",
            "mean"
        ),
        Mean_Reduction=(
            "Absolute Reduction",
            "mean"
        )
    )
)

final_hierarchical_comparison = (
    cl_hierarchical_summary.copy()
)

final_cluster_agreement = (
    section7_results["experiment_comparison"]
    .copy()
)

final_adjustment_robustness = (
    section7_results["robustness_comparison"]
    .copy()
)

print("\nFINAL CLUSTERING COMPARISON")
print("=" * 70)

display(final_model_comparison.round(4))

display(final_clustering_summary.round(4))

print("\nDRAFT-YEAR CONFOUNDING BEFORE AND AFTER ADJUSTMENT")

display(final_confounding_comparison.round(4))

display(final_confounding_summary.round(4))

print("\nAGREEMENT BETWEEN PRIMARY EXPERIMENTS")

display(final_cluster_agreement.round(4))

print("\nTRACKING ADJUSTMENT ROBUSTNESS")

display(final_adjustment_robustness.round(4))


# ============================================================
# 9.4 - Final Athletic Archetype Catalog
# ============================================================

final_catalog["Requires Caution"] = (
    final_catalog["Review Flag Count"] > 0
)

final_catalog = (
    final_catalog.sort_values(
        ["Position", "Experiment", "Cluster"]
    )
    .reset_index(drop=True)
)

final_combined_catalog = (
    final_catalog[
        final_catalog["Experiment"] == "C2"
    ]
    .copy()
    .reset_index(drop=True)
)

final_representative_players = (
    section7_results["named_representative_players"]
    .copy()
)

final_distinguishing_features = (
    section7_results["distinguishing_features"]
    .copy()
)

final_top_features = (
    section7_results["top_features"]
    .copy()
)

final_archetype_summary = (
    final_catalog.groupby(
        ["Position", "Experiment"],
        as_index=False
    )
    .agg(
        Archetypes=("Archetype ID", "nunique"),
        Players=("Players", "sum"),
        Minimum_Archetype_Size=("Players", "min"),
        Maximum_Archetype_Size=("Players", "max"),
        Flagged_Archetypes=("Requires Caution", "sum"),
        Distinguishing_Features=(
            "Distinguishing Feature Count",
            "sum"
        )
    )
)

print("\nFINAL ATHLETIC ARCHETYPE CATALOG")
print("=" * 70)

display(
    final_catalog[
        [
            "Archetype ID",
            "Archetype Name",
            "Players",
            "Distinguishing Feature Count",
            "Requires Caution"
        ]
    ]
)

print("\nCOMBINED-FEATURE ATHLETIC ARCHETYPES")

display(
    final_combined_catalog[
        [
            "Position",
            "Archetype Name",
            "Players",
            "Archetype Description",
            "Football Interpretation",
            "Requires Caution"
        ]
    ]
)

print("\nARCHETYPE SUMMARY")

display(final_archetype_summary)


# ============================================================
# 9.5 - Final Career Success Findings
# ============================================================

final_career_comparison = (
    section8_results["experiment_comparison"]
    .copy()
)

final_career_experiment_summary = (
    section8_results["experiment_summary"]
    .copy()
)

final_position_findings = (
    section8_results["final_position_summary"]
    .copy()
)

final_archetype_career_summary = (
    section8_results["archetype_career_summary"]
    .copy()
)

final_primary_effects = (
    section8_results["effect_intervals"]
    .loc[
        lambda data: (
            data["Outcome"]
            == "position_snaps_year_percentile"
        )
    ]
    .copy()
)

final_primary_regression = (
    section8_results["regression_summary"]
    .loc[
        lambda data: data["Outcome"] == "position_snaps"
    ]
    .copy()
)

final_primary_omnibus = (
    section8_results["omnibus_tests"]
    .loc[
        lambda data: (
            data["Outcome"]
            == "position_snaps_year_percentile"
        )
    ]
    .copy()
)

final_statistical_summary = pd.DataFrame([
    {
        "Analysis": "Omnibus Tests",
        "Available": int(
            cs_omnibus_tests["Test Available"].sum()
        ),
        "Significant After FDR": int(
            cs_omnibus_tests["Significant"].sum()
        )
    },
    {
        "Analysis": "Pairwise Tests",
        "Available": int(
            cs_pairwise_tests["Test Available"].sum()
        ),
        "Significant After FDR": int(
            cs_pairwise_tests["Significant"].sum()
        )
    },
    {
        "Analysis": "Binary Outcome Tests",
        "Available": int(
            cs_binary_tests["Test Available"].sum()
        ),
        "Significant After FDR": int(
            cs_binary_tests["Significant"].sum()
        )
    },
    {
        "Analysis": "Primary Adjusted Regression Models",
        "Available": len(final_primary_regression),
        "Significant After FDR": int(
            final_primary_regression["Significant"].sum()
        )
    },
    {
        "Analysis": "Primary Year-Relative Omnibus Tests",
        "Available": int(
            final_primary_omnibus["Test Available"].sum()
        ),
        "Significant After FDR": int(
            final_primary_omnibus["Significant"].sum()
        )
    }
])

# Combine clustering and career evaluation metrics.

final_integrated_comparison = (
    final_model_comparison.merge(
        final_career_comparison[
            [
                "Position",
                "Experiment",
                "Incremental R2",
                "Incremental Adjusted R2",
                "Partial R2",
                "BIC Improvement",
                "Rank Effect Size",
                "Adjusted P-Value",
                "Significant"
            ]
        ],
        on=["Position", "Experiment"],
        how="left",
        validate="one_to_one"
    )
)

print("\nFINAL CAREER SUCCESS COMPARISON")
print("=" * 70)

display(
    final_career_experiment_summary.round(4)
)

print("\nPOSITION-SPECIFIC FINDINGS")

display(final_position_findings.round(4))

print("\nSTATISTICAL EVIDENCE")

display(final_statistical_summary)

print("\nINTEGRATED CLUSTERING AND CAREER COMPARISON")

display(final_integrated_comparison.round(4))


# ============================================================
# 9.6 - Final Research Visualizations
# ============================================================

final_palette = {
    "A": "#52789C",
    "B2": "#D49A52",
    "C2": "#548C78"
}

final_saved_figures = {}


def save_final_figure(fig, filename):

    path = FINAL_FIGURE_DIR / f"{filename}.png"

    fig.savefig(
        path,
        dpi=FINAL_FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    final_saved_figures[filename] = str(path)

    plt.show()

    plt.close(fig)


# ------------------------------------------------------------
# Figure 1: Analytical sample retention
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

positions = final_retention_summary["Position"]

ax.bar(
    positions,
    final_retention_summary["Retained Players"],
    label="Retained",
    color="#52789C"
)

ax.bar(
    positions,
    final_retention_summary["Excluded Players"],
    bottom=final_retention_summary["Retained Players"],
    label="Excluded",
    color="#C9C9C9"
)

for i, row in final_retention_summary.iterrows():

    ax.text(
        i,
        row["Retained Players"] / 2,
        f"{int(row['Retained Players'])}",
        ha="center",
        va="center",
        color="white",
        fontweight="bold"
    )

    ax.text(
        i,
        row["Original Players"] + 2,
        f"{row['Retention Percentage']:.1f}%",
        ha="center"
    )

ax.set_title("Analytical Sample Retention by Position")
ax.set_xlabel("Position Group")
ax.set_ylabel("Players")
ax.legend()

fig.tight_layout()

save_final_figure(
    fig,
    "01_player_retention"
)


# ------------------------------------------------------------
# Figure 2: Clustering separation and stability
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

for ax, metric, title in [
    (
        axes[0],
        "Silhouette",
        "Cluster Separation"
    ),
    (
        axes[1],
        "Subsample_ARI",
        "Subsampling Stability"
    )
]:

    sns.barplot(
        data=final_model_comparison,
        x="Position",
        y=metric,
        hue="Experiment",
        hue_order=final_experiment_order,
        palette=final_palette,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Position Group")

axes[0].set_ylabel("Silhouette Score")
axes[1].set_ylabel("Adjusted Rand Index")

fig.suptitle(
    "Primary Clustering Model Evaluation",
    fontsize=15
)

fig.tight_layout()

save_final_figure(
    fig,
    "02_clustering_evaluation"
)


# ------------------------------------------------------------
# Figure 3: Draft-year confounding
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5),
    sharey=True
)

for ax, original in zip(
    axes,
    ["B", "C"]
):

    plot_data = (
        final_confounding_comparison[
            final_confounding_comparison[
                "Original Experiment"
            ] == original
        ]
        .melt(
            id_vars="Position",
            value_vars=[
                "Original Cramers V",
                "Adjusted Cramers V"
            ],
            var_name="Adjustment",
            value_name="Cramers V"
        )
    )

    sns.barplot(
        data=plot_data,
        x="Position",
        y="Cramers V",
        hue="Adjustment",
        palette=["#B66E55", "#548C78"],
        ax=ax
    )

    ax.set_title(
        "Tracking Only"
        if original == "B"
        else "Combined Features"
    )

    ax.set_ylim(0, 1.05)

    ax.set_xlabel("Position Group")

    ax.set_ylabel("Draft-Year Cramer's V")

fig.suptitle(
    "Draft-Year Association Before and After Adjustment",
    fontsize=15
)

fig.tight_layout()

save_final_figure(
    fig,
    "03_draft_year_confounding"
)


# ------------------------------------------------------------
# Figure 4: Final archetype distributions
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 8))

plot_data = final_combined_catalog.copy()

plot_data["Label"] = (
    plot_data["Position"]
    + " | "
    + plot_data["Archetype Name"]
)

ax.barh(
    plot_data["Label"],
    plot_data["Players"],
    color=[
        "#B0B0B0" if caution else "#548C78"
        for caution in plot_data["Requires Caution"]
    ]
)

for i, value in enumerate(plot_data["Players"]):

    ax.text(
        value + 1,
        i,
        str(value),
        va="center"
    )

ax.invert_yaxis()

ax.set_xlim(
    0,
    plot_data["Players"].max() * 1.15
)

ax.set_title("Final Combined-Feature Athletic Archetypes")
ax.set_xlabel("Players")
ax.set_ylabel("Athletic Archetype")

from matplotlib.patches import Patch

ax.legend(
    handles=[
        Patch(
            color="#548C78",
            label="No review flags"
        ),
        Patch(
            color="#B0B0B0",
            label="Additional caution required"
        )
    ]
)

fig.tight_layout()

save_final_figure(
    fig,
    "04_combined_archetype_distribution"
)


# ------------------------------------------------------------
# Figure 5: Combined-feature PCA projections
# ------------------------------------------------------------

# Project the existing fitted model matrices into two
# dimensions for visualization only.
# No clustering assignments are changed.

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 10)
)

axes = axes.flatten()

for i, position in enumerate(final_positions):

    model = final_primary["models"][position]["C2"]

    matrix = np.asarray(model["matrix"])

    labels = np.asarray(model["labels"])

    if matrix.shape[1] >= 2:

        projection = PCA(
            n_components=2
        ).fit_transform(matrix)

    else:

        projection = np.column_stack([
            matrix[:, 0],
            np.zeros(len(matrix))
        ])

    plot_data = pd.DataFrame({
        "PC1": projection[:, 0],
        "PC2": projection[:, 1],
        "Cluster": labels.astype(str)
    })

    sns.scatterplot(
        data=plot_data,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        alpha=0.8,
        ax=axes[i]
    )

    axes[i].set_title(
        f"{position}: Combined Archetypes"
    )

for i in range(
    len(final_positions),
    len(axes)
):

    axes[i].set_visible(False)

fig.suptitle(
    "Two-Dimensional Projections of Combined Clustering Spaces",
    fontsize=15
)

fig.tight_layout()

save_final_figure(
    fig,
    "05_combined_archetype_projections"
)


# ------------------------------------------------------------
# Figure 6: Combined archetype feature profiles
# ------------------------------------------------------------

for position in final_positions:

    plot_data = (
        section7_results["category_profiles"]
        .loc[
            lambda data: (
                (data["Position"] == position)
                & (data["Experiment"] == "C2")
            )
        ]
        .copy()
    )

    if plot_data.empty:

        continue

    # Retrieve standardized feature-level profiles
    # using the existing interpretation results.

    profile_data = (
        section7_results["feature_differences"]
        .loc[
            lambda data: (
                (data["Position"] == position)
                & (data["Experiment"] == "C2")
                & data["Eligible"]
            )
        ]
        .copy()
    )

    top_features = (
        profile_data.groupby("Feature")[
            "Absolute Mean Z"
        ]
        .max()
        .nlargest(12)
        .index
    )

    heatmap_data = (
        profile_data[
            profile_data["Feature"].isin(top_features)
        ]
        .pivot(
            index="Feature",
            columns="Archetype ID",
            values="Observed Mean Z"
        )
        .reindex(top_features)
    )

    if heatmap_data.empty:

        continue

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        center=0,
        vmin=-2,
        vmax=2,
        cmap="RdBu_r",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        f"{position}: Combined Archetype Feature Profiles"
    )

    ax.set_xlabel("Archetype")
    ax.set_ylabel("Athletic Feature")

    fig.tight_layout()

    save_final_figure(
        fig,
        f"06_{position}_feature_profiles"
    )


# ------------------------------------------------------------
# Figure 7: Career outcome explanatory value
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

plot_data = final_career_comparison.copy()

plot_data["Adjusted R2 Improvement PP"] = (
    plot_data["Incremental Adjusted R2"] * 100
)

sns.barplot(
    data=plot_data,
    x="Position",
    y="Adjusted R2 Improvement PP",
    hue="Experiment",
    hue_order=final_experiment_order,
    palette=final_palette,
    ax=ax
)

ax.axhline(
    0,
    color="gray",
    linestyle="--"
)

ax.set_title(
    "Additional Career Outcome Explanatory Value"
)

ax.set_xlabel("Position Group")

ax.set_ylabel(
    "Adjusted R² Improvement (Percentage Points)"
)

fig.tight_layout()

save_final_figure(
    fig,
    "07_career_explanatory_value"
)


# ------------------------------------------------------------
# Figure 8: Combined archetype career profiles
# ------------------------------------------------------------

final_career_heatmap = (
    final_archetype_career_summary[
        final_archetype_career_summary["Experiment"] == "C2"
    ]
    .set_index("Archetype ID")
    [
        [
            "Mean_Snaps_Percentile",
            "Participation_Rate",
            "Starting_Rate"
        ]
    ]
    .copy()
)

final_career_heatmap[
    ["Participation_Rate", "Starting_Rate"]
] *= 100

final_career_heatmap.columns = [
    "Mean Snap Percentile",
    "Participation (%)",
    "Starting Experience (%)"
]

fig, ax = plt.subplots(figsize=(9, 8))

sns.heatmap(
    final_career_heatmap,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    ax=ax
)

ax.set_title("Combined Archetype Career Outcome Profiles")
ax.set_xlabel("Career Outcome")
ax.set_ylabel("Archetype")

fig.tight_layout()

save_final_figure(
    fig,
    "08_combined_career_profiles"
)


# ------------------------------------------------------------
# Figure 9: Wide receiver tracking archetypes
# ------------------------------------------------------------

final_wr_data = (
    final_career_data[
        (final_career_data["Position"] == "WR")
        & (final_career_data["Experiment"] == "B2")
    ]
    .copy()
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 6)
)

for ax, outcome, ylabel in [
    (
        axes[0],
        "position_snaps",
        "Career Offensive Snaps"
    ),
    (
        axes[1],
        "position_snaps_year_percentile",
        "Within-Year Snap Percentile"
    )
]:

    sns.boxplot(
        data=final_wr_data,
        x="Archetype Name",
        y=outcome,
        color="#8CA8C7",
        ax=ax
    )

    sns.stripplot(
        data=final_wr_data,
        x="Archetype Name",
        y=outcome,
        color="black",
        alpha=0.45,
        size=4,
        ax=ax
    )

    ax.set_xlabel("Tracking-Based Archetype")

    ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x",
        rotation=15
    )

axes[1].axhline(
    50,
    color="gray",
    linestyle="--"
)

fig.suptitle(
    "Wide Receiver Tracking Archetypes and Career Utilization",
    fontsize=15
)

fig.tight_layout()

save_final_figure(
    fig,
    "09_wide_receiver_career_outcomes"
)


# ------------------------------------------------------------
# Figure 10: Primary career outcome effect sizes
# ------------------------------------------------------------

plot_data = (
    final_primary_effects
    .sort_values(
        ["Position", "Experiment", "Archetype A"]
    )
    .reset_index(drop=True)
)

plot_data["Comparison"] = (
    plot_data["Archetype A"]
    + " vs "
    + plot_data["Archetype B"]
)

fig, ax = plt.subplots(
    figsize=(11, max(6, len(plot_data) * 0.4))
)

for i, row in plot_data.iterrows():

    color = final_palette[row["Experiment"]]

    ax.hlines(
        y=i,
        xmin=row["CI Lower"],
        xmax=row["CI Upper"],
        color=color,
        linewidth=2
    )

    ax.scatter(
        row["Cliffs Delta"],
        i,
        color=color,
        s=45
    )

ax.axvline(
    0,
    color="gray",
    linestyle="--"
)

ax.set_yticks(range(len(plot_data)))

ax.set_yticklabels(plot_data["Comparison"])

ax.invert_yaxis()

ax.set_xlim(-1.05, 1.05)

ax.set_xlabel(
    "Cliff's Delta (Individual 95% Bootstrap CI)"
)

ax.set_title(
    "Year-Relative Career Playing-Time Effect Sizes"
)

fig.tight_layout()

save_final_figure(
    fig,
    "10_career_effect_sizes"
)

print(
    f"\nFinal figures generated: "
    f"{len(final_saved_figures)}"
)


# ============================================================
# 9.7 - Research Question Evaluation
# ============================================================

final_research_questions = pd.DataFrame([
    {
        "Research Question": 1,
        "Question": (
            "Can unsupervised machine learning identify "
            "meaningful athletic archetypes within NFL "
            "position groups?"
        ),
        "Conclusion": (
            "Position-specific clustering identified "
            "33 interpretable candidate athletic archetypes "
            "across five position groups and three primary "
            "experimental feature sets."
        ),
        "Supporting Evidence": (
            "Athletic feature profiles, representative "
            "players, cluster stability and distinguishing "
            "feature measurements."
        ),
        "Evidence Assessment": (
            "Supported with clustering quality limitations"
        ),
        "Limitation": (
            "Some archetypes exhibit weak separation, "
            "limited stability or few distinguishing features. "
            "Football roles were not independently validated."
        )
    },
    {
        "Research Question": 2,
        "Question": (
            "How does incorporating combine tracking data "
            "affect the quality, stability and characteristics "
            "of identified athletic archetypes?"
        ),
        "Conclusion": (
            "Tracking measurements introduce complementary "
            "movement characteristics and alter cluster "
            "composition. Unadjusted tracking measurements "
            "also introduce substantial draft-year association."
        ),
        "Supporting Evidence": (
            "Cross-experiment cluster agreement, movement "
            "feature profiles, draft-year classification, "
            "adjustment experiments and stability comparisons."
        ),
        "Evidence Assessment": (
            "Supported; benefits are position-dependent"
        ),
        "Limitation": (
            "Tracking-inclusive models generally exhibit "
            "lower silhouette scores. Draft-year adjustment "
            "does not guarantee removal of all cohort effects."
        )
    },
    {
        "Research Question": 3,
        "Question": (
            "Are certain athletic archetypes associated with "
            "greater NFL career success, and does tracking "
            "provide additional career-related insight?"
        ),
        "Conclusion": (
            "Preliminary position-dependent associations "
            "were observed, particularly among wide receivers. "
            "Tracking-inclusive models do not demonstrate "
            "universal superiority."
        ),
        "Supporting Evidence": (
            "Draft-year-adjusted regression, rank-based "
            "comparisons, effect sizes, confidence intervals "
            "and sensitivity analyses."
        ),
        "Evidence Assessment": (
            "Preliminary; primary regression evidence "
            "remains inconclusive"
        ),
        "Limitation": (
            "No primary career outcome regression achieved "
            "statistical significance after multiple "
            "comparison correction. Career utilization "
            "is not equivalent to direct player performance."
        )
    }
])

print("\nRESEARCH QUESTION EVALUATION")
print("=" * 70)

for _, row in final_research_questions.iterrows():

    print(
        f"\nResearch Question "
        f"{row['Research Question']}"
    )

    print(row["Question"])

    print("\nConclusion:")
    print(row["Conclusion"])

    print("\nEvidence Assessment:")
    print(row["Evidence Assessment"])

    print("\nLimitation:")
    print(row["Limitation"])


# ============================================================
# 9.8 - Contributions, Limitations and Future Research
# ============================================================

final_contributions = pd.DataFrame([
    {
        "Contribution": "Tracking Feature Engineering",
        "Description": (
            "Converted observation-level combine tracking "
            "data into position-relevant player-level "
            "movement measurements."
        )
    },
    {
        "Contribution": "Controlled Experimental Comparison",
        "Description": (
            "Compared traditional, tracking-only and "
            "combined feature sets using matched "
            "position-specific analytical samples."
        )
    },
    {
        "Contribution": "Draft-Year Confounding Discovery",
        "Description": (
            "Identified substantial draft-year association "
            "in unadjusted tracking measurements and "
            "initial clustering assignments."
        )
    },
    {
        "Contribution": "Tracking Adjustment Evaluation",
        "Description": (
            "Compared within-year mean-centering, "
            "standardization and feature exclusion."
        )
    },
    {
        "Contribution": "Archetype Interpretation",
        "Description": (
            "Developed named athletic profiles using "
            "distinguishing features, representative "
            "players and reliability diagnostics."
        )
    },
    {
        "Contribution": "Career Success Analysis",
        "Description": (
            "Evaluated professional utilization through "
            "draft-year-adjusted statistical associations "
            "and sensitivity analyses."
        )
    }
])

final_limitations = pd.DataFrame([
    {
        "Category": "Sample Size",
        "Limitation": (
            "The analytical sample contains 479 of 510 "
            "original players, with relatively small "
            "position-specific and archetype samples."
        )
    },
    {
        "Category": "Sample Selection",
        "Limitation": (
            "Coverage requirements may introduce "
            "selection effects by excluding players "
            "with incomplete measurements."
        )
    },
    {
        "Category": "Tracking Measurement",
        "Limitation": (
            "Tracking measurement units and recording "
            "protocols were not independently verified."
        )
    },
    {
        "Category": "Tracking Attempts",
        "Limitation": (
            "Recording quality checks do not establish "
            "official drill completion or performance time."
        )
    },
    {
        "Category": "Draft-Year Adjustment",
        "Limitation": (
            "Within-year adjustment may remove genuine "
            "between-class athletic differences along "
            "with measurement-related differences."
        )
    },
    {
        "Category": "Draft-Year Adjustment",
        "Limitation": (
            "Near-zero corrected Cramer's V does not "
            "establish complete independence from "
            "draft-year effects."
        )
    },
    {
        "Category": "Dimensionality",
        "Limitation": (
            "Tracking feature dimensions remain large "
            "relative to available player samples."
        )
    },
    {
        "Category": "Clustering",
        "Limitation": (
            "K-means produces partitions even when "
            "athletic characteristics form a continuum "
            "rather than distinct natural groups."
        )
    },
    {
        "Category": "Clustering Evaluation",
        "Limitation": (
            "Silhouette scores calculated in different "
            "feature spaces are not strictly comparable."
        )
    },
    {
        "Category": "Clustering Stability",
        "Limitation": (
            "Subsampling stability conditions on "
            "previously fitted preprocessing and "
            "does not refit the complete pipeline."
        )
    },
    {
        "Category": "Archetype Interpretation",
        "Limitation": (
            "Fourteen archetypes retain review flags. "
            "Archetype names are descriptive rather "
            "than independently verified football roles."
        )
    },
    {
        "Category": "Career Exposure",
        "Limitation": (
            "Exact career observation periods were "
            "not independently verified."
        )
    },
    {
        "Category": "Career Success",
        "Limitation": (
            "Career snaps measure professional utilization "
            "rather than direct football performance."
        )
    },
    {
        "Category": "Statistical Inference",
        "Limitation": (
            "Small samples, skewed outcomes and multiple "
            "comparisons limit statistical power."
        )
    },
    {
        "Category": "Statistical Inference",
        "Limitation": (
            "Career association uncertainty does not "
            "fully incorporate clustering uncertainty."
        )
    },
    {
        "Category": "Experimental Comparison",
        "Limitation": (
            "Alternative archetype regressions do not "
            "directly isolate tracking effects conditional "
            "on traditional athletic measurements."
        )
    },
    {
        "Category": "Causation",
        "Limitation": (
            "Observed associations do not establish "
            "causal relationships."
        )
    },
    {
        "Category": "Generalization",
        "Limitation": (
            "Supervised out-of-sample career success "
            "prediction was outside the final project scope."
        )
    }
])

final_future_research = pd.DataFrame([
    {
        "Direction": "Expanded Player Samples",
        "Description": (
            "Include additional draft classes and "
            "position groups."
        )
    },
    {
        "Direction": "Tracking Measurement Validation",
        "Description": (
            "Verify measurement units, calibration "
            "and recording protocols."
        )
    },
    {
        "Direction": "Comparable Career Exposure",
        "Description": (
            "Evaluate outcomes over consistent "
            "post-draft observation windows."
        )
    },
    {
        "Direction": "Football Performance Metrics",
        "Description": (
            "Incorporate position-specific game "
            "performance and efficiency measurements."
        )
    },
    {
        "Direction": "Alternative Archetype Methods",
        "Description": (
            "Evaluate probabilistic clustering and "
            "continuous athletic representations."
        )
    },
    {
        "Direction": "Supervised Career Prediction",
        "Description": (
            "Evaluate incremental tracking value using "
            "leakage-safe out-of-sample validation."
        )
    },
    {
        "Direction": "External Archetype Validation",
        "Description": (
            "Evaluate archetype stability and football "
            "interpretation using independent cohorts "
            "and domain expertise."
        )
    }
])

print("\nMETHODOLOGICAL CONTRIBUTIONS")
print("=" * 70)

display(final_contributions)

print("\nPROJECT LIMITATIONS")

display(final_limitations)

print("\nFUTURE RESEARCH")

display(final_future_research)


# ============================================================
# 9.9 - Results and Visualization Export
# ============================================================

# ------------------------------------------------------------
# Export utilities
# ------------------------------------------------------------

def calculate_file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def register_export(path, category, rows=None):

    path = Path(path)

    assert path.is_file()

    final_export_manifest.append({
        "File": path.relative_to(
            FINAL_OUTPUT_DIR
        ).as_posix(),
        "Category": category,
        "Rows": rows,
        "File Size Bytes": path.stat().st_size,
        "SHA256": calculate_file_sha256(path)
    })


def export_final_table(
    data,
    filename,
    directory=FINAL_TABLE_DIR,
    category="Analytical Table"
):

    path = directory / f"{filename}.csv"

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    register_export(
        path,
        category,
        rows=len(data)
    )

    return path


def export_final_text(
    content,
    filename
):

    path = FINAL_DOC_DIR / filename

    path.write_text(
        content,
        encoding="utf-8"
    )

    register_export(
        path,
        "Documentation"
    )

    return path


def json_export_default(value):

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, np.ndarray):

        return value.tolist()

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, set):

        return sorted(value)

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    return str(value)


# ------------------------------------------------------------
# Export cleaned and engineered datasets
# ------------------------------------------------------------

final_dataset_exports = {
    "cleaned_combine_results": combine_results_clean,
    "cleaned_players": players_clean,
    "cleaned_career_success": career_success_clean,
    "traditional_athletic_features": traditional_features,
    "tracking_attempt_features": attempt_features,
    "player_drill_features": player_drill_features,
    "player_tracking_features": player_tracking_features,
    "combined_player_features": combined_player_features,
    "final_archetype_assignments": final_assignments,
    "player_career_outcomes": cs_player_data,
    "integrated_archetype_career_data": final_career_data
}

for filename, data in final_dataset_exports.items():

    export_final_table(
        data,
        filename,
        directory=FINAL_DATA_DIR,
        category="Analytical Dataset"
    )


# ------------------------------------------------------------
# Export consolidated analytical tables
# ------------------------------------------------------------

final_table_exports = {

    # Project overview

    "project_summary": final_project_summary,

    "dataset_summary": final_dataset_summary,

    "player_retention": final_retention_summary,

    "draft_year_retention": final_year_retention,

    "final_feature_summary": final_feature_summary,

    # Feature engineering and selection

    "tracking_feature_catalog": tracking_feature_catalog,

    "tracking_feature_availability": (
        tracking_feature_availability
    ),

    "feature_selection_summary": fs_preprocessing_summary,

    "feature_selection_sensitivity": fs_sensitivity_summary,

    "pca_summary": fs_pca_summary,

    # Clustering

    "original_clustering_candidates": cl_candidate_summary,

    "adjusted_clustering_candidates": adj_candidate_summary,

    "primary_clustering_models": final_model_comparison,

    "clustering_experiment_summary": final_clustering_summary,

    "hierarchical_comparison": final_hierarchical_comparison,

    "cluster_agreement": final_cluster_agreement,

    "clustering_adjustment_robustness": (
        final_adjustment_robustness
    ),

    # Draft-year diagnostics

    "draft_year_feature_effects": dy_feature_effects,

    "draft_year_classification": dy_classification_summary,

    "draft_year_confounding_comparison": (
        final_confounding_comparison
    ),

    "draft_year_confounding_summary": (
        final_confounding_summary
    ),

    "adjustment_method_comparison": adj_method_comparison,

    # Archetype interpretation

    "final_archetype_catalog": final_catalog,

    "combined_archetype_catalog": final_combined_catalog,

    "archetype_summary": final_archetype_summary,

    "representative_players": final_representative_players,

    "distinguishing_features": final_distinguishing_features,

    "top_archetype_features": final_top_features,

    "original_archetype_profiles": (
        section7_results["original_profiles"]
    ),

    "adjusted_archetype_profiles": (
        section7_results["adjusted_profiles"]
    ),

    "standardized_archetype_profiles": (
        section7_results["standardized_profiles"]
    ),

    # Career success

    "career_outcome_definitions": cs_outcome_definitions,

    "career_draft_year_summary": cs_draft_year_summary,

    "archetype_career_summary": final_archetype_career_summary,

    "archetype_career_descriptive_statistics": (
        cs_descriptive_summary
    ),

    "career_omnibus_tests": cs_omnibus_tests,

    "career_pairwise_tests": cs_pairwise_tests,

    "career_binary_tests": cs_binary_tests,

    "career_bootstrap_intervals": cs_bootstrap_summary,

    "career_effect_sizes": cs_effect_intervals,

    "career_regression_summary": cs_regression_summary,

    "career_regression_coefficients": cs_regression_coefficients,

    "career_experiment_comparison": final_career_comparison,

    "career_experiment_summary": final_career_experiment_summary,

    "career_experiment_differences": cs_experiment_differences,

    "career_sensitivity_analysis": cs_sensitivity_summary,

    "career_adjustment_robustness": cs_adjustment_robustness,

    "career_within_year_tests": cs_within_year_tests,

    "career_statistical_summary": final_statistical_summary,

    "final_position_findings": final_position_findings,

    "integrated_experiment_comparison": (
        final_integrated_comparison
    ),

    # Research conclusions

    "research_question_evaluation": final_research_questions,

    "methodological_contributions": final_contributions,

    "project_limitations": final_limitations,

    "future_research": final_future_research
}

for filename, data in final_table_exports.items():

    assert isinstance(data, pd.DataFrame), (
        f"{filename} is not a DataFrame"
    )

    export_final_table(
        data,
        filename
    )


# ------------------------------------------------------------
# Register final visualization files
# ------------------------------------------------------------

for filename, path in final_saved_figures.items():

    register_export(
        path,
        "Final Visualization"
    )


# ------------------------------------------------------------
# Export reproducibility parameters
# ------------------------------------------------------------

final_parameters = {
    "project_random_seed": FINAL_RANDOM_SEED,

    "feature_engineering": (
        preprocessing_results.get(
            "feature_engineering_parameters",
            {}
        )
    ),

    "feature_selection": fs_parameters,

    "clustering": cl_parameters,

    "draft_year_adjustment": {
        "random_seed": ADJ_RANDOM_SEED,
        "candidate_k_values": ADJ_K_VALUES,
        "pca_thresholds": ADJ_PCA_THRESHOLDS,
        "feature_exclusion_threshold": ADJ_EFFECT_THRESHOLD,
        "minimum_year_observations": ADJ_MIN_YEAR_OBSERVATIONS,
        "maximum_cramers_v": ADJ_MAX_CRAMERS_V,
        "minimum_subsample_ari": ADJ_MIN_SUBSAMPLE_ARI,
        "selection_weights": ADJ_SELECTION_WEIGHTS
    },

    "archetype_interpretation": int_parameters,

    "career_success_analysis": cs_parameters,

    "primary_experiments": final_experiments,

    "figure_dpi": FINAL_FIGURE_DPI,

    "career_exposure_verified": (
        CS_CAREER_EXPOSURE_VERIFIED
    ),

    "supervised_career_prediction_implemented": False
}

export_final_text(
    json.dumps(
        final_parameters,
        indent=4,
        default=json_export_default
    ),
    "project_parameters.json"
)


# ------------------------------------------------------------
# Record software environment
# ------------------------------------------------------------

final_packages = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "scikit-learn",
    "scipy",
    "statsmodels",
    "threadpoolctl",
    "ipython",
    "ipykernel",
    "jupyter"
]

final_environment_records = []

for package in final_packages:

    try:

        package_version = version(package)

    except PackageNotFoundError:

        package_version = None

    final_environment_records.append({
        "Package": package,
        "Version": package_version
    })

final_environment_summary = pd.DataFrame(
    final_environment_records
)

export_final_table(
    final_environment_summary,
    "software_environment",
    directory=FINAL_DOC_DIR,
    category="Reproducibility"
)

final_requirements = "\n".join([
    f"{row['Package']}=={row['Version']}"
    for _, row in final_environment_summary.iterrows()
    if row["Version"] is not None
])

export_final_text(
    final_requirements + "\n",
    "requirements.txt"
)

final_environment_metadata = {
    "python_version": sys.version,
    "platform": platform.platform(),
    "export_timestamp_utc": (
        datetime.now(timezone.utc).isoformat()
    ),
    "random_seed": FINAL_RANDOM_SEED
}

export_final_text(
    json.dumps(
        final_environment_metadata,
        indent=4
    ),
    "environment_metadata.json"
)


# ------------------------------------------------------------
# Record input dataset fingerprints
# ------------------------------------------------------------

final_input_records = []

for dataset_name, path in primary_datasets.items():

    path = Path(path)

    final_input_records.append({
        "Dataset": dataset_name,
        "Filename": path.name,
        "File Size Bytes": path.stat().st_size,
        "SHA256": calculate_file_sha256(path)
    })

final_input_manifest = pd.DataFrame(
    final_input_records
)

export_final_table(
    final_input_manifest,
    "input_dataset_manifest",
    directory=FINAL_DOC_DIR,
    category="Reproducibility"
)


# ------------------------------------------------------------
# Generate project README
# ------------------------------------------------------------

final_readme = """
# NFL Player Archetype Identification and Career Success Analysis

CSC461 - Machine Learning Final Project

## Objective

Identify position-specific athletic archetypes using NFL Combine
measurements and tracking data, and evaluate their associations
with subsequent professional career utilization.

## Required Datasets

Place the following files in the project's data directory:

- combine_results.csv
- combine_tracking.csv
- players.csv
- player_career_successes.csv

The source datasets are not included automatically in this export.

## Reproduction

1. Create a Python virtual environment.
2. Install dependencies from documentation/requirements.txt.
3. Open the final Jupyter Notebook from the project root.
4. Confirm that the required datasets are available in data/.
5. Restart the notebook kernel.
6. Run all notebook cells in order.

The project uses random seed 42.

The input dataset manifest records SHA-256 fingerprints for the
datasets used during this analysis.

## Primary Experiments

- A: Traditional combine measurements.
- B2: Mean-centered tracking measurements.
- C2: Traditional and mean-centered tracking measurements.

## Principal Findings

- Position-specific clustering produced 33 candidate athletic
  archetypes across five position groups.
- Unadjusted tracking measurements exhibited substantial
  draft-year association.
- Within-year tracking adjustment substantially reduced the
  measured association between draft year and cluster membership.
- Career-related associations were position-dependent.
- Wide receiver tracking archetypes produced the strongest
  preliminary career-related explanatory improvement.
- No primary career outcome regression achieved statistical
  significance following multiple comparison correction.

## Scope

This project investigates athletic archetypes and career
associations. Supervised career success prediction is reserved
for future research.

## Output Directories

datasets/
    Cleaned player-level data and engineered analytical datasets.

tables/
    Feature selection, clustering, interpretation and career
    association results.

figures/
    Final research visualizations exported at 300 DPI.

documentation/
    Project parameters, software environment, input dataset
    fingerprints and reproducibility documentation.

export_manifest.csv
    Inventory and SHA-256 fingerprints of exported files.

## Data Availability and Redistribution

The original datasets must be obtained from their authorized
source. Verify the applicable dataset terms before publicly
redistributing original data, cleaned records, derived
player-level datasets or player-specific outputs.

## Limitations

The identified archetypes are exploratory athletic profiles.
They are not independently validated football roles.

Career snaps measure professional utilization rather than
direct football performance. Career associations do not
establish causation or predictive generalization.
"""

export_final_text(
    final_readme.strip() + "\n",
    "README.md"
)


# ============================================================
# 9.10 - Final Validation and Project Conclusion
# ============================================================

# ------------------------------------------------------------
# Validate analytical integrity
# ------------------------------------------------------------

final_validation_checks = {
    "Original Players Preserved": (
        combined_player_features["nfl_id"].nunique()
        == 510
    ),

    "Analytical Player Count Valid": (
        final_assignments["nfl_id"].nunique()
        == 479
    ),

    "Primary Model Count Valid": (
        len(final_model_comparison) == 15
    ),

    "Final Archetype Count Valid": (
        len(final_catalog) == 33
    ),

    "Combined Archetype Count Valid": (
        len(final_combined_catalog) == 11
    ),

    "Assignment Count Valid": (
        len(final_assignments) == 1437
    ),

    "Unique Player-Experiment Assignments": (
        not final_assignments.duplicated(
            ["nfl_id", "Experiment"]
        ).any()
    ),

    "All Archetypes Named": (
        final_catalog["Archetype Name"].notna().all()
    ),

    "Archetype Identifiers Unique": (
        final_catalog["Archetype ID"].is_unique
    ),

    "Career Integration Complete": (
        len(final_career_data) == 1437
    ),

    "Primary Career Outcomes Available": (
        final_career_data["position_snaps"].notna().all()
    ),

    "Primary Regression Models Available": (
        len(final_primary_regression) == 15
    ),

    "Research Questions Evaluated": (
        len(final_research_questions) == 3
    ),

    "Section 7 Validation Passed": (
        section7_results["final_validation_passed"]
    ),

    "Section 8 Validation Passed": (
        section8_results["validation_passed"]
    ),

    "Career Outcomes Excluded From Clustering": (
        not section7_results["career_outcomes_used"]
    )
}

# Verify identical player samples across experiments.

for position in final_positions:

    samples = []

    for experiment in final_experiment_order:

        ids = set(
            final_assignments.loc[
                (
                    final_assignments["Position"]
                    == position
                )
                &
                (
                    final_assignments["Experiment"]
                    == experiment
                ),
                "nfl_id"
            ]
        )

        samples.append(ids)

    final_validation_checks[
        f"{position} Experimental Samples Match"
    ] = all(
        sample == samples[0]
        for sample in samples
    )

# Confirm preservation of original analytical objects.

pd.testing.assert_frame_equal(
    final_original_features,
    combined_player_features
)

pd.testing.assert_frame_equal(
    final_original_catalog,
    section7_results["final_archetype_catalog"]
)

pd.testing.assert_frame_equal(
    final_original_assignments,
    section7_results["named_assignments"]
)

final_validation_checks[
    "Original Athletic Features Preserved"
] = True

final_validation_checks[
    "Original Archetype Catalog Preserved"
] = True

final_validation_checks[
    "Original Archetype Assignments Preserved"
] = True

# Validate exported files.

final_validation_checks[
    "Exported Files Exist"
] = all(
    (
        FINAL_OUTPUT_DIR / record["File"]
    ).is_file()
    for record in final_export_manifest
)

final_validation_checks[
    "Exported Files Nonempty"
] = all(
    record["File Size Bytes"] > 0
    for record in final_export_manifest
)

final_validation_checks[
    "Exported File Fingerprints Valid"
] = all(
    calculate_file_sha256(
        FINAL_OUTPUT_DIR / record["File"]
    ) == record["SHA256"]
    for record in final_export_manifest
)

final_validation_summary = pd.DataFrame([
    {
        "Validation Check": check,
        "Passed": bool(passed)
    }
    for check, passed in final_validation_checks.items()
])

assert final_validation_summary["Passed"].all(), (
    "One or more final validation checks failed."
)

export_final_table(
    final_validation_summary,
    "final_validation",
    directory=FINAL_DOC_DIR,
    category="Validation"
)


# ------------------------------------------------------------
# Export file manifest
# ------------------------------------------------------------

final_manifest = pd.DataFrame(
    final_export_manifest
)

assert final_manifest["File"].is_unique

final_manifest_path = (
    FINAL_OUTPUT_DIR / "export_manifest.csv"
)

final_manifest.to_csv(
    final_manifest_path,
    index=False
)

# Manifest excludes its own checksum to avoid
# a self-referential fingerprint.

final_export_summary = (
    final_manifest.groupby("Category")
    .agg(
        Files=("File", "count"),
        Total_Bytes=("File Size Bytes", "sum")
    )
    .reset_index()
)

final_export_summary["Total MB"] = (
    final_export_summary["Total_Bytes"]
    / (1024 ** 2)
)


# ------------------------------------------------------------
# Final project conclusions
# ------------------------------------------------------------

final_conclusions = {
    "archetype_identification": (
        "Position-specific unsupervised clustering "
        "identified interpretable candidate athletic "
        "archetypes, although cluster separation and "
        "reliability varied."
    ),

    "tracking_measurement_value": (
        "Tracking measurements provided complementary "
        "movement information and altered athletic "
        "archetype composition."
    ),

    "methodological_contribution": (
        "Substantial draft-year association was identified "
        "in unadjusted tracking measurements and reduced "
        "through within-year adjustment."
    ),

    "career_success_associations": (
        "Career outcome associations were position-dependent "
        "and generally modest."
    ),

    "strongest_preliminary_tracking_evidence": (
        "Wide receivers"
    ),

    "statistical_evidence": (
        "No primary career outcome regression achieved "
        "statistical significance after multiple "
        "comparison correction."
    ),

    "universal_tracking_superiority_established": False,

    "causal_relationships_established": False,

    "predictive_generalization_established": False,

    "supervised_career_prediction_implemented": False
}


# ------------------------------------------------------------
# Store Section 9 results
# ------------------------------------------------------------

section9_results.update({

    "dataset_summary": final_dataset_summary,

    "project_summary": final_project_summary,

    "retention_summary": final_retention_summary,

    "year_retention": final_year_retention,

    "feature_summary": final_feature_summary,

    "model_comparison": final_model_comparison,

    "clustering_summary": final_clustering_summary,

    "confounding_comparison": final_confounding_comparison,

    "confounding_summary": final_confounding_summary,

    "archetype_catalog": final_catalog,

    "combined_archetype_catalog": final_combined_catalog,

    "archetype_summary": final_archetype_summary,

    "representative_players": final_representative_players,

    "career_comparison": final_career_comparison,

    "career_experiment_summary": final_career_experiment_summary,

    "position_findings": final_position_findings,

    "statistical_summary": final_statistical_summary,

    "integrated_comparison": final_integrated_comparison,

    "research_questions": final_research_questions,

    "contributions": final_contributions,

    "limitations": final_limitations,

    "future_research": final_future_research,

    "conclusions": final_conclusions,

    "parameters": final_parameters,

    "environment": final_environment_summary,

    "input_manifest": final_input_manifest,

    "saved_figures": final_saved_figures,

    "export_manifest": final_manifest,

    "export_summary": final_export_summary,

    "output_directory": str(FINAL_OUTPUT_DIR),

    "validation_summary": final_validation_summary,

    "validation_passed": True,

    "analytical_work_complete": True,

    "export_complete": True,

    # These require manual confirmation.

    "restart_run_all_verified": False,

    "github_publication_complete": False,

    "final_report_complete": False,

    "elapsed_seconds": (
        time.perf_counter()
        - section9_start_time
    )
})

preprocessing_results["section9_results"] = section9_results


# ------------------------------------------------------------
# Final project execution summary
# ------------------------------------------------------------

print("\nFINAL PROJECT SUMMARY")
print("=" * 70)

display(final_project_summary)

print("\nPRIMARY EXPERIMENT COMPARISON")

display(final_clustering_summary.round(4))

display(final_career_experiment_summary.round(4))

print("\nPOSITION-SPECIFIC CAREER FINDINGS")

display(final_position_findings.round(4))

print("\nFINAL VALIDATION")

display(final_validation_summary)

print("\nEXPORT SUMMARY")

display(final_export_summary.round(4))

print(
    f"Exported datasets: "
    f"{len(final_dataset_exports)}"
)

print(
    f"Exported analytical tables: "
    f"{len(final_table_exports)}"
)

print(
    f"Exported visualizations: "
    f"{len(final_saved_figures)}"
)

print(
    f"Total registered files: "
    f"{len(final_manifest)}"
)

print(
    f"Total registered export size: "
    f"{final_manifest['File Size Bytes'].sum() / 1024**2:.2f} MB"
)

print(
    f"Section 9 execution time: "
    f"{section9_results['elapsed_seconds']:.2f} seconds"
)

print(f"\nOutput directory:\n{FINAL_OUTPUT_DIR}")

print("\nAnalytical work complete: True")
print("Final validation passed: True")
print("Results export complete: True")

print("\nRemaining manual tasks:")

print("1. Restart kernel and run all notebook cells.")
print("2. Save the final executed notebook.")
print("3. Verify dataset redistribution permissions.")
print("4. Prepare and publish the GitHub repository.")
print("5. Complete the final project report.")

print("\nSECTION 9 COMPLETE")
