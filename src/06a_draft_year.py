# ============================================================
# 6.13 - Draft-Year Confounding Analysis
# ============================================================
# Investigate systematic differences between draft classes
# without modifying existing clustering models or features.


# ============================================================
# 6.13.1 - Initialization and Diagnostic Parameters
# ============================================================

from scipy.stats import f_oneway, kruskal
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.metrics import confusion_matrix

section613_results = {}

DY_RANDOM_SEED = 42

DY_MIN_YEAR_OBSERVATIONS = 5

DY_CV_FOLDS = 5

DY_TOP_FEATURES = 10

# Exploratory effect size thresholds

DY_MODERATE_EFFECT = 0.06
DY_LARGE_EFFECT = 0.14
DY_VERY_LARGE_EFFECT = 0.50

dy_positions = sorted(fs_feature_sets.keys())

dy_metadata = (
    combined_player_features[
        [
            "nfl_id",
            "combine_position",
            "draft_year"
        ]
    ]
    .set_index("nfl_id")
)

dy_feature_catalog = (
    tracking_feature_catalog.copy()
)

dy_original_features = (
    combined_player_features.copy()
)

dy_original_assignments = (
    cl_final_assignments.copy()
)

dy_parameters = {
    "random_seed": DY_RANDOM_SEED,
    "minimum_year_observations": (
        DY_MIN_YEAR_OBSERVATIONS
    ),
    "cross_validation_folds": DY_CV_FOLDS,
    "moderate_effect_threshold": (
        DY_MODERATE_EFFECT
    ),
    "large_effect_threshold": DY_LARGE_EFFECT,
    "very_large_effect_threshold": (
        DY_VERY_LARGE_EFFECT
    )
}

print("SECTION 6.13: DRAFT-YEAR CONFOUNDING ANALYSIS")
print("=" * 65)

display(
    pd.DataFrame(
        list(dy_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 6.13.2 - Feature-Level Draft-Year Effect Sizes
# ============================================================

def calculate_year_effect(
    values,
    years,
    min_observations=DY_MIN_YEAR_OBSERVATIONS
):

    analysis_data = pd.DataFrame({
        "Value": values,
        "Year": years
    }).dropna()

    year_groups = [
        group["Value"].to_numpy(dtype=float)
        for _, group in analysis_data.groupby("Year")
    ]

    if len(year_groups) < 2:

        return None

    if min(map(len, year_groups)) < min_observations:

        return None

    all_values = analysis_data["Value"].to_numpy(
        dtype=float
    )

    grand_mean = all_values.mean()

    ss_total = np.sum(
        (all_values - grand_mean) ** 2
    )

    if ss_total <= 0:

        return None

    ss_between = sum(
        len(group) *
        (group.mean() - grand_mean) ** 2
        for group in year_groups
    )

    ss_within = max(
        0.0,
        ss_total - ss_between
    )

    eta_squared = ss_between / ss_total

    n_groups = len(year_groups)
    n_observations = len(all_values)

    df_between = n_groups - 1
    df_within = n_observations - n_groups

    ms_within = (
        ss_within / df_within
        if df_within > 0
        else np.nan
    )

    omega_squared = (
        (
            ss_between -
            df_between * ms_within
        ) /
        (ss_total + ms_within)
    )

    omega_squared = max(
        0.0,
        omega_squared
    )

    f_statistic, p_value = f_oneway(
        *year_groups
    )

    kruskal_statistic, kruskal_p = kruskal(
        *year_groups
    )

    year_means = (
        analysis_data
        .groupby("Year")["Value"]
        .mean()
    )

    year_counts = (
        analysis_data
        .groupby("Year")["Value"]
        .count()
    )

    year_std = (
        analysis_data
        .groupby("Year")["Value"]
        .std()
    )

    return {
        "Observations": n_observations,
        "Years Represented": n_groups,
        "Minimum Year Observations": min(
            map(len, year_groups)
        ),
        "Eta Squared": float(eta_squared),
        "Omega Squared": float(omega_squared),
        "ANOVA F": float(f_statistic),
        "ANOVA P-Value": float(p_value),
        "Kruskal Statistic": float(
            kruskal_statistic
        ),
        "Kruskal P-Value": float(kruskal_p),
        "Year Mean Range": float(
            year_means.max() - year_means.min()
        ),
        "Year Means": year_means.to_dict(),
        "Year Counts": year_counts.to_dict(),
        "Year Standard Deviations": (
            year_std.to_dict()
        )
    }


dy_feature_effect_records = []

dy_unavailable_effect_records = []

for position in dy_positions:

    player_ids = fs_common_players[position]

    years = dy_metadata.loc[
        player_ids,
        "draft_year"
    ]

    # Analyze observed values before median imputation.

    for experiment in ["A", "B"]:

        matrix = fs_feature_sets[
            position
        ][experiment]["selected_matrix"]

        assert matrix.index.tolist() == player_ids

        for feature in matrix.columns:

            effect = calculate_year_effect(
                matrix[feature],
                years
            )

            if (
                effect is None or
                effect["Years Represented"] !=
                years.nunique()
            ):

                dy_unavailable_effect_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Feature": feature,
                    "Reason": (
                        "Insufficient observed data "
                        "or zero variation"
                    )
                })

                continue

            dy_feature_effect_records.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": feature,
                **effect
            })

dy_feature_effects = pd.DataFrame(
    dy_feature_effect_records
)

dy_unavailable_effects = pd.DataFrame(
    dy_unavailable_effect_records
)

dy_feature_effects["Effect Category"] = np.select(
    [
        dy_feature_effects["Eta Squared"] >=
        DY_VERY_LARGE_EFFECT,

        dy_feature_effects["Eta Squared"] >=
        DY_LARGE_EFFECT,

        dy_feature_effects["Eta Squared"] >=
        DY_MODERATE_EFFECT
    ],
    [
        "Very Large",
        "Large",
        "Moderate"
    ],
    default="Small"
)

dy_feature_effects = (
    dy_feature_effects.sort_values(
        "Eta Squared",
        ascending=False
    )
    .reset_index(drop=True)
)

dy_effect_summary = (
    dy_feature_effects
    .groupby(["Position", "Experiment"])
    .agg(
        Features=("Feature", "count"),
        Mean_Eta_Squared=("Eta Squared", "mean"),
        Median_Eta_Squared=("Eta Squared", "median"),
        Maximum_Eta_Squared=("Eta Squared", "max"),
        Mean_Omega_Squared=("Omega Squared", "mean")
    )
    .reset_index()
)

dy_effect_categories = pd.crosstab(
    [
        dy_feature_effects["Position"],
        dy_feature_effects["Experiment"]
    ],
    dy_feature_effects["Effect Category"]
)

print("\nFEATURE-LEVEL DRAFT-YEAR EFFECTS")
print("=" * 65)

display(dy_effect_summary.round(4))

print("\nEffect Size Categories:")

display(dy_effect_categories)

print("\nFeatures Most Strongly Associated with Draft Year:")

display(
    dy_feature_effects[
        [
            "Position",
            "Experiment",
            "Feature",
            "Observations",
            "Eta Squared",
            "Omega Squared",
            "ANOVA P-Value",
            "Effect Category"
        ]
    ]
    .head(30)
    .round(4)
)

# Compare traditional and tracking effect distributions.

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=dy_feature_effects,
    x="Position",
    y="Eta Squared",
    hue="Experiment"
)

plt.axhline(
    DY_LARGE_EFFECT,
    linestyle="--",
    label="Large effect threshold"
)

plt.axhline(
    DY_VERY_LARGE_EFFECT,
    linestyle=":",
    label="Very large effect threshold"
)

plt.title(
    "Draft-Year Effect Sizes by Position and Experiment"
)

plt.ylabel("Eta Squared")

plt.ylim(0, 1.05)

plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 6.13.3 - Movement Metric Analysis
# ============================================================

dy_tracking_effects = (
    dy_feature_effects[
        dy_feature_effects["Experiment"] == "B"
    ]
    .merge(
        dy_feature_catalog,
        left_on="Feature",
        right_on="column_name",
        how="left",
        validate="many_to_one"
    )
)

assert dy_tracking_effects["feature"].notna().all()

dy_movement_effects = (
    dy_tracking_effects
    .groupby("feature")
    .agg(
        Feature_Count=("Feature", "count"),
        Mean_Eta_Squared=("Eta Squared", "mean"),
        Median_Eta_Squared=("Eta Squared", "median"),
        Maximum_Eta_Squared=("Eta Squared", "max"),
        Mean_Omega_Squared=("Omega Squared", "mean")
    )
    .sort_values(
        "Mean_Eta_Squared",
        ascending=False
    )
    .reset_index()
)

dy_movement_position_effects = (
    dy_tracking_effects
    .groupby(["Position", "feature"])
    .agg(
        Feature_Count=("Feature", "count"),
        Mean_Eta_Squared=("Eta Squared", "mean"),
        Maximum_Eta_Squared=("Eta Squared", "max")
    )
    .reset_index()
)

print("\nDRAFT-YEAR EFFECTS BY MOVEMENT METRIC")
print("=" * 65)

display(dy_movement_effects.round(4))

dy_movement_heatmap = (
    dy_movement_position_effects.pivot(
        index="feature",
        columns="Position",
        values="Mean_Eta_Squared"
    )
)

plt.figure(figsize=(10, 9))

sns.heatmap(
    dy_movement_heatmap,
    annot=True,
    fmt=".2f",
    vmin=0,
    vmax=1,
    cmap="YlOrRd"
)

plt.title(
    "Mean Draft-Year Effect Size by Movement Metric"
)

plt.xlabel("Combine Position")
plt.ylabel("Tracking Metric")

plt.tight_layout()
plt.show()


# ============================================================
# 6.13.4 - Drill-Level Analysis
# ============================================================

dy_drill_effects = (
    dy_tracking_effects
    .groupby(
        [
            "Position",
            "drill_type",
            "drill_name"
        ]
    )
    .agg(
        Feature_Count=("Feature", "count"),
        Mean_Eta_Squared=("Eta Squared", "mean"),
        Median_Eta_Squared=("Eta Squared", "median"),
        Maximum_Eta_Squared=("Eta Squared", "max")
    )
    .reset_index()
    .sort_values(
        "Mean_Eta_Squared",
        ascending=False
    )
)

print("\nDRILL-LEVEL DRAFT-YEAR EFFECTS")
print("=" * 65)

display(
    dy_drill_effects.head(30).round(4)
)

fig, axes = plt.subplots(
    len(dy_positions),
    1,
    figsize=(12, 4 * len(dy_positions)),
    squeeze=False
)

for ax, position in zip(
    axes.flatten(),
    dy_positions
):

    plot_data = (
        dy_drill_effects[
            dy_drill_effects["Position"] ==
            position
        ]
        .nlargest(
            DY_TOP_FEATURES,
            "Mean_Eta_Squared"
        )
        .copy()
    )

    if plot_data.empty:

        ax.set_visible(False)
        continue

    plot_data["Drill"] = (
        plot_data["drill_type"] +
        " | " +
        plot_data["drill_name"]
    )

    sns.barplot(
        data=plot_data,
        x="Mean_Eta_Squared",
        y="Drill",
        ax=ax
    )

    ax.set_xlim(0, 1)

    ax.set_title(
        f"{position}: Strongest Draft-Year Drill Effects"
    )

    ax.set_xlabel("Mean Eta Squared")
    ax.set_ylabel("")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualize strongest individual tracking feature distributions
# ------------------------------------------------------------

dy_top_feature_records = []

for position in dy_positions:

    top_features = (
        dy_tracking_effects[
            dy_tracking_effects["Position"] ==
            position
        ]
        .nlargest(6, "Eta Squared")
    )

    matrix = fs_feature_sets[
        position
    ]["B"]["selected_matrix"]

    years = dy_metadata.loc[
        matrix.index,
        "draft_year"
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
        squeeze=False
    )

    for ax, (_, row) in zip(
        axes.flatten(),
        top_features.iterrows()
    ):

        feature = row["Feature"]

        plot_data = pd.DataFrame({
            "Value": matrix[feature],
            "Draft Year": years
        }).dropna()

        sns.boxplot(
            data=plot_data,
            x="Draft Year",
            y="Value",
            ax=ax
        )

        sns.stripplot(
            data=plot_data,
            x="Draft Year",
            y="Value",
            color="black",
            alpha=0.35,
            size=3,
            ax=ax
        )

        ax.set_title(
            f"{row['drill_name']}\n"
            f"{row['feature']} | "
            f"Eta²={row['Eta Squared']:.3f}",
            fontsize=10
        )

        dy_top_feature_records.append({
            "Position": position,
            "Feature": feature,
            "Drill": row["drill_name"],
            "Metric": row["feature"],
            "Eta Squared": row["Eta Squared"]
        })

    for ax in axes.flatten()[len(top_features):]:

        ax.set_visible(False)

    fig.suptitle(
        f"{position}: Tracking Measurements by Draft Year",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()

dy_top_features = pd.DataFrame(
    dy_top_feature_records
)


# ============================================================
# 6.13.5 - Measurement Coverage and Missingness
# ============================================================

dy_coverage_records = []

dy_player_coverage_records = []

for position in dy_positions:

    for experiment in ["A", "B", "C"]:

        matrix = fs_feature_sets[
            position
        ][experiment]["selected_matrix"]

        years = dy_metadata.loc[
            matrix.index,
            "draft_year"
        ]

        coverage_by_year = (
            matrix.notna()
            .groupby(years)
            .mean() * 100
        )

        for feature in matrix.columns:

            feature_coverage = (
                coverage_by_year[feature]
            )

            dy_coverage_records.append({
                "Position": position,
                "Experiment": experiment,
                "Feature": feature,
                "Minimum Year Coverage": (
                    feature_coverage.min()
                ),
                "Maximum Year Coverage": (
                    feature_coverage.max()
                ),
                "Coverage Difference": (
                    feature_coverage.max() -
                    feature_coverage.min()
                ),
                "Year Coverage": (
                    feature_coverage.to_dict()
                )
            })

        player_coverage = (
            matrix.notna().mean(axis=1) * 100
        )

        for player_id in matrix.index:

            dy_player_coverage_records.append({
                "nfl_id": player_id,
                "Position": position,
                "Experiment": experiment,
                "Draft Year": years.loc[player_id],
                "Measurement Coverage": (
                    player_coverage.loc[player_id]
                )
            })

dy_feature_coverage = pd.DataFrame(
    dy_coverage_records
)

dy_player_coverage = pd.DataFrame(
    dy_player_coverage_records
)

dy_coverage_summary = (
    dy_feature_coverage
    .groupby(["Position", "Experiment"])
    .agg(
        Features=("Feature", "count"),
        Mean_Coverage_Difference=(
            "Coverage Difference", "mean"
        ),
        Maximum_Coverage_Difference=(
            "Coverage Difference", "max"
        )
    )
    .reset_index()
)

dy_player_coverage_summary = (
    dy_player_coverage
    .groupby(
        [
            "Position",
            "Experiment",
            "Draft Year"
        ]
    )
    .agg(
        Players=("nfl_id", "count"),
        Mean_Coverage=(
            "Measurement Coverage", "mean"
        ),
        Median_Coverage=(
            "Measurement Coverage", "median"
        ),
        Minimum_Coverage=(
            "Measurement Coverage", "min"
        )
    )
    .reset_index()
)

print("\nDRAFT-YEAR MEASUREMENT COVERAGE")
print("=" * 65)

display(dy_coverage_summary.round(2))

display(dy_player_coverage_summary.round(2))

print("\nLargest Feature Coverage Differences:")

display(
    dy_feature_coverage[
        dy_feature_coverage["Experiment"] == "B"
    ]
    .nlargest(20, "Coverage Difference")
    .round(2)
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5),
    sharey=True
)

for ax, experiment in zip(
    axes,
    ["A", "B", "C"]
):

    plot_data = dy_player_coverage[
        dy_player_coverage["Experiment"] ==
        experiment
    ]

    sns.boxplot(
        data=plot_data,
        x="Position",
        y="Measurement Coverage",
        hue="Draft Year",
        ax=ax
    )

    ax.set_title(
        f"Experiment {experiment}"
    )

    ax.set_ylim(60, 102)

plt.tight_layout()
plt.show()


# ============================================================
# 6.13.6 - Recording Duration Analysis
# ============================================================

# Use player-level mean recording durations rather than
# treating repeated attempts as independent players.

dy_duration_data = (
    player_drill_features[
        [
            "nfl_id",
            "draft_year",
            "drill_type",
            "drill_name",
            "drill_duration"
        ]
    ]
    .merge(
        dy_metadata[
            ["combine_position"]
        ].reset_index(),
        on="nfl_id",
        how="left",
        validate="many_to_one"
    )
)

dy_retained_ids = {
    player_id
    for player_ids in fs_common_players.values()
    for player_id in player_ids
}

dy_duration_data = dy_duration_data[
    dy_duration_data["nfl_id"].isin(
        dy_retained_ids
    )
].copy()

dy_duration_records = []

for keys, group in dy_duration_data.groupby(
    [
        "combine_position",
        "drill_type",
        "drill_name"
    ]
):

    position, drill_type, drill_name = keys

    effect = calculate_year_effect(
        group["drill_duration"],
        group["draft_year"]
    )

    if effect is None:

        continue

    if effect["Years Represented"] != 3:

        continue

    dy_duration_records.append({
        "Position": position,
        "drill_type": drill_type,
        "drill_name": drill_name,
        **effect
    })

dy_duration_effects = pd.DataFrame(
    dy_duration_records
)

dy_duration_effects = (
    dy_duration_effects.sort_values(
        "Eta Squared",
        ascending=False
    )
)

dy_duration_year_summary = (
    dy_duration_data
    .groupby(
        [
            "combine_position",
            "drill_type",
            "drill_name",
            "draft_year"
        ]
    )
    .agg(
        Players=("nfl_id", "nunique"),
        Mean_Duration=("drill_duration", "mean"),
        Median_Duration=("drill_duration", "median"),
        Std_Duration=("drill_duration", "std")
    )
    .reset_index()
)

# Compare duration effects against movement feature effects
# for matching position-drill combinations.

dy_duration_drill_comparison = (
    dy_drill_effects.merge(
        dy_duration_effects[
            [
                "Position",
                "drill_type",
                "drill_name",
                "Eta Squared"
            ]
        ].rename(
            columns={
                "Eta Squared": "Duration Eta Squared"
            }
        ),
        on=[
            "Position",
            "drill_type",
            "drill_name"
        ],
        how="inner",
        validate="one_to_one"
    )
)

print("\nRECORDING DURATION DIAGNOSTICS")
print("=" * 65)

display(
    dy_duration_effects[
        [
            "Position",
            "drill_name",
            "Observations",
            "Eta Squared",
            "Omega Squared",
            "Year Means"
        ]
    ]
    .head(25)
    .round(4)
)

display(
    dy_duration_drill_comparison
    .sort_values(
        "Duration Eta Squared",
        ascending=False
    )
    .head(25)
    .round(4)
)

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=dy_duration_drill_comparison,
    x="Duration Eta Squared",
    y="Mean_Eta_Squared",
    hue="Position",
    s=80
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    alpha=0.5
)

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.title(
    "Recording Duration Effects vs Movement Feature Effects"
)

plt.xlabel("Recording Duration Eta Squared")

plt.ylabel("Mean Movement Feature Eta Squared")

plt.tight_layout()
plt.show()

# Plot the three strongest recording-duration effects
# within each position.

for position in dy_positions:

    top_drills = (
        dy_duration_effects[
            dy_duration_effects["Position"] ==
            position
        ]
        .head(3)
    )

    if top_drills.empty:

        continue

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4),
        squeeze=False
    )

    for ax, (_, row) in zip(
        axes.flatten(),
        top_drills.iterrows()
    ):

        plot_data = dy_duration_data[
            (
                dy_duration_data["combine_position"] ==
                position
            ) &
            (
                dy_duration_data["drill_type"] ==
                row["drill_type"]
            ) &
            (
                dy_duration_data["drill_name"] ==
                row["drill_name"]
            )
        ]

        sns.boxplot(
            data=plot_data,
            x="draft_year",
            y="drill_duration",
            ax=ax
        )

        ax.set_title(
            f"{row['drill_name']}\n"
            f"Eta²={row['Eta Squared']:.3f}",
            fontsize=10
        )

        ax.set_xlabel("Draft Year")

        ax.set_ylabel(
            "Recording Duration (seconds)"
        )

    for ax in axes.flatten()[len(top_drills):]:

        ax.set_visible(False)

    fig.suptitle(
        f"{position}: Recording Duration by Draft Year"
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# 6.13.7 - PCA Draft-Year Separation Analysis
# ============================================================

dy_pca_records = []

dy_pca_loading_records = []

dy_pca_effect_records = []

dy_pca_models = {}

fig, axes = plt.subplots(
    len(dy_positions),
    3,
    figsize=(16, 4 * len(dy_positions)),
    squeeze=False
)

for row_index, position in enumerate(
    dy_positions
):

    dy_pca_models[position] = {}

    for column_index, experiment in enumerate(
        ["A", "B", "C"]
    ):

        ax = axes[row_index, column_index]

        matrix = fs_feature_sets[
            position
        ][experiment]["standardized_matrix"]

        years = dy_metadata.loc[
            matrix.index,
            "draft_year"
        ]

        n_components = min(
            5,
            matrix.shape[1],
            matrix.shape[0] - 1
        )

        pca = PCA(
            n_components=n_components,
            svd_solver="full"
        )

        coordinates = pca.fit_transform(
            matrix
        )

        pc_columns = [
            f"PC{i + 1}"
            for i in range(n_components)
        ]

        pc_data = pd.DataFrame(
            coordinates,
            index=matrix.index,
            columns=pc_columns
        )

        dy_pca_models[position][experiment] = {
            "model": pca,
            "coordinates": pc_data,
            "explained_variance": (
                pca.explained_variance_ratio_
            )
        }

        for component_index, component in enumerate(
            pc_columns
        ):

            effect = calculate_year_effect(
                pc_data[component],
                years
            )

            if effect is not None:

                dy_pca_effect_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Component": component,
                    "Explained Variance": (
                        pca.explained_variance_ratio_[
                            component_index
                        ]
                    ),
                    "Eta Squared": (
                        effect["Eta Squared"]
                    ),
                    "Omega Squared": (
                        effect["Omega Squared"]
                    )
                })

            coefficients = pd.Series(
                pca.components_[component_index],
                index=matrix.columns
            )

            top_loadings = (
                coefficients.abs()
                .nlargest(10)
                .index
            )

            for feature in top_loadings:

                dy_pca_loading_records.append({
                    "Position": position,
                    "Experiment": experiment,
                    "Component": component,
                    "Feature": feature,
                    "Loading": coefficients[feature],
                    "Absolute Loading": abs(
                        coefficients[feature]
                    )
                })

        projection = pd.DataFrame({
            "nfl_id": matrix.index,
            "Position": position,
            "Experiment": experiment,
            "PC1": coordinates[:, 0],
            "PC2": (
                coordinates[:, 1]
                if n_components >= 2
                else np.zeros(len(matrix))
            ),
            "Draft Year": years.to_numpy().astype(str)
        })

        dy_pca_records.append(projection)

        sns.scatterplot(
            data=projection,
            x="PC1",
            y="PC2",
            hue="Draft Year",
            palette="Set1",
            alpha=0.8,
            s=50,
            ax=ax
        )

        ax.set_title(
            f"{position}: Experiment {experiment}"
        )

        ax.set_xlabel(
            f"PC1 "
            f"({pca.explained_variance_ratio_[0]:.1%})"
        )

        pc2_variance = (
            pca.explained_variance_ratio_[1]
            if n_components >= 2
            else 0
        )

        ax.set_ylabel(
            f"PC2 ({pc2_variance:.1%})"
        )

fig.suptitle(
    "PCA Feature Projections Colored by Draft Year",
    fontsize=16
)

plt.tight_layout()
plt.show()

dy_pca_projections = pd.concat(
    dy_pca_records,
    ignore_index=True
)

dy_pca_effects = pd.DataFrame(
    dy_pca_effect_records
)

dy_pca_loadings = pd.DataFrame(
    dy_pca_loading_records
)

print("\nDRAFT-YEAR EFFECTS ON PRINCIPAL COMPONENTS")
print("=" * 65)

display(
    dy_pca_effects
    .sort_values(
        "Eta Squared",
        ascending=False
    )
    .head(30)
    .round(4)
)

# Identify loadings associated with year-sensitive components.

dy_sensitive_component_loadings = (
    dy_pca_loadings.merge(
        dy_pca_effects[
            [
                "Position",
                "Experiment",
                "Component",
                "Eta Squared"
            ]
        ],
        on=[
            "Position",
            "Experiment",
            "Component"
        ],
        how="inner",
        validate="many_to_one"
    )
)

dy_sensitive_component_loadings = (
    dy_sensitive_component_loadings[
        dy_sensitive_component_loadings[
            "Eta Squared"
        ] >= DY_VERY_LARGE_EFFECT
    ]
    .sort_values(
        [
            "Eta Squared",
            "Absolute Loading"
        ],
        ascending=False
    )
)

print("\nFeatures Contributing to Year-Sensitive Components:")

display(
    dy_sensitive_component_loadings
    .head(30)
    .round(4)
)


# ============================================================
# 6.13.8 - Draft-Year Classification
# ============================================================
# Diagnostic classification only.
# Draft year is the target, not a clustering input.
# No career outcomes are used.

dy_classification_records = []

dy_classification_fold_records = []

dy_classification_predictions = []

dy_confusion_matrices = {}

for position in dy_positions:

    player_ids = fs_common_players[position]

    years = dy_metadata.loc[
        player_ids,
        "draft_year"
    ].to_numpy()

    n_splits = min(
        DY_CV_FOLDS,
        int(pd.Series(years).value_counts().min())
    )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=DY_RANDOM_SEED
    )

    # Use identical folds for all models within a position.

    cv_splits = list(
        cv.split(
            np.zeros(len(years)),
            years
        )
    )

    # Use the full original feature pools for A and B.
    # This avoids relying on feature selection performed
    # using the complete dataset and draft-year coverage.

    raw_features = (
        combined_player_features
        .set_index("nfl_id")
        .loc[player_ids]
    )

    traditional_raw = raw_features[
        traditional_feature_columns
    ]

    tracking_raw = raw_features[
        tracking_feature_columns
    ]

    combined_raw = pd.concat(
        [
            traditional_raw,
            tracking_raw
        ],
        axis=1
    )

    # Remove features that are entirely missing in each
    # training fold through SimpleImputer's default behavior.
    # Constant features do not contribute to classification.

    diagnostic_inputs = {
        "Dummy Baseline": np.zeros(
            (len(years), 1)
        ),

        "A - Traditional Values": (
            traditional_raw
        ),

        "B - Tracking Values": (
            tracking_raw
        ),

        "C - Combined Values": (
            combined_raw
        ),

        "Tracking Missingness Only": (
            tracking_raw.isna().astype(int)
        ),

        "Traditional Missingness Only": (
            traditional_raw.isna().astype(int)
        )
    }

    for model_name, X in diagnostic_inputs.items():

        if model_name == "Dummy Baseline":

            classifier = DummyClassifier(
                strategy="most_frequent"
            )

        else:

            classifier = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        random_state=DY_RANDOM_SEED
                    )
                )
            ])

        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": (
                "balanced_accuracy"
            ),
            "f1_macro": "f1_macro"
        }

        with threadpool_limits(limits=1):

            scores = cross_validate(
                classifier,
                X,
                years,
                cv=cv_splits,
                scoring=scoring,
                error_score="raise"
            )

            predictions = cross_val_predict(
                classifier,
                X,
                years,
                cv=cv_splits
            )

        dy_classification_records.append({
            "Position": position,
            "Model": model_name,
            "Players": len(years),
            "Input Features": X.shape[1],
            "CV Folds": n_splits,
            "Accuracy Mean": (
                scores["test_accuracy"].mean()
            ),
            "Accuracy Std": (
                scores["test_accuracy"].std()
            ),
            "Balanced Accuracy Mean": (
                scores["test_balanced_accuracy"].mean()
            ),
            "Balanced Accuracy Std": (
                scores["test_balanced_accuracy"].std()
            ),
            "Macro F1 Mean": (
                scores["test_f1_macro"].mean()
            )
        })

        for fold_index in range(n_splits):

            dy_classification_fold_records.append({
                "Position": position,
                "Model": model_name,
                "Fold": fold_index + 1,
                "Accuracy": (
                    scores["test_accuracy"][fold_index]
                ),
                "Balanced Accuracy": (
                    scores["test_balanced_accuracy"][
                        fold_index
                    ]
                ),
                "Macro F1": (
                    scores["test_f1_macro"][fold_index]
                )
            })

        prediction_data = pd.DataFrame({
            "nfl_id": player_ids,
            "Position": position,
            "Model": model_name,
            "Actual Year": years,
            "Predicted Year": predictions
        })

        dy_classification_predictions.append(
            prediction_data
        )

        year_labels = sorted(
            np.unique(years)
        )

        dy_confusion_matrices[
            (position, model_name)
        ] = pd.DataFrame(
            confusion_matrix(
                years,
                predictions,
                labels=year_labels
            ),
            index=year_labels,
            columns=year_labels
        )

dy_classification_summary = pd.DataFrame(
    dy_classification_records
)

dy_classification_folds = pd.DataFrame(
    dy_classification_fold_records
)

dy_classification_predictions = pd.concat(
    dy_classification_predictions,
    ignore_index=True
)

print("\nDRAFT-YEAR CLASSIFICATION RESULTS")
print("=" * 65)

display(
    dy_classification_summary.round(4)
)

dy_classification_comparison = (
    dy_classification_summary.pivot(
        index="Position",
        columns="Model",
        values="Balanced Accuracy Mean"
    )
)

display(
    dy_classification_comparison.round(4)
)

plt.figure(figsize=(15, 7))

sns.barplot(
    data=dy_classification_summary,
    x="Position",
    y="Balanced Accuracy Mean",
    hue="Model"
)

plt.axhline(
    1 / 3,
    linestyle="--",
    color="black",
    label="Three-class chance baseline"
)

plt.ylim(0, 1.05)

plt.title(
    "Cross-Validated Draft-Year Classification"
)

plt.ylabel("Mean Balanced Accuracy")

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()

# Confusion matrices for the primary diagnostic comparisons.

dy_confusion_model_names = [
    "A - Traditional Values",
    "B - Tracking Values",
    "Tracking Missingness Only"
]

fig, axes = plt.subplots(
    len(dy_positions),
    3,
    figsize=(13, 3.5 * len(dy_positions)),
    squeeze=False
)

for row_index, position in enumerate(
    dy_positions
):

    for column_index, model_name in enumerate(
        dy_confusion_model_names
    ):

        ax = axes[row_index, column_index]

        confusion = dy_confusion_matrices[
            (position, model_name)
        ]

        sns.heatmap(
            confusion,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax
        )

        ax.set_title(
            f"{position}: {model_name}",
            fontsize=10
        )

        ax.set_xlabel("Predicted Year")
        ax.set_ylabel("Actual Year")

plt.tight_layout()
plt.show()


# ============================================================
# 6.13.9 - Consolidated Results and Validation
# ============================================================

dy_final_records = []

for position in dy_positions:

    traditional_effects = dy_feature_effects[
        (
            dy_feature_effects["Position"] ==
            position
        ) &
        (
            dy_feature_effects["Experiment"] == "A"
        )
    ]

    tracking_effects = dy_feature_effects[
        (
            dy_feature_effects["Position"] ==
            position
        ) &
        (
            dy_feature_effects["Experiment"] == "B"
        )
    ]

    duration_effects = dy_duration_effects[
        dy_duration_effects["Position"] ==
        position
    ]

    classification = (
        dy_classification_summary[
            dy_classification_summary["Position"] ==
            position
        ]
        .set_index("Model")
    )

    selected_tracking_model = cl_selected_models[
        (
            cl_selected_models["Position"] ==
            position
        ) &
        (
            cl_selected_models["Experiment"] == "B"
        )
    ].iloc[0]

    dy_final_records.append({
        "Position": position,

        "Players": len(
            fs_common_players[position]
        ),

        "Traditional Mean Eta Squared": (
            traditional_effects["Eta Squared"].mean()
        ),

        "Tracking Mean Eta Squared": (
            tracking_effects["Eta Squared"].mean()
        ),

        "Tracking Large Effects (%)": (
            (
                tracking_effects["Eta Squared"] >=
                DY_LARGE_EFFECT
            ).mean() * 100
        ),

        "Tracking Very Large Effects (%)": (
            (
                tracking_effects["Eta Squared"] >=
                DY_VERY_LARGE_EFFECT
            ).mean() * 100
        ),

        "Duration Mean Eta Squared": (
            duration_effects["Eta Squared"].mean()
        ),

        "Traditional Year Prediction": (
            classification.loc[
                "A - Traditional Values",
                "Balanced Accuracy Mean"
            ]
        ),

        "Tracking Year Prediction": (
            classification.loc[
                "B - Tracking Values",
                "Balanced Accuracy Mean"
            ]
        ),

        "Missingness Year Prediction": (
            classification.loc[
                "Tracking Missingness Only",
                "Balanced Accuracy Mean"
            ]
        ),

        "Original Cluster Cramers V": (
            selected_tracking_model[
                "Draft-Year Cramers V"
            ]
        )
    })

dy_final_summary = pd.DataFrame(
    dy_final_records
)

print("\nCONSOLIDATED DRAFT-YEAR CONFOUNDING SUMMARY")
print("=" * 65)

display(
    dy_final_summary.round(4)
)

# Confirm original data and clustering assignments
# have not been modified.

pd.testing.assert_frame_equal(
    dy_original_features,
    combined_player_features
)

pd.testing.assert_frame_equal(
    dy_original_assignments,
    cl_final_assignments
)

assert set(
    dy_final_summary["Position"]
) == set(dy_positions)

assert (
    dy_feature_effects["Eta Squared"]
    .between(0, 1 + 1e-9)
    .all()
)

assert (
    dy_classification_summary[
        "Balanced Accuracy Mean"
    ]
    .between(0, 1)
    .all()
)

# Confirm one held-out prediction per player
# for every diagnostic classification model.

assert not (
    dy_classification_predictions.duplicated(
        subset=[
            "nfl_id",
            "Position",
            "Model"
        ]
    ).any()
)

for position in dy_positions:

    position_predictions = (
        dy_classification_predictions[
            dy_classification_predictions["Position"] ==
            position
        ]
    )

    for model_name, group in (
        position_predictions.groupby("Model")
    ):

        assert set(group["nfl_id"]) == set(
            fs_common_players[position]
        )

# Store supplementary diagnostic results.

section613_results.update({

    "parameters": dy_parameters,

    "feature_effects": dy_feature_effects,

    "unavailable_effects": dy_unavailable_effects,

    "effect_summary": dy_effect_summary,

    "effect_categories": dy_effect_categories,

    "tracking_effects": dy_tracking_effects,

    "movement_effects": dy_movement_effects,

    "movement_position_effects": (
        dy_movement_position_effects
    ),

    "drill_effects": dy_drill_effects,

    "top_features": dy_top_features,

    "feature_coverage": dy_feature_coverage,

    "player_coverage": dy_player_coverage,

    "coverage_summary": dy_coverage_summary,

    "player_coverage_summary": (
        dy_player_coverage_summary
    ),

    "duration_effects": dy_duration_effects,

    "duration_year_summary": (
        dy_duration_year_summary
    ),

    "duration_drill_comparison": (
        dy_duration_drill_comparison
    ),

    "pca_models": dy_pca_models,

    "pca_projections": dy_pca_projections,

    "pca_effects": dy_pca_effects,

    "pca_loadings": dy_pca_loadings,

    "sensitive_component_loadings": (
        dy_sensitive_component_loadings
    ),

    "classification_summary": (
        dy_classification_summary
    ),

    "classification_folds": (
        dy_classification_folds
    ),

    "classification_predictions": (
        dy_classification_predictions
    ),

    "confusion_matrices": (
        dy_confusion_matrices
    ),

    "final_summary": dy_final_summary
})

section6_results["draft_year_diagnostics"] = (
    section613_results
)

print("\nSECTION 6.13 FINAL SUMMARY")
print("=" * 65)

print(
    f"Position groups analyzed: "
    f"{len(dy_positions)}"
)

print(
    f"Players analyzed: "
    f"{len(dy_retained_ids)}"
)

print(
    f"Feature-level effects evaluated: "
    f"{len(dy_feature_effects)}"
)

print(
    f"Tracking feature effects evaluated: "
    f"{len(dy_tracking_effects)}"
)

print(
    f"Features with unavailable effect estimates: "
    f"{len(dy_unavailable_effects)}"
)

print(
    f"Position-drill combinations evaluated: "
    f"{len(dy_drill_effects)}"
)

print(
    f"Recording duration effects evaluated: "
    f"{len(dy_duration_effects)}"
)

print(
    f"Diagnostic classification experiments: "
    f"{len(dy_classification_summary)}"
)

print(
    "Original engineered features preserved: True"
)

print(
    "Original cluster assignments preserved: True"
)

print(
    "Diagnostic validation passed: True"
)

print(
    "\nSection 6.13 results stored successfully."
)

print(
    "Section 6.13 execution completed."
)
