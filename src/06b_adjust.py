# ============================================================
# 6.14 - Draft-Year-Adjusted Clustering
# ============================================================
# Evaluate alternative tracking feature adjustments while
# preserving the original clustering experiments.


# ============================================================
# 6.14.1 - Initialization and Parameters
# ============================================================

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

section614_start_time = time.perf_counter()

section614_results = {}

ADJ_RANDOM_SEED = CL_RANDOM_SEED

ADJ_K_VALUES = CL_K_VALUES.copy()

ADJ_PCA_THRESHOLDS = [0.80, 0.90, 0.95]

ADJ_EFFECT_THRESHOLD = 0.50

ADJ_MIN_YEAR_OBSERVATIONS = 5

ADJ_MIN_STD = 1e-8

ADJ_SHORTLIST_SIZE = 5

ADJ_CV_FOLDS = 5

# Provisional diagnostic thresholds.
# These are review criteria, not statistical guarantees.

ADJ_MAX_CRAMERS_V = 0.30

ADJ_MIN_SUBSAMPLE_ARI = 0.60

ADJ_MAX_COVERAGE_DIFFERENCE = 10.0

ADJ_MIN_SIZE_PASS_RATE = 0.80

# Model selection weights.

ADJ_SELECTION_WEIGHTS = {
    "internal_quality": 0.25,
    "initialization_stability": 0.15,
    "sample_stability": 0.35,
    "year_independence": 0.25
}

adj_experiment_definitions = {

    "B2": {
        "Name": "Mean-Centered Tracking",
        "Method": "mean_center",
        "Combined": False
    },

    "C2": {
        "Name": "Traditional + Mean-Centered Tracking",
        "Method": "mean_center",
        "Combined": True
    },

    "B3": {
        "Name": "Year-Standardized Tracking",
        "Method": "year_standardize",
        "Combined": False
    },

    "C3": {
        "Name": "Traditional + Year-Standardized Tracking",
        "Method": "year_standardize",
        "Combined": True
    },

    "B4": {
        "Name": "Filtered Tracking",
        "Method": "feature_exclusion",
        "Combined": False
    },

    "C4": {
        "Name": "Traditional + Filtered Tracking",
        "Method": "feature_exclusion",
        "Combined": True
    }
}

adj_positions = sorted(fs_feature_sets.keys())

adj_parameters = {

    "random_seed": ADJ_RANDOM_SEED,

    "candidate_k_values": ADJ_K_VALUES,

    "pca_thresholds": ADJ_PCA_THRESHOLDS,

    "feature_effect_threshold": ADJ_EFFECT_THRESHOLD,

    "minimum_year_observations": (
        ADJ_MIN_YEAR_OBSERVATIONS
    ),

    "minimum_standard_deviation": ADJ_MIN_STD,

    "shortlist_size": ADJ_SHORTLIST_SIZE,

    "maximum_cramers_v": ADJ_MAX_CRAMERS_V,

    "minimum_subsample_ari": ADJ_MIN_SUBSAMPLE_ARI,

    "maximum_coverage_difference": (
        ADJ_MAX_COVERAGE_DIFFERENCE
    ),

    "minimum_size_pass_rate": (
        ADJ_MIN_SIZE_PASS_RATE
    ),

    "selection_weights": ADJ_SELECTION_WEIGHTS
}

adj_original_features = (
    combined_player_features.copy(deep=True)
)

adj_original_assignments = (
    cl_final_assignments.copy(deep=True)
)

adj_original_selected_models = (
    cl_selected_models.copy(deep=True)
)

adj_metadata = (
    combined_player_features[
        [
            "nfl_id",
            "combine_position",
            "draft_year"
        ]
    ]
    .set_index("nfl_id")
)

adj_feature_sets = {}

adj_adjustment_records = []

adj_exclusion_records = []

adj_preprocessing_records = []

adj_pca_records = []

adj_effect_records = []

adj_candidate_records = []

adj_candidate_models = {}

adj_stability_records = []

adj_detailed_diagnostics = {}

adj_final_models = {}

adj_final_assignment_records = []

adj_skipped_records = []

print("SECTION 6.14: DRAFT-YEAR-ADJUSTED CLUSTERING")
print("=" * 70)

display(
    pd.DataFrame(
        list(adj_parameters.items()),
        columns=["Parameter", "Value"]
    )
)


# ============================================================
# 6.14.2 - Draft-Year Adjustment Functions
# ============================================================

def fit_year_adjustment(
    data,
    years,
    method
):

    data = data.copy()

    years = years.reindex(data.index)

    assert years.notna().all()

    pooled_means = data.mean()

    pooled_stds = data.std(ddof=0)

    pooled_stds = pooled_stds.where(
        pooled_stds > ADJ_MIN_STD,
        1.0
    ).fillna(1.0)

    year_means = {}

    year_stds = {}

    year_counts = {}

    for year in sorted(years.unique()):

        group = data.loc[
            years == year
        ]

        counts = group.notna().sum()

        means = group.mean()

        stds = group.std(ddof=0)

        # Fall back to pooled estimates when a year
        # has insufficient observed measurements.

        means = means.where(
            counts >= ADJ_MIN_YEAR_OBSERVATIONS,
            pooled_means
        )

        valid_std = (
            (counts >= ADJ_MIN_YEAR_OBSERVATIONS) &
            (stds > ADJ_MIN_STD)
        )

        stds = stds.where(
            valid_std,
            pooled_stds
        )

        year_means[year] = means

        year_stds[year] = stds

        year_counts[year] = counts

    return {

        "method": method,

        "columns": data.columns.tolist(),

        "pooled_means": pooled_means,

        "pooled_stds": pooled_stds,

        "year_means": year_means,

        "year_stds": year_stds,

        "year_counts": year_counts
    }


def apply_year_adjustment(
    data,
    years,
    parameters
):

    data = data[
        parameters["columns"]
    ].copy()

    years = years.reindex(data.index)

    adjusted = data.copy()

    method = parameters["method"]

    if method not in [
        "mean_center",
        "year_standardize"
    ]:

        return adjusted

    for year in sorted(years.unique()):

        mask = years == year

        means = parameters["year_means"].get(
            year,
            parameters["pooled_means"]
        )

        stds = parameters["year_stds"].get(
            year,
            parameters["pooled_stds"]
        )

        centered = data.loc[mask].subtract(
            means,
            axis=1
        )

        if method == "year_standardize":

            centered = centered.divide(
                stds,
                axis=1
            )

        adjusted.loc[mask] = centered

    # Adjustment must preserve the original missingness.

    assert adjusted.isna().equals(
        data.isna()
    )

    return adjusted


def calculate_adjusted_eta_squared(
    values,
    years
):

    analysis = pd.DataFrame({

        "Value": values,

        "Year": years

    }).dropna()

    if analysis.empty:

        return np.nan

    groups = [
        group["Value"].to_numpy(dtype=float)
        for _, group in analysis.groupby("Year")
    ]

    if len(groups) < 2:

        return np.nan

    if min(map(len, groups)) < (
        ADJ_MIN_YEAR_OBSERVATIONS
    ):

        return np.nan

    values = analysis["Value"].to_numpy(
        dtype=float
    )

    grand_mean = values.mean()

    ss_total = np.sum(
        (values - grand_mean) ** 2
    )

    if ss_total <= 0:

        return np.nan

    ss_between = sum(

        len(group) *
        (group.mean() - grand_mean) ** 2

        for group in groups
    )

    return float(
        ss_between / ss_total
    )


# ============================================================
# 6.14.3 - Construct Adjusted Tracking Feature Sets
# ============================================================

for position in adj_positions:

    adj_feature_sets[position] = {}

    player_ids = list(
        fs_common_players[position]
    )

    years = adj_metadata.loc[
        player_ids,
        "draft_year"
    ]

    traditional_matrix = fs_feature_sets[
        position
    ]["A"]["selected_matrix"].copy()

    tracking_matrix = fs_feature_sets[
        position
    ]["B"]["selected_matrix"].copy()

    assert traditional_matrix.index.tolist() == (
        player_ids
    )

    assert tracking_matrix.index.tolist() == (
        player_ids
    )

    position_effects = dy_feature_effects[

        (
            dy_feature_effects["Position"] ==
            position
        ) &

        (
            dy_feature_effects["Experiment"] ==
            "B"
        )
    ]

    strongly_associated_features = (

        position_effects.loc[

            position_effects["Eta Squared"] >=
            ADJ_EFFECT_THRESHOLD,

            "Feature"
        ].tolist()
    )

    strongly_associated_features = [

        feature

        for feature in strongly_associated_features

        if feature in tracking_matrix.columns
    ]

    method_matrices = {}

    method_parameters = {}

    # Method 1: Within-year mean-centering.

    center_parameters = fit_year_adjustment(

        tracking_matrix,

        years,

        method="mean_center"
    )

    method_matrices["mean_center"] = (
        apply_year_adjustment(

            tracking_matrix,

            years,

            center_parameters
        )
    )

    method_parameters["mean_center"] = (
        center_parameters
    )

    # Method 2: Within-year standardization.

    standardize_parameters = fit_year_adjustment(

        tracking_matrix,

        years,

        method="year_standardize"
    )

    method_matrices["year_standardize"] = (
        apply_year_adjustment(

            tracking_matrix,

            years,

            standardize_parameters
        )
    )

    method_parameters["year_standardize"] = (
        standardize_parameters
    )

    # Method 3: Targeted feature exclusion.

    method_matrices["feature_exclusion"] = (

        tracking_matrix.drop(

            columns=strongly_associated_features
        )
    )

    method_parameters["feature_exclusion"] = {

        "method": "feature_exclusion",

        "excluded_features": (
            strongly_associated_features
        ),

        "effect_threshold": (
            ADJ_EFFECT_THRESHOLD
        )
    }

    for feature in strongly_associated_features:

        feature_effect = position_effects.loc[

            position_effects["Feature"] ==
            feature,

            "Eta Squared"

        ].iloc[0]

        adj_exclusion_records.append({

            "Position": position,

            "Feature": feature,

            "Eta Squared": feature_effect,

            "Reason": (
                "Very large draft-year effect"
            )
        })

    # Construct all six supplementary experiments.

    for experiment, definition in (
        adj_experiment_definitions.items()
    ):

        method = definition["Method"]

        adjusted_tracking = (
            method_matrices[method].copy()
        )

        if definition["Combined"]:

            adjusted_matrix = pd.concat(

                [
                    traditional_matrix,
                    adjusted_tracking
                ],

                axis=1
            )

        else:

            adjusted_matrix = (
                adjusted_tracking.copy()
            )

        assert adjusted_matrix.index.tolist() == (
            player_ids
        )

        assert adjusted_matrix.columns.is_unique

        adj_feature_sets[position][experiment] = {

            "experiment_name": definition["Name"],

            "method": method,

            "combined": definition["Combined"],

            "player_ids": player_ids.copy(),

            "original_tracking_matrix": (
                tracking_matrix.copy()
            ),

            "adjusted_tracking_matrix": (
                adjusted_tracking.copy()
            ),

            "observed_matrix": (
                adjusted_matrix.copy()
            ),

            "adjustment_parameters": (
                method_parameters[method]
            ),

            "excluded_tracking_features": (

                strongly_associated_features.copy()

                if method == "feature_exclusion"

                else []
            )
        }

        adj_adjustment_records.append({

            "Position": position,

            "Experiment": experiment,

            "Method": method,

            "Players": len(player_ids),

            "Original Tracking Features": (
                tracking_matrix.shape[1]
            ),

            "Adjusted Tracking Features": (
                adjusted_tracking.shape[1]
            ),

            "Excluded Tracking Features": (

                tracking_matrix.shape[1] -

                adjusted_tracking.shape[1]
            ),

            "Total Features": (
                adjusted_matrix.shape[1]
            ),

            "Missing Values": int(

                adjusted_matrix.isna().sum().sum()
            )
        })

adj_adjustment_summary = pd.DataFrame(
    adj_adjustment_records
)

adj_feature_exclusions = pd.DataFrame(
    adj_exclusion_records
)

print("\nADJUSTED FEATURE CONSTRUCTION")
print("=" * 70)

display(adj_adjustment_summary)

print("\nFeatures excluded in B4 and C4:")

display(
    adj_feature_exclusions.groupby(
        "Position"
    ).size().rename("Excluded Features")
)


# ============================================================
# 6.14.4 - Imputation, Scaling, Balancing and PCA
# ============================================================

def construct_adjusted_representations(
    observed_matrix,
    combined
):

    # Remove features that became constant or entirely
    # missing after adjustment.

    valid_features = [

        feature

        for feature in observed_matrix.columns

        if (

            observed_matrix[feature].notna().any()

            and

            observed_matrix[feature].nunique(
                dropna=True
            ) > 1

            and

            observed_matrix[feature].std(
                ddof=0
            ) > ADJ_MIN_STD
        )
    ]

    removed_features = [

        feature

        for feature in observed_matrix.columns

        if feature not in valid_features
    ]

    selected_matrix = (
        observed_matrix[valid_features].copy()
    )

    if selected_matrix.shape[1] == 0:

        raise ValueError(
            "No valid adjusted features remain."
        )

    # Median imputation after adjustment.

    imputer = SimpleImputer(
        strategy="median"
    )

    imputed_matrix = pd.DataFrame(

        imputer.fit_transform(
            selected_matrix
        ),

        index=selected_matrix.index,

        columns=selected_matrix.columns
    )

    # Pooled positional standardization.

    scaler = StandardScaler()

    standardized_matrix = pd.DataFrame(

        scaler.fit_transform(
            imputed_matrix
        ),

        index=imputed_matrix.index,

        columns=imputed_matrix.columns
    )

    assert np.isfinite(
        standardized_matrix.to_numpy()
    ).all()

    representations = {

        "Standardized": (
            standardized_matrix.copy()
        )
    }

    pca_models = {}

    pca_summary = []

    balancing_parameters = None

    balanced_matrix = None

    # Balance traditional and tracking feature blocks.

    if combined:

        traditional_columns = [

            feature

            for feature in standardized_matrix.columns

            if feature in traditional_feature_columns
        ]

        tracking_columns = [

            feature

            for feature in standardized_matrix.columns

            if feature in tracking_feature_columns
        ]

        assert len(traditional_columns) > 0

        assert len(tracking_columns) > 0

        traditional_weight = (

            1 / np.sqrt(
                len(traditional_columns)
            )
        )

        tracking_weight = (

            1 / np.sqrt(
                len(tracking_columns)
            )
        )

        balanced_matrix = (
            standardized_matrix.copy()
        )

        balanced_matrix[
            traditional_columns
        ] *= traditional_weight

        balanced_matrix[
            tracking_columns
        ] *= tracking_weight

        representations["Balanced"] = (
            balanced_matrix.copy()
        )

        balancing_parameters = {

            "traditional_features": (
                len(traditional_columns)
            ),

            "tracking_features": (
                len(tracking_columns)
            ),

            "traditional_weight": (
                traditional_weight
            ),

            "tracking_weight": tracking_weight
        }

    # Fit new PCA models after adjustment.

    pca_inputs = {

        "Standardized": standardized_matrix
    }

    if combined:

        pca_inputs["Balanced"] = balanced_matrix

    for input_name, matrix in pca_inputs.items():

        max_components = min(

            matrix.shape[0] - 1,

            matrix.shape[1]
        )

        pca = PCA(

            n_components=max_components,

            svd_solver="full"
        )

        coordinates = pca.fit_transform(
            matrix
        )

        cumulative_variance = np.cumsum(
            pca.explained_variance_ratio_
        )

        component_names = [

            f"PC{i + 1}"

            for i in range(max_components)
        ]

        loadings = pd.DataFrame(

            pca.components_.T,

            index=matrix.columns,

            columns=component_names
        )

        pca_models[input_name] = {

            "model": pca,

            "loadings": loadings,

            "explained_variance": (
                pca.explained_variance_ratio_
            ),

            "cumulative_variance": (
                cumulative_variance
            )
        }

        for threshold in ADJ_PCA_THRESHOLDS:

            n_components = min(

                int(

                    np.searchsorted(

                        cumulative_variance,

                        threshold
                    ) + 1
                ),

                max_components
            )

            prefix = (

                "Balanced_PCA"

                if input_name == "Balanced"

                else "PCA"
            )

            representation_name = (

                f"{prefix}_{int(threshold * 100)}"
            )

            representations[
                representation_name
            ] = pd.DataFrame(

                coordinates[:, :n_components],

                index=matrix.index,

                columns=component_names[
                    :n_components
                ]
            )

            pca_summary.append({

                "Input": input_name,

                "Representation": (
                    representation_name
                ),

                "Target Variance": threshold,

                "Components": n_components,

                "Explained Variance": (

                    cumulative_variance[
                        n_components - 1
                    ]
                )
            })

    return {

        "selected_matrix": selected_matrix,

        "selected_features": (
            selected_matrix.columns.tolist()
        ),

        "removed_features": removed_features,

        "imputed_matrix": imputed_matrix,

        "standardized_matrix": (
            standardized_matrix
        ),

        "balanced_matrix": balanced_matrix,

        "imputer": imputer,

        "scaler": scaler,

        "representations": representations,

        "pca_models": pca_models,

        "pca_summary": pd.DataFrame(
            pca_summary
        ),

        "balancing_parameters": (
            balancing_parameters
        )
    }


for position in adj_positions:

    for experiment, feature_set in (
        adj_feature_sets[position].items()
    ):

        preprocessing = (
            construct_adjusted_representations(

                feature_set["observed_matrix"],

                feature_set["combined"]
            )
        )

        feature_set.update(preprocessing)

        selected_features = (
            feature_set["selected_features"]
        )

        selected_matrix = (
            feature_set["selected_matrix"]
        )

        adj_preprocessing_records.append({

            "Position": position,

            "Experiment": experiment,

            "Players": len(
                selected_matrix
            ),

            "Traditional Features": sum(

                feature in traditional_feature_columns

                for feature in selected_features
            ),

            "Tracking Features": sum(

                feature in tracking_feature_columns

                for feature in selected_features
            ),

            "Final Features": len(
                selected_features
            ),

            "Post-Adjustment Features Removed": len(

                feature_set["removed_features"]
            ),

            "Missing Values Imputed": int(

                selected_matrix.isna().sum().sum()
            ),

            "Representations": len(

                feature_set["representations"]
            )
        })

        pca_table = (
            feature_set["pca_summary"].copy()
        )

        pca_table.insert(
            0,
            "Experiment",
            experiment
        )

        pca_table.insert(
            0,
            "Position",
            position
        )

        adj_pca_records.append(pca_table)

adj_preprocessing_summary = pd.DataFrame(
    adj_preprocessing_records
)

adj_pca_summary = pd.concat(

    adj_pca_records,

    ignore_index=True
)

print("\nADJUSTED FEATURE PREPROCESSING")
print("=" * 70)

display(adj_preprocessing_summary)

print("\nPCA Representation Summary:")

display(
    adj_pca_summary.round(4)
)


# ============================================================
# 6.14.5 - Adjustment Effectiveness Diagnostics
# ============================================================

for position in adj_positions:

    years = adj_metadata.loc[

        fs_common_players[position],

        "draft_year"
    ]

    original_matrix = fs_feature_sets[
        position
    ]["B"]["selected_matrix"]

    for experiment in ["B2", "B3", "B4"]:

        feature_set = adj_feature_sets[
            position
        ][experiment]

        adjusted_matrix = (
            feature_set["adjusted_tracking_matrix"]
        )

        for feature in adjusted_matrix.columns:

            original_effect = (
                calculate_adjusted_eta_squared(

                    original_matrix[feature],

                    years
                )
            )

            adjusted_effect = (
                calculate_adjusted_eta_squared(

                    adjusted_matrix[feature],

                    years
                )
            )

            adj_effect_records.append({

                "Position": position,

                "Experiment": experiment,

                "Feature": feature,

                "Original Eta Squared": (
                    original_effect
                ),

                "Adjusted Eta Squared": (
                    adjusted_effect
                ),

                "Effect Reduction": (

                    original_effect -

                    adjusted_effect
                )
            })

adj_feature_effects = pd.DataFrame(
    adj_effect_records
)

adj_effect_summary = (

    adj_feature_effects

    .groupby(
        ["Position", "Experiment"]
    )

    .agg(

        Features=("Feature", "count"),

        Original_Mean_Eta_Squared=(

            "Original Eta Squared", "mean"
        ),

        Adjusted_Mean_Eta_Squared=(

            "Adjusted Eta Squared", "mean"
        ),

        Mean_Effect_Reduction=(

            "Effect Reduction", "mean"
        ),

        Maximum_Adjusted_Eta_Squared=(

            "Adjusted Eta Squared", "max"
        )
    )

    .reset_index()
)

print("\nFEATURE-LEVEL ADJUSTMENT EFFECTIVENESS")
print("=" * 70)

display(
    adj_effect_summary.round(6)
)

plt.figure(figsize=(12, 6))

sns.barplot(

    data=adj_effect_summary,

    x="Position",

    y="Adjusted_Mean_Eta_Squared",

    hue="Experiment"
)

plt.title(
    "Mean Draft-Year Effect After Adjustment"
)

plt.ylabel("Mean Eta Squared")

plt.tight_layout()
plt.show()


# ============================================================
# 6.14.6 - Cross-Validated Draft-Year Classification
# ============================================================
# Year labels are used to construct the adjustment.
#
# Therefore, classification after adjustment is a
# diagnostic of residual year information, not a
# deployable draft-year prediction model.
#
# Adjustment parameters and feature exclusion are
# fitted independently inside each training fold.


class FoldYearAdjustment(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        method="none",
        tracking_columns=(),
        effect_threshold=0.50
    ):

        self.method = method

        self.tracking_columns = tracking_columns

        self.effect_threshold = effect_threshold

    def fit(self, X, y=None):

        data = X.drop(
            columns="__draft_year__"
        ).copy()

        years = X["__draft_year__"]

        self.columns_ = data.columns.tolist()

        self.tracking_columns_ = [

            feature

            for feature in self.tracking_columns

            if feature in data.columns
        ]

        self.excluded_features_ = []

        self.adjustment_parameters_ = None

        if self.method in [

            "mean_center",

            "year_standardize"
        ]:

            self.adjustment_parameters_ = (

                fit_year_adjustment(

                    data[self.tracking_columns_],

                    years,

                    self.method
                )
            )

        elif self.method == "feature_exclusion":

            for feature in self.tracking_columns_:

                effect = (
                    calculate_adjusted_eta_squared(

                        data[feature],

                        years
                    )
                )

                if (

                    np.isfinite(effect)

                    and

                    effect >= self.effect_threshold
                ):

                    self.excluded_features_.append(
                        feature
                    )

        return self

    def transform(self, X):

        data = X[self.columns_].copy()

        years = X["__draft_year__"]

        if self.adjustment_parameters_ is not None:

            adjusted = apply_year_adjustment(

                data[self.tracking_columns_],

                years,

                self.adjustment_parameters_
            )

            data.loc[
                :,
                self.tracking_columns_
            ] = adjusted

        if self.excluded_features_:

            data = data.drop(

                columns=self.excluded_features_
            )

        # The draft-year column is never passed to
        # the downstream logistic regression model.

        return data


adj_classification_records = []

adj_classification_fold_records = []

for position in adj_positions:

    player_ids = list(
        fs_common_players[position]
    )

    years = adj_metadata.loc[

        player_ids,

        "draft_year"
    ]

    original_traditional = fs_feature_sets[
        position
    ]["A"]["selected_matrix"]

    original_tracking = fs_feature_sets[
        position
    ]["B"]["selected_matrix"]

    original_combined = pd.concat(

        [
            original_traditional,
            original_tracking
        ],

        axis=1
    )

    diagnostic_definitions = {

        "A": {

            "Matrix": original_traditional,

            "Method": "none"
        },

        "B": {

            "Matrix": original_tracking,

            "Method": "none"
        },

        "C": {

            "Matrix": original_combined,

            "Method": "none"
        }
    }

    for experiment, definition in (
        adj_experiment_definitions.items()
    ):

        diagnostic_definitions[experiment] = {

            "Matrix": (

                original_combined

                if definition["Combined"]

                else original_tracking
            ),

            "Method": definition["Method"]
        }

    n_splits = min(

        ADJ_CV_FOLDS,

        int(years.value_counts().min())
    )

    cv = StratifiedKFold(

        n_splits=n_splits,

        shuffle=True,

        random_state=ADJ_RANDOM_SEED
    )

    cv_splits = list(

        cv.split(

            np.zeros(len(years)),

            years
        )
    )

    for experiment, definition in (
        diagnostic_definitions.items()
    ):

        matrix = definition["Matrix"].copy()

        matrix["__draft_year__"] = years

        classifier = Pipeline([

            (

                "year_adjustment",

                FoldYearAdjustment(

                    method=definition["Method"],

                    tracking_columns=tuple(

                        original_tracking.columns
                    ),

                    effect_threshold=(
                        ADJ_EFFECT_THRESHOLD
                    )
                )
            ),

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

                    random_state=ADJ_RANDOM_SEED
                )
            )
        ])

        with threadpool_limits(limits=1):

            scores = cross_validate(

                classifier,

                matrix,

                years,

                cv=cv_splits,

                scoring={

                    "accuracy": "accuracy",

                    "balanced_accuracy": (
                        "balanced_accuracy"
                    ),

                    "f1_macro": "f1_macro"
                },

                error_score="raise"
            )

        adj_classification_records.append({

            "Position": position,

            "Experiment": experiment,

            "Method": definition["Method"],

            "Players": len(years),

            "CV Folds": n_splits,

            "Accuracy Mean": (

                scores["test_accuracy"].mean()
            ),

            "Balanced Accuracy Mean": (

                scores[
                    "test_balanced_accuracy"
                ].mean()
            ),

            "Balanced Accuracy Std": (

                scores[
                    "test_balanced_accuracy"
                ].std()
            ),

            "Macro F1 Mean": (

                scores["test_f1_macro"].mean()
            )
        })

        for fold in range(n_splits):

            adj_classification_fold_records.append({

                "Position": position,

                "Experiment": experiment,

                "Fold": fold + 1,

                "Balanced Accuracy": (

                    scores[
                        "test_balanced_accuracy"
                    ][fold]
                ),

                "Accuracy": (

                    scores[
                        "test_accuracy"
                    ][fold]
                )
            })

adj_classification_summary = pd.DataFrame(
    adj_classification_records
)

adj_classification_folds = pd.DataFrame(
    adj_classification_fold_records
)

adj_classification_comparison = (

    adj_classification_summary.pivot(

        index="Position",

        columns="Experiment",

        values="Balanced Accuracy Mean"
    )
)

print("\nRESIDUAL DRAFT-YEAR CLASSIFICATION")
print("=" * 70)

display(
    adj_classification_comparison.round(4)
)

plt.figure(figsize=(15, 6))

sns.barplot(

    data=adj_classification_summary,

    x="Position",

    y="Balanced Accuracy Mean",

    hue="Experiment"
)

plt.axhline(

    1 / 3,

    color="black",

    linestyle="--",

    label="Three-class baseline"
)

plt.ylim(0, 1.05)

plt.title(
    "Draft-Year Classification Before and After Adjustment"
)

plt.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

plt.tight_layout()
plt.show()


# ============================================================
# 6.14.7 - K-Means Configuration Evaluation
# ============================================================

def evaluate_adjusted_cluster_bias(
    position,
    experiment,
    labels
):

    feature_set = adj_feature_sets[
        position
    ][experiment]

    matrix = feature_set["selected_matrix"]

    metadata = adj_metadata.loc[

        matrix.index,

        ["draft_year"]

    ].copy()

    metadata["Cluster"] = labels

    metadata["Measurement Coverage"] = (

        matrix.notna().mean(axis=1) * 100
    )

    year_table = pd.crosstab(

        metadata["Cluster"],

        metadata["draft_year"]
    )

    cramers_v, year_p, sparse_fraction = (

        calculate_cramers_v(
            year_table
        )
    )

    coverage_means = (

        metadata.groupby("Cluster")[

            "Measurement Coverage"

        ].mean()
    )

    coverage_difference = (

        coverage_means.max() -

        coverage_means.min()
    )

    coverage_groups = [

        group["Measurement Coverage"].to_numpy()

        for _, group in metadata.groupby("Cluster")
    ]

    if metadata[
        "Measurement Coverage"
    ].nunique() > 1:

        coverage_statistic, coverage_p = kruskal(
            *coverage_groups
        )

    else:

        coverage_statistic = 0.0

        coverage_p = 1.0

    return {

        "Draft-Year Cramers V": cramers_v,

        "Draft-Year P-Value": year_p,

        "Sparse Expected Cell Fraction": (
            sparse_fraction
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

        "draft_year_table": year_table,

        "player_diagnostics": metadata
    }


print("\nADJUSTED K-MEANS CONFIGURATIONS")
print("=" * 70)

for position in adj_positions:

    print(f"Evaluating {position}...")

    for experiment, feature_set in (
        adj_feature_sets[position].items()
    ):

        for representation, matrix in (
            feature_set["representations"].items()
        ):

            X = matrix.to_numpy(dtype=float)

            n_players = len(X)

            minimum_size = (
                get_minimum_cluster_size(
                    n_players
                )
            )

            for k in ADJ_K_VALUES:

                if (

                    k >= n_players

                    or

                    k * minimum_size > n_players
                ):

                    adj_skipped_records.append({

                        "Position": position,

                        "Experiment": experiment,

                        "Representation": (
                            representation
                        ),

                        "K": k,

                        "Reason": (
                            "Insufficient players "
                            "for cluster size requirement"
                        )
                    })

                    continue

                model, labels = fit_kmeans_model(

                    X,

                    k,

                    ADJ_RANDOM_SEED
                )

                metrics = evaluate_cluster_labels(

                    X,

                    labels
                )

                eligible = bool(

                    metrics["Valid Partition"]

                    and

                    metrics["Size Requirement Met"]

                    and

                    metrics["Actual Clusters"] == k
                )

                if metrics["Valid Partition"]:

                    bias = (
                        evaluate_adjusted_cluster_bias(

                            position,

                            experiment,

                            labels
                        )
                    )

                else:

                    bias = {

                        "Draft-Year Cramers V": np.nan,

                        "Coverage Mean Difference": (
                            np.nan
                        )
                    }

                key = (

                    position,

                    experiment,

                    representation,

                    k
                )

                adj_candidate_models[key] = {

                    "model": model,

                    "labels": labels.copy(),

                    "metrics": metrics,

                    "bias": bias
                }

                adj_candidate_records.append({

                    "Position": position,

                    "Experiment": experiment,

                    "Representation": representation,

                    "K": k,

                    "Players": n_players,

                    "Dimensions": X.shape[1],

                    "Inertia": model.inertia_,

                    **metrics,

                    "Draft-Year Cramers V": (

                        bias["Draft-Year Cramers V"]
                    ),

                    "Coverage Mean Difference": (

                        bias["Coverage Mean Difference"]
                    ),

                    "Eligible": eligible
                })

adj_candidate_summary = pd.DataFrame(
    adj_candidate_records
)

adj_candidate_counts = (

    adj_candidate_summary

    .groupby(
        ["Position", "Experiment"]
    )

    .agg(

        Configurations=("K", "count"),

        Eligible=("Eligible", "sum")
    )

    .reset_index()
)

display(adj_candidate_counts)

print(

    f"\nConfigurations evaluated: "

    f"{len(adj_candidate_summary)}"
)

print(

    f"Eligible configurations: "

    f"{adj_candidate_summary['Eligible'].sum()}"
)


# ============================================================
# 6.14.8 - Candidate Shortlisting and Stability
# ============================================================

adj_eligible_candidates = (

    adj_candidate_summary[

        adj_candidate_summary["Eligible"]

    ].copy()
)

adj_shortlist_records = []

for keys, group in (
    adj_eligible_candidates.groupby(
        ["Position", "Experiment"]
    )
):

    group = group.copy()

    # Rank internal quality within each representation.
    # Avoid directly treating silhouette values from
    # different feature spaces as equivalent.

    group["Silhouette Rank"] = (

        group.groupby("Representation")[

            "Silhouette"

        ].rank(

            ascending=True,

            pct=True
        )
    )

    group["Davies-Bouldin Rank"] = (

        group.groupby("Representation")[

            "Davies-Bouldin"

        ].rank(

            ascending=False,

            pct=True
        )
    )

    group["Calinski-Harabasz Rank"] = (

        group.groupby("Representation")[

            "Calinski-Harabasz"

        ].rank(

            ascending=True,

            pct=True
        )
    )

    group["Internal Quality Score"] = (

        group["Silhouette Rank"] +

        group["Davies-Bouldin Rank"] +

        group["Calinski-Harabasz Rank"]

    ) / 3

    group["Year Independence Score"] = (

        1 -

        group["Draft-Year Cramers V"]
    )

    group["Shortlist Score"] = (

        0.60 * group["Internal Quality Score"] +

        0.40 * group["Year Independence Score"]
    )

    group = group.sort_values(

        [

            "Shortlist Score",

            "Draft-Year Cramers V",

            "Silhouette",

            "K"
        ],

        ascending=[

            False,

            True,

            False,

            True
        ]
    )

    shortlist = group.head(
        ADJ_SHORTLIST_SIZE
    )

    adj_shortlist_records.append(shortlist)

adj_shortlist_summary = pd.concat(

    adj_shortlist_records,

    ignore_index=True
)

print("\nADJUSTED MODEL STABILITY EVALUATION")
print("=" * 70)

for _, candidate in (
    adj_shortlist_summary.iterrows()
):

    position = candidate["Position"]

    experiment = candidate["Experiment"]

    representation = candidate["Representation"]

    k = int(candidate["K"])

    key = (

        position,

        experiment,

        representation,

        k
    )

    matrix = adj_feature_sets[
        position
    ][experiment]["representations"][
        representation
    ]

    X = matrix.to_numpy(dtype=float)

    labels = adj_candidate_models[key]["labels"]

    initialization = (
        evaluate_initialization_stability(

            X,

            k,

            labels
        )
    )

    subsampling = evaluate_subsample_stability(

        X,

        k,

        labels
    )

    bias = evaluate_adjusted_cluster_bias(

        position,

        experiment,

        labels
    )

    adj_detailed_diagnostics[key] = {

        "initialization": initialization,

        "subsampling": subsampling,

        "bias": bias
    }

    initialization_metrics = {

        name: value

        for name, value in initialization.items()

        if name != "scores"
    }

    subsampling_metrics = {

        name: value

        for name, value in subsampling.items()

        if name != "scores"
    }

    adj_stability_records.append({

        **candidate.to_dict(),

        **initialization_metrics,

        **subsampling_metrics,

        "Draft-Year P-Value": (

            bias["Draft-Year P-Value"]
        ),

        "Sparse Expected Cell Fraction": (

            bias["Sparse Expected Cell Fraction"]
        ),

        "Coverage P-Value": (

            bias["Coverage P-Value"]
        )
    })

adj_stability_summary = pd.DataFrame(
    adj_stability_records
)

print(

    f"Stability configurations evaluated: "

    f"{len(adj_stability_summary)}"
)

display(

    adj_stability_summary[

        [

            "Position",

            "Experiment",

            "Representation",

            "K",

            "Silhouette",

            "Initialization ARI Mean",

            "Subsample ARI Mean",

            "Draft-Year Cramers V"
        ]
    ].round(4)
)


# ============================================================
# 6.14.9 - Supplementary Model Selection
# ============================================================

adj_model_selection = (
    adj_stability_summary.copy()
)

adj_model_selection["Selection Score"] = (

    ADJ_SELECTION_WEIGHTS[
        "internal_quality"
    ] *

    adj_model_selection[
        "Internal Quality Score"
    ]

    +

    ADJ_SELECTION_WEIGHTS[
        "initialization_stability"
    ] *

    adj_model_selection[
        "Initialization ARI Mean"
    ].clip(0, 1)

    +

    ADJ_SELECTION_WEIGHTS[
        "sample_stability"
    ] *

    adj_model_selection[
        "Subsample ARI Mean"
    ].clip(0, 1)

    +

    ADJ_SELECTION_WEIGHTS[
        "year_independence"
    ] *

    adj_model_selection[
        "Year Independence Score"
    ]
)

adj_model_selection["Draft-Year Flag"] = (

    adj_model_selection["Draft-Year Cramers V"] >

    ADJ_MAX_CRAMERS_V
)

adj_model_selection["Low Stability Flag"] = (

    adj_model_selection["Subsample ARI Mean"] <

    ADJ_MIN_SUBSAMPLE_ARI
)

adj_model_selection["Coverage Flag"] = (

    adj_model_selection["Coverage Mean Difference"] >

    ADJ_MAX_COVERAGE_DIFFERENCE
)

adj_model_selection["Size Stability Flag"] = (

    adj_model_selection["Subsample Size Pass Rate"] <

    ADJ_MIN_SIZE_PASS_RATE
)

adj_flag_columns = [

    "Draft-Year Flag",

    "Low Stability Flag",

    "Coverage Flag",

    "Size Stability Flag"
]

adj_model_selection["Review Flag Count"] = (

    adj_model_selection[
        adj_flag_columns
    ].sum(axis=1)
)

adj_model_selection["Review Criteria Met"] = (

    adj_model_selection["Review Flag Count"] == 0
)

# Prefer configurations satisfying all review criteria.
# If none satisfy them, retain the highest-scoring
# provisional configuration and explicitly flag it.

adj_model_selection = (

    adj_model_selection.sort_values(

        [

            "Position",

            "Experiment",

            "Review Criteria Met",

            "Selection Score",

            "Draft-Year Cramers V"
        ],

        ascending=[

            True,

            True,

            False,

            False,

            True
        ]
    )
)

adj_selected_models = (

    adj_model_selection.drop_duplicates(

        subset=["Position", "Experiment"]

    )

    .reset_index(drop=True)
)

for _, selected in adj_selected_models.iterrows():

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

    feature_set = adj_feature_sets[
        position
    ][experiment]

    matrix = feature_set["representations"][
        representation
    ]

    X = matrix.to_numpy(dtype=float)

    model, labels = fit_kmeans_model(

        X,

        k,

        ADJ_RANDOM_SEED
    )

    metrics = evaluate_cluster_labels(

        X,

        labels
    )

    assert metrics["Size Requirement Met"]

    assert metrics["Actual Clusters"] == k

    assert np.isclose(

        adjusted_rand_score(

            adj_candidate_models[key]["labels"],

            labels
        ),

        1.0
    )

    assignments = pd.DataFrame({

        "nfl_id": matrix.index.tolist(),

        "combine_position": position,

        "Experiment": experiment,

        "Representation": representation,

        "Cluster": labels
    })

    centroid_distances = model.transform(X)

    assignments["Centroid Distance"] = (

        centroid_distances[

            np.arange(len(X)),

            labels
        ]
    )

    centroids = pd.DataFrame(

        model.cluster_centers_,

        columns=matrix.columns
    )

    centroids.index.name = "Cluster"

    # Cluster profiles in the adjusted standardized
    # feature space for later interpretation.

    adjusted_profiles = (

        feature_set["standardized_matrix"]

        .assign(Cluster=labels)

        .groupby("Cluster")

        .mean()
    )

    # Original observed measurements are also retained
    # to support interpretation in physical units.

    original_profiles_matrix = (

        combined_player_features

        .set_index("nfl_id")

        .loc[

            matrix.index,

            feature_set["selected_features"]
        ]
    )

    original_profiles = (

        original_profiles_matrix

        .assign(Cluster=labels)

        .groupby("Cluster")

        .mean()
    )

    adj_final_models.setdefault(

        position,

        {}
    )[experiment] = {

        "model": model,

        "representation": representation,

        "k": k,

        "matrix": matrix.copy(),

        "labels": labels.copy(),

        "assignments": assignments,

        "centroids": centroids,

        "metrics": metrics,

        "selection_record": selected.to_dict(),

        "diagnostics": (

            adj_detailed_diagnostics[key]
        ),

        "selected_features": (

            feature_set["selected_features"]
        ),

        "adjusted_feature_profiles": (

            adjusted_profiles
        ),

        "original_feature_profiles": (

            original_profiles
        )
    }

    adj_final_assignment_records.append(
        assignments
    )

adj_final_assignments = pd.concat(

    adj_final_assignment_records,

    ignore_index=True
)

adj_selected_display_columns = [

    "Position",

    "Experiment",

    "Representation",

    "K",

    "Silhouette",

    "Davies-Bouldin",

    "Initialization ARI Mean",

    "Subsample ARI Mean",

    "Draft-Year Cramers V",

    "Minimum Cluster Size",

    "Selection Score",

    "Review Criteria Met"
]

print("\nSELECTED SUPPLEMENTARY MODELS")
print("=" * 70)

display(

    adj_selected_models[

        adj_selected_display_columns

    ].round(4)
)

adj_flagged_models = adj_selected_models[

    ~adj_selected_models["Review Criteria Met"]
]

print("\nModels Requiring Further Review:")

display(

    adj_flagged_models[

        [

            "Position",

            "Experiment",

            "Representation",

            "K",

            *adj_flag_columns
        ]
    ]
)


# ============================================================
# 6.14.10 - Original vs Adjusted Model Comparison
# ============================================================

adj_comparison_records = []

for position in adj_positions:

    for experiment, model_data in (
        adj_final_models[position].items()
    ):

        original_experiment = experiment[0]

        original_model = cl_final_models[
            position
        ][original_experiment]

        original_selection = (

            original_model["selection_record"]
        )

        adjusted_selection = (

            model_data["selection_record"]
        )

        original_assignments = (

            original_model["assignments"]

            .set_index("nfl_id")
        )

        adjusted_assignments = (

            model_data["assignments"]

            .set_index("nfl_id")
        )

        assert set(original_assignments.index) == (
            set(adjusted_assignments.index)
        )

        original_labels = (

            original_assignments.loc[

                adjusted_assignments.index,

                "Cluster"

            ].to_numpy()
        )

        adjusted_labels = (

            adjusted_assignments[
                "Cluster"
            ].to_numpy()
        )

        partition_ari = adjusted_rand_score(

            original_labels,

            adjusted_labels
        )

        original_v = original_selection[
            "Draft-Year Cramers V"
        ]

        adjusted_v = adjusted_selection[
            "Draft-Year Cramers V"
        ]

        # Compare both partitions in the same original
        # standardized reference feature space.

        reference_matrix = fs_feature_sets[
            position
        ][original_experiment][
            "standardized_matrix"
        ].loc[
            adjusted_assignments.index
        ]

        original_reference_silhouette = (

            silhouette_score(

                reference_matrix,

                original_labels
            )
        )

        adjusted_reference_silhouette = (

            silhouette_score(

                reference_matrix,

                adjusted_labels
            )
        )

        adj_comparison_records.append({

            "Position": position,

            "Original Experiment": (
                original_experiment
            ),

            "Adjusted Experiment": experiment,

            "Original K": original_model["k"],

            "Adjusted K": model_data["k"],

            "Original Silhouette": (

                original_selection["Silhouette"]
            ),

            "Adjusted Silhouette": (

                adjusted_selection["Silhouette"]
            ),

            "Original Reference Silhouette": (

                original_reference_silhouette
            ),

            "Adjusted Reference Silhouette": (

                adjusted_reference_silhouette
            ),

            "Original Subsample ARI": (

                original_selection[
                    "Subsample ARI Mean"
                ]
            ),

            "Adjusted Subsample ARI": (

                adjusted_selection[
                    "Subsample ARI Mean"
                ]
            ),

            "Original Cramers V": original_v,

            "Adjusted Cramers V": adjusted_v,

            "Cramers V Reduction": (

                original_v - adjusted_v
            ),

            "Original vs Adjusted ARI": (

                partition_ari
            ),

            "Review Criteria Met": (

                adjusted_selection[
                    "Review Criteria Met"
                ]
            )
        })

adj_model_comparison = pd.DataFrame(
    adj_comparison_records
)

adj_method_comparison = (

    adj_model_comparison

    .groupby("Adjusted Experiment")

    .agg(

        Positions=("Position", "count"),

        Mean_Original_Cramers_V=(

            "Original Cramers V", "mean"
        ),

        Mean_Adjusted_Cramers_V=(

            "Adjusted Cramers V", "mean"
        ),

        Mean_Cramers_V_Reduction=(

            "Cramers V Reduction", "mean"
        ),

        Mean_Adjusted_Subsample_ARI=(

            "Adjusted Subsample ARI", "mean"
        ),

        Mean_Adjusted_Silhouette=(

            "Adjusted Silhouette", "mean"
        ),

        Models_Passing_Review=(

            "Review Criteria Met", "sum"
        )
    )

    .reset_index()
)

print("\nORIGINAL VS ADJUSTED CLUSTERING")
print("=" * 70)

display(
    adj_model_comparison.round(4)
)

print("\nAdjustment Method Comparison:")

display(
    adj_method_comparison.round(4)
)


# ------------------------------------------------------------
# Compare supplementary partitions against Experiment A.
# ------------------------------------------------------------

adj_traditional_agreement_records = []

for position in adj_positions:

    traditional_assignments = (

        cl_final_models[position]["A"]["assignments"]

        .set_index("nfl_id")
    )

    for experiment, model_data in (
        adj_final_models[position].items()
    ):

        assignments = (

            model_data["assignments"]

            .set_index("nfl_id")
        )

        traditional_labels = (

            traditional_assignments.loc[

                assignments.index,

                "Cluster"

            ].to_numpy()
        )

        ari = adjusted_rand_score(

            traditional_labels,

            assignments["Cluster"]
        )

        adj_traditional_agreement_records.append({

            "Position": position,

            "Experiment": experiment,

            "Traditional Agreement ARI": ari
        })

adj_traditional_agreement = pd.DataFrame(
    adj_traditional_agreement_records
)

print("\nAgreement with Traditional Clustering:")

display(

    adj_traditional_agreement.pivot(

        index="Position",

        columns="Experiment",

        values="Traditional Agreement ARI"

    ).round(4)
)


# ============================================================
# 6.14.11 - Adjusted Clustering Visualizations
# ============================================================

# ------------------------------------------------------------
# Visualization 1: Draft-year association
# ------------------------------------------------------------

adj_plot_records = []

for _, row in cl_selected_models.iterrows():

    adj_plot_records.append({

        "Position": row["Position"],

        "Experiment": row["Experiment"],

        "Draft-Year Cramers V": (

            row["Draft-Year Cramers V"]
        ),

        "Subsample ARI Mean": (

            row["Subsample ARI Mean"]
        ),

        "Silhouette": row["Silhouette"]
    })

for _, row in adj_selected_models.iterrows():

    adj_plot_records.append({

        "Position": row["Position"],

        "Experiment": row["Experiment"],

        "Draft-Year Cramers V": (

            row["Draft-Year Cramers V"]
        ),

        "Subsample ARI Mean": (

            row["Subsample ARI Mean"]
        ),

        "Silhouette": row["Silhouette"]
    })

adj_plot_data = pd.DataFrame(
    adj_plot_records
)

adj_experiment_order = [

    "A",

    "B",

    "B2",

    "B3",

    "B4",

    "C",

    "C2",

    "C3",

    "C4"
]

plt.figure(figsize=(15, 7))

sns.barplot(

    data=adj_plot_data,

    x="Position",

    y="Draft-Year Cramers V",

    hue="Experiment",

    hue_order=adj_experiment_order
)

plt.axhline(

    ADJ_MAX_CRAMERS_V,

    color="black",

    linestyle="--",

    label="Provisional review threshold"
)

plt.ylim(0, 1.05)

plt.title(
    "Draft-Year Association Before and After Adjustment"
)

plt.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 2: Subsampling stability
# ------------------------------------------------------------

plt.figure(figsize=(15, 7))

sns.barplot(

    data=adj_plot_data,

    x="Position",

    y="Subsample ARI Mean",

    hue="Experiment",

    hue_order=adj_experiment_order
)

plt.axhline(

    ADJ_MIN_SUBSAMPLE_ARI,

    color="black",

    linestyle="--"
)

plt.ylim(-0.1, 1.05)

plt.title(
    "Clustering Stability Before and After Adjustment"
)

plt.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 3: Internal clustering quality
# ------------------------------------------------------------

plt.figure(figsize=(15, 7))

sns.barplot(

    data=adj_plot_data,

    x="Position",

    y="Silhouette",

    hue="Experiment",

    hue_order=adj_experiment_order
)

plt.title(
    "Silhouette Scores Across Original and Adjusted Models"
)

plt.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 4: Stability vs draft-year association
# ------------------------------------------------------------

plt.figure(figsize=(12, 8))

sns.scatterplot(

    data=adj_plot_data,

    x="Draft-Year Cramers V",

    y="Subsample ARI Mean",

    hue="Experiment",

    style="Position",

    s=110
)

plt.axvline(

    ADJ_MAX_CRAMERS_V,

    linestyle="--",

    color="gray"
)

plt.axhline(

    ADJ_MIN_SUBSAMPLE_ARI,

    linestyle="--",

    color="gray"
)

plt.xlim(0, 1.05)

plt.ylim(-0.1, 1.05)

plt.title(
    "Trade-Off Between Draft-Year Association and Stability"
)

plt.legend(

    bbox_to_anchor=(1.02, 1),

    loc="upper left"
)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# Visualization 5: Tracking PCA projections
# ------------------------------------------------------------

adj_projection_records = []

fig, axes = plt.subplots(

    len(adj_positions),

    4,

    figsize=(19, 4 * len(adj_positions)),

    squeeze=False
)

for row_index, position in enumerate(
    adj_positions
):

    for column_index, experiment in enumerate(

        ["B", "B2", "B3", "B4"]
    ):

        ax = axes[
            row_index,
            column_index
        ]

        if experiment == "B":

            matrix = fs_feature_sets[
                position
            ]["B"]["standardized_matrix"]

        else:

            matrix = adj_feature_sets[
                position
            ][experiment]["standardized_matrix"]

        years = adj_metadata.loc[

            matrix.index,

            "draft_year"
        ]

        pca = PCA(
            n_components=2
        )

        coordinates = pca.fit_transform(
            matrix
        )

        projection = pd.DataFrame({

            "nfl_id": matrix.index,

            "Position": position,

            "Experiment": experiment,

            "PC1": coordinates[:, 0],

            "PC2": coordinates[:, 1],

            "Draft Year": (

                years.to_numpy().astype(str)
            )
        })

        adj_projection_records.append(
            projection
        )

        sns.scatterplot(

            data=projection,

            x="PC1",

            y="PC2",

            hue="Draft Year",

            palette="Set1",

            alpha=0.8,

            s=45,

            ax=ax
        )

        ax.set_title(

            f"{position} - {experiment}"
        )

        ax.set_xlabel(

            f"PC1 "

            f"({pca.explained_variance_ratio_[0]:.1%})"
        )

        ax.set_ylabel(

            f"PC2 "

            f"({pca.explained_variance_ratio_[1]:.1%})"
        )

fig.suptitle(

    "Tracking PCA Projections Before and After Adjustment",

    fontsize=17
)

plt.tight_layout()
plt.show()

adj_pca_projections = pd.concat(

    adj_projection_records,

    ignore_index=True
)


# ------------------------------------------------------------
# Visualization 6: Primary adjusted cluster composition
# ------------------------------------------------------------

fig, axes = plt.subplots(

    len(adj_positions),

    4,

    figsize=(19, 4 * len(adj_positions)),

    squeeze=False
)

for row_index, position in enumerate(
    adj_positions
):

    for column_index, experiment in enumerate(

        ["B", "B2", "C", "C2"]
    ):

        ax = axes[
            row_index,
            column_index
        ]

        if experiment in ["B", "C"]:

            model_data = cl_final_models[
                position
            ][experiment]

        else:

            model_data = adj_final_models.get(

                position, {}

            ).get(experiment)

        if model_data is None:

            ax.set_visible(False)

            continue

        assignments = model_data[
            "assignments"
        ].copy()

        assignments["Draft Year"] = (

            assignments["nfl_id"].map(

                adj_metadata["draft_year"]
            )
        )

        composition = pd.crosstab(

            assignments["Cluster"],

            assignments["Draft Year"]
        )

        composition.plot(

            kind="bar",

            stacked=True,

            ax=ax,

            legend=False
        )

        ax.set_title(

            f"{position} - {experiment}"
        )

        ax.set_ylabel("Players")

        ax.tick_params(

            axis="x",

            rotation=0
        )

        if row_index == 0:

            ax.legend(
                title="Draft Year"
            )

fig.suptitle(

    "Cluster Draft-Year Composition: Original vs Mean-Centered",

    fontsize=17
)

plt.tight_layout()
plt.show()


# ============================================================
# 6.14.12 - Final Validation and Results Storage
# ============================================================

adj_validation_records = []

for position in adj_positions:

    expected_ids = list(
        fs_common_players[position]
    )

    for experiment, feature_set in (
        adj_feature_sets[position].items()
    ):

        assert feature_set["player_ids"] == (
            expected_ids
        )

        assert set(

            feature_set["selected_features"]

        ).issubset(

            set(all_athletic_feature_columns)
        )

        for representation, matrix in (
            feature_set["representations"].items()
        ):

            ordering_valid = (

                matrix.index.tolist() ==
                expected_ids
            )

            finite_values = np.isfinite(

                matrix.to_numpy(dtype=float)

            ).all()

            missing_values = int(

                matrix.isna().sum().sum()
            )

            assert ordering_valid

            assert finite_values

            assert missing_values == 0

            assert matrix.shape[1] > 0

            adj_validation_records.append({

                "Position": position,

                "Experiment": experiment,

                "Representation": representation,

                "Players": len(matrix),

                "Dimensions": matrix.shape[1],

                "Missing Values": missing_values,

                "Finite Values": finite_values,

                "Player Ordering Valid": (

                    ordering_valid
                )
            })

        # Confirm traditional measurements were not
        # modified during tracking adjustment.

        if feature_set["combined"]:

            traditional_columns = [

                feature

                for feature in (
                    feature_set["observed_matrix"].columns
                )

                if feature in traditional_feature_columns
            ]

            pd.testing.assert_frame_equal(

                feature_set["observed_matrix"][
                    traditional_columns
                ],

                fs_feature_sets[
                    position
                ]["A"]["selected_matrix"][
                    traditional_columns
                ]
            )

adj_validation_summary = pd.DataFrame(
    adj_validation_records
)

assert not adj_final_assignments.duplicated(

    subset=[

        "nfl_id",

        "combine_position",

        "Experiment"
    ]

).any()

for position, experiments in (
    adj_final_models.items()
):

    for experiment, model_data in (
        experiments.items()
    ):

        assignments = model_data[
            "assignments"
        ]

        assert set(assignments["nfl_id"]) == set(

            fs_common_players[position]
        )

        assert assignments["Cluster"].nunique() == (

            model_data["k"]
        )

        assert model_data["metrics"][
            "Size Requirement Met"
        ]

# Confirm original results were preserved.

pd.testing.assert_frame_equal(

    adj_original_features,

    combined_player_features
)

pd.testing.assert_frame_equal(

    adj_original_assignments,

    cl_final_assignments
)

pd.testing.assert_frame_equal(

    adj_original_selected_models,

    cl_selected_models
)

adj_elapsed_seconds = (

    time.perf_counter() -

    section614_start_time
)

adj_expected_models = (

    len(adj_positions) *

    len(adj_experiment_definitions)
)

adj_actual_models = sum(

    len(experiments)

    for experiments in adj_final_models.values()
)

adj_missing_models = [

    {

        "Position": position,

        "Experiment": experiment
    }

    for position in adj_positions

    for experiment in adj_experiment_definitions

    if experiment not in adj_final_models.get(

        position, {}
    )
]

# Store all supplementary results separately.

section614_results.update({

    "parameters": adj_parameters,

    "experiment_definitions": (

        adj_experiment_definitions
    ),

    "feature_sets": adj_feature_sets,

    "adjustment_summary": (

        adj_adjustment_summary
    ),

    "feature_exclusions": (

        adj_feature_exclusions
    ),

    "preprocessing_summary": (

        adj_preprocessing_summary
    ),

    "pca_summary": adj_pca_summary,

    "feature_effects": adj_feature_effects,

    "effect_summary": adj_effect_summary,

    "classification_summary": (

        adj_classification_summary
    ),

    "classification_folds": (

        adj_classification_folds
    ),

    "classification_comparison": (

        adj_classification_comparison
    ),

    "candidate_summary": (

        adj_candidate_summary
    ),

    "candidate_models": adj_candidate_models,

    "candidate_counts": adj_candidate_counts,

    "shortlist_summary": adj_shortlist_summary,

    "stability_summary": adj_stability_summary,

    "detailed_diagnostics": (

        adj_detailed_diagnostics
    ),

    "model_selection": adj_model_selection,

    "selected_models": adj_selected_models,

    "flagged_models": adj_flagged_models,

    "final_models": adj_final_models,

    "final_assignments": (

        adj_final_assignments
    ),

    "model_comparison": adj_model_comparison,

    "method_comparison": adj_method_comparison,

    "traditional_agreement": (

        adj_traditional_agreement
    ),

    "pca_projections": adj_pca_projections,

    "validation_summary": (

        adj_validation_summary
    ),

    "skipped_configurations": pd.DataFrame(

        adj_skipped_records
    ),

    "missing_models": pd.DataFrame(

        adj_missing_models
    ),

    "elapsed_seconds": adj_elapsed_seconds
})

section6_results[
    "draft_year_adjusted_clustering"
] = section614_results

preprocessing_results[
    "section6_results"
] = section6_results

print("\nSECTION 6.14 FINAL SUMMARY")
print("=" * 70)

print(

    f"Position groups analyzed: "

    f"{len(adj_positions)}"
)

print(

    f"Supplementary feature sets: "

    f"{len(adj_preprocessing_summary)}"
)

print(

    f"Supplementary representations: "

    f"{len(adj_validation_summary)}"
)

print(

    f"Tracking features excluded in B4/C4: "

    f"{len(adj_feature_exclusions)}"
)

print(

    f"K-means configurations evaluated: "

    f"{len(adj_candidate_summary)}"
)

print(

    f"Eligible configurations: "

    f"{adj_candidate_summary['Eligible'].sum()}"
)

print(

    f"Stability evaluations: "

    f"{len(adj_stability_summary)}"
)

print(

    f"Supplementary models selected: "

    f"{adj_actual_models}/{adj_expected_models}"
)

print(

    f"Models passing all review criteria: "

    f"{adj_selected_models['Review Criteria Met'].sum()}"
)

print(

    f"Models requiring further review: "

    f"{len(adj_flagged_models)}"
)

print(

    f"Unique players clustered: "

    f"{adj_final_assignments['nfl_id'].nunique()}"
)

print(

    f"Supplementary player assignments: "

    f"{len(adj_final_assignments)}"
)

print(

    f"Supplementary clusters generated: "

    f"{adj_selected_models['K'].sum()}"
)

print("Original engineered features preserved: True")

print("Original cluster assignments preserved: True")

print("Original model selections preserved: True")

print("Career outcomes excluded from clustering: True")

print("Adjusted representation validation passed: True")

if adj_missing_models:

    print("\nWARNING: Missing supplementary models")

    display(
        pd.DataFrame(adj_missing_models)
    )

print(

    f"\nExecution time: "

    f"{adj_elapsed_seconds:.2f} seconds"
)

print("\nSection 6.14 results stored successfully.")

print("Section 6.14 execution completed.")
