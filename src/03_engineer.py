# Section 3: Feature Engineering
# Convert combine data into meaningful player-level attributes.


# ============================================================
# 3.1 - Identify Traditional Combine Features
# ============================================================

print("TRADITIONAL COMBINE FEATURES")
print("-" * 60)

traditional_feature_categories = {
    "Physical Measurements": [
        "combine_height",
        "combine_weight",
        "hand_size",
        "arm_length",
        "wing_span"
    ],

    "Speed": [
        "ten_yd_split",
        "forty"
    ],

    "Explosiveness": [
        "vertical",
        "broad_jump"
    ],

    "Agility": [
        "three_cone",
        "short_shuttle"
    ],

    "Strength": [
        "bench_reps"
    ]
}

traditional_feature_columns = [
    feature
    for features in traditional_feature_categories.values()
    for feature in features
]

traditional_features = combine_results_clean[
    ["nfl_id", "draft_year", "combine_position"] +
    traditional_feature_columns
].copy()

print(
    "Traditional features:",
    len(traditional_feature_columns)
)

print(
    "Players:",
    len(traditional_features)
)

display(traditional_features.head())


# ============================================================
# 3.2 - Identify Tracking Variables and Measurement Units
# ============================================================

print("\nTRACKING VARIABLE IDENTIFICATION")
print("-" * 60)

tracking_variable_summary = pd.DataFrame([
    {
        "Variable": "x",
        "Description": "Horizontal coordinate",
        "Expected Unit": "Yards"
    },
    {
        "Variable": "y",
        "Description": "Vertical field coordinate",
        "Expected Unit": "Yards"
    },
    {
        "Variable": "s",
        "Description": "Speed",
        "Expected Unit": "Yards/second"
    },
    {
        "Variable": "a",
        "Description": "Recorded acceleration",
        "Expected Unit": "Yards/second squared"
    },
    {
        "Variable": "dis",
        "Description": "Recorded distance variable",
        "Expected Unit": "Yards"
    },
    {
        "Variable": "dir",
        "Description": "Movement direction",
        "Expected Unit": "Degrees"
    },
    {
        "Variable": "time",
        "Description": "Observation timestamp",
        "Expected Unit": "Datetime"
    },
    {
        "Variable": "time_delta",
        "Description": "Observation interval",
        "Expected Unit": "Seconds"
    }
])

display(tracking_variable_summary)

# Spatial and movement units are provisional until
# confirmed against official dataset documentation.

TRACKING_UNITS_VERIFIED = False
TRACKING_INTERVAL = 0.1

print(
    "Expected observation interval:",
    TRACKING_INTERVAL,
    "seconds"
)

print(
    "Tracking units independently verified:",
    TRACKING_UNITS_VERIFIED
)


# ============================================================
# 3.3 - Validate Drill Attempts and Observation Order
# ============================================================

print("\nDRILL ATTEMPT VALIDATION")
print("-" * 60)

tracking_group_columns = [
    "nfl_id",
    "draft_year",
    "event_id",
    "drill_type",
    "drill_name",
    "attempt"
]

tracking_engineered = (
    combine_tracking_clean
    .copy()
    .sort_values(tracking_group_columns + ["time"])
    .reset_index(drop=True)
)

# Recalculate observation intervals using full identifiers

tracking_engineered["time_delta"] = (
    tracking_engineered
    .groupby(tracking_group_columns)["time"]
    .diff()
    .dt.total_seconds()
)

# Flag irregular observation intervals

tracking_engineered["irregular_interval"] = (
    tracking_engineered["time_delta"].notna() &
    ~np.isclose(
        tracking_engineered["time_delta"],
        TRACKING_INTERVAL,
        atol=0.001,
        rtol=0
    )
)

# Summarize drill attempt quality

attempt_quality = (
    tracking_engineered
    .groupby(tracking_group_columns)
    .agg(
        observation_count=("time", "size"),
        first_timestamp=("time", "min"),
        last_timestamp=("time", "max"),
        irregular_intervals=("irregular_interval", "sum")
    )
    .reset_index()
)

attempt_quality["duration"] = (
    attempt_quality["last_timestamp"] -
    attempt_quality["first_timestamp"]
).dt.total_seconds()

# Preliminary minimum observation requirement

MIN_ATTEMPT_OBSERVATIONS = 3

attempt_quality["insufficient_observations"] = (
    attempt_quality["observation_count"] <
    MIN_ATTEMPT_OBSERVATIONS
)

attempt_quality["invalid_duration"] = (
    attempt_quality["duration"] <= 0
)

attempt_quality["irregular_sampling"] = (
    attempt_quality["irregular_intervals"] > 0
)

attempt_quality["potentially_incomplete"] = (
    attempt_quality["insufficient_observations"] |
    attempt_quality["invalid_duration"] |
    attempt_quality["irregular_sampling"]
)

print("Total drill attempts:", len(attempt_quality))

print(
    "Potentially incomplete or invalid attempts:",
    attempt_quality["potentially_incomplete"].sum()
)

print("\nObservations per Drill Attempt:")

display(
    attempt_quality["observation_count"]
    .describe()
    .to_frame()
)

print("\nDrill Duration Statistics:")

display(
    attempt_quality["duration"]
    .describe()
    .to_frame()
)

# Retain attempts passing basic quality checks

valid_attempts = attempt_quality.loc[
    ~attempt_quality["potentially_incomplete"],
    tracking_group_columns
]

tracking_engineered = tracking_engineered.merge(
    valid_attempts,
    on=tracking_group_columns,
    how="inner",
    validate="many_to_one"
)

print(
    "Tracking observations retained:",
    len(tracking_engineered)
)

print(
    "Tracking observations excluded:",
    len(combine_tracking_clean) -
    len(tracking_engineered)
)


# ============================================================
# 3.4 - Analyze Tracking Coverage
# ============================================================

print("\nTRACKING COVERAGE ANALYSIS")
print("-" * 60)

# Attach combine position for coverage analysis

tracking_engineered = tracking_engineered.merge(
    combine_results_clean[
        ["nfl_id", "combine_position"]
    ],
    on="nfl_id",
    how="left",
    validate="many_to_one"
)

# Coverage by player

player_tracking_coverage = (
    tracking_engineered
    .groupby("nfl_id")
    .agg(
        tracking_observations=("time", "size")
    )
    .reset_index()
)

# Coverage by position

position_tracking_coverage = (
    tracking_engineered
    .groupby("combine_position")
    .agg(
        unique_players=("nfl_id", "nunique"),
        tracking_observations=("time", "size")
    )
)

print("Tracking Coverage by Position:")

display(position_tracking_coverage)

# Coverage by draft year

year_tracking_coverage = (
    tracking_engineered
    .groupby("draft_year")
    .agg(
        unique_players=("nfl_id", "nunique"),
        tracking_observations=("time", "size")
    )
)

print("\nTracking Coverage by Draft Year:")

display(year_tracking_coverage)

# Coverage by drill and position

engineered_drill_coverage = (
    tracking_engineered
    .groupby([
        "combine_position",
        "drill_type",
        "drill_name"
    ])
    .agg(
        unique_players=("nfl_id", "nunique"),
        tracking_observations=("time", "size")
    )
    .reset_index()
)

position_player_counts = (
    combine_results_clean["combine_position"]
    .value_counts()
)

engineered_drill_coverage["position_players"] = (
    engineered_drill_coverage["combine_position"]
    .map(position_player_counts)
)

engineered_drill_coverage["coverage_pct"] = (
    engineered_drill_coverage["unique_players"] /
    engineered_drill_coverage["position_players"] *
    100
)

engineered_drill_coverage = (
    engineered_drill_coverage
    .sort_values(
        ["combine_position", "coverage_pct"],
        ascending=[True, False]
    )
)

print("\nHighest Coverage Drills by Position:")

display(
    engineered_drill_coverage
    .groupby("combine_position")
    .head(5)
    .round(2)
)


# ============================================================
# 3.5 - Calculate Observation-Level Movement Features
# ============================================================

print("\nOBSERVATION-LEVEL FEATURE ENGINEERING")
print("-" * 60)

tracking_engineered = (
    tracking_engineered
    .sort_values(tracking_group_columns + ["time"])
    .reset_index(drop=True)
)

tracking_groups = tracking_engineered.groupby(
    tracking_group_columns
)

# Calculate coordinate changes between observations

tracking_engineered["delta_x"] = (
    tracking_groups["x"].diff()
)

tracking_engineered["delta_y"] = (
    tracking_groups["y"].diff()
)

# Calculate distance traveled between observations

tracking_engineered["step_distance"] = np.hypot(
    tracking_engineered["delta_x"],
    tracking_engineered["delta_y"]
)

# Calculate speed changes

tracking_engineered["speed_change"] = (
    tracking_groups["s"].diff()
)

# Calculate signed acceleration from speed changes

tracking_engineered["signed_acceleration"] = (
    tracking_engineered["speed_change"] /
    tracking_engineered["time_delta"]
)

# Calculate positive deceleration magnitude

tracking_engineered["deceleration"] = (
    -tracking_engineered["signed_acceleration"]
).clip(lower=0)

# Calculate circular angular differences

raw_direction_change = (
    tracking_groups["dir"].diff()
)

tracking_engineered["direction_change"] = (
    (raw_direction_change + 180) % 360 - 180
).abs()

# Direction is unreliable at very low movement speeds.
# Apply a preliminary movement threshold.

MIN_MOVEMENT_SPEED = 0.5

previous_speed = tracking_groups["s"].shift(1)

valid_direction_change = (
    (tracking_engineered["s"] >= MIN_MOVEMENT_SPEED) &
    (previous_speed >= MIN_MOVEMENT_SPEED)
)

tracking_engineered["direction_change"] = (
    tracking_engineered["direction_change"]
    .where(valid_direction_change)
)

# Track elapsed time for valid direction changes

tracking_engineered["valid_direction_time"] = (
    tracking_engineered["time_delta"]
    .where(valid_direction_change)
)

# Compare coordinate-derived distance with recorded dis

distance_validation = tracking_engineered[
    ["step_distance", "dis"]
].corr()

print("Coordinate and Recorded Distance Correlation:")

display(distance_validation.round(4))

print("\nEngineered Observation Preview:")

display(
    tracking_engineered[
        [
            "nfl_id",
            "drill_name",
            "time",
            "s",
            "step_distance",
            "speed_change",
            "signed_acceleration",
            "direction_change"
        ]
    ].head(10)
)


# ============================================================
# 3.6 - Engineer Drill Attempt-Level Features
# ============================================================

print("\nDRILL ATTEMPT-LEVEL FEATURE ENGINEERING")
print("-" * 60)

attempt_features = (
    tracking_engineered
    .groupby(tracking_group_columns)
    .agg(

        # Observation count and duration

        observation_count=("time", "size"),

        first_timestamp=("time", "min"),

        last_timestamp=("time", "max"),

        # Speed features

        max_speed=("s", "max"),

        mean_speed=("s", "mean"),

        p95_speed=(
            "s",
            lambda x: x.quantile(0.95)
        ),

        std_speed=("s", "std"),

        # Acceleration features derived from the recorded
        # acceleration variable (a).
        # These measurements do not distinguish between
        # positive and negative acceleration.

        # Maximum deceleration is calculated separately
        # using signed changes in speed over time.

        max_acceleration=("a", "max"),

        mean_acceleration=("a", "mean"),

        std_acceleration=("a", "std"),

        max_deceleration=("deceleration", "max"),

        # Distance features

        total_distance=("step_distance", "sum"),

        start_x=("x", "first"),

        end_x=("x", "last"),

        start_y=("y", "first"),

        end_y=("y", "last"),

        # Direction features

        mean_direction_change=(
            "direction_change",
            "mean"
        ),

        total_direction_change=(
            "direction_change",
            lambda x: x.sum(min_count=1)
        ),

        valid_direction_duration=(
            "valid_direction_time",
            lambda x: x.sum(min_count=1)
        )

    )
    .reset_index()
)

# Calculate elapsed drill duration

attempt_features["drill_duration"] = (
    attempt_features["last_timestamp"] -
    attempt_features["first_timestamp"]
).dt.total_seconds()

# Calculate net displacement

attempt_features["net_displacement"] = np.hypot(
    attempt_features["end_x"] -
    attempt_features["start_x"],

    attempt_features["end_y"] -
    attempt_features["start_y"]
)

# Calculate path efficiency

attempt_features["path_efficiency"] = (
    attempt_features["net_displacement"] /
    attempt_features["total_distance"].replace(0, np.nan)
)

# Calculate angular change per valid moving second

attempt_features["direction_change_rate"] = (
    attempt_features["total_direction_change"] /
    attempt_features["valid_direction_duration"]
    .replace(0, np.nan)
)

# Define candidate engineered features

attempt_feature_columns = [
    "max_speed",
    "mean_speed",
    "p95_speed",
    "std_speed",
    "max_acceleration",
    "mean_acceleration",
    "std_acceleration",
    "total_distance",
    "net_displacement",
    "path_efficiency",
    "mean_direction_change",
    "total_direction_change",
    "direction_change_rate",
    "drill_duration",
    "max_deceleration"
]

# Retain identifiers, quality information, and features

attempt_features = attempt_features[
    tracking_group_columns +
    ["observation_count", "valid_direction_duration"] +
    attempt_feature_columns
]

print(
    "Engineered drill attempts:",
    len(attempt_features)
)

print(
    "Features per drill attempt:",
    len(attempt_feature_columns)
)

display(attempt_features.head())

print("\nAttempt-Level Feature Statistics:")

display(
    attempt_features[attempt_feature_columns]
    .describe()
    .T
    .round(3)
)


# ============================================================
# 3.7 - Aggregate Repeated Drill Attempts
# ============================================================

print("\nPLAYER-DRILL FEATURE AGGREGATION")
print("-" * 60)

player_drill_group_columns = [
    "nfl_id",
    "draft_year",
    "drill_type",
    "drill_name"
]

# Average features across repeated attempts of the same drill.
# Each attempt receives equal weight.

player_drill_features = (
    attempt_features
    .groupby(player_drill_group_columns)[
        attempt_feature_columns
    ]
    .mean()
    .reset_index()
)

# Calculate number of attempts per player and drill

player_drill_attempt_counts = (
    attempt_features
    .groupby(player_drill_group_columns)
    .size()
    .reset_index(name="attempt_count")
)

player_drill_features = player_drill_features.merge(
    player_drill_attempt_counts,
    on=player_drill_group_columns,
    how="left",
    validate="one_to_one"
)

print(
    "Player-drill records:",
    len(player_drill_features)
)

print(
    "Unique players:",
    player_drill_features["nfl_id"].nunique()
)

print(
    "Unique drill categories:",
    len(
        player_drill_features[
            ["drill_type", "drill_name"]
        ].drop_duplicates()
    )
)

display(player_drill_features.head())

print("\nRepeated Attempt Statistics:")

display(
    player_drill_features["attempt_count"]
    .describe()
    .to_frame()
)


# ============================================================
# 3.8 - Reshape Drill Features into Player-Level Features
# ============================================================

print("\nPLAYER-LEVEL TRACKING FEATURES")
print("-" * 60)

# Create one row per player and draft year.
# Preserve drill type and drill name in feature identifiers.

player_tracking_features = (
    player_drill_features
    .pivot(
        index=["nfl_id", "draft_year"],
        columns=["drill_type", "drill_name"],
        values=attempt_feature_columns
    )
)

# Flatten hierarchical column names

player_tracking_features.columns = [
    f"tracking__{drill_type}__{drill_name}__{feature}"
    for feature, drill_type, drill_name
    in player_tracking_features.columns
]

player_tracking_features = (
    player_tracking_features.reset_index()
)

# Identify tracking-derived feature columns

tracking_feature_columns = [
    column
    for column in player_tracking_features.columns
    if column.startswith("tracking__")
]

print(
    "Players with engineered tracking features:",
    len(player_tracking_features)
)

print(
    "Total candidate tracking features:",
    len(tracking_feature_columns)
)

print("\nExample Tracking Feature Names:")

for column in tracking_feature_columns[:10]:
    print(column)

display(
    player_tracking_features.iloc[:5, :10]
)

# Missing tracking features are preserved.
# They may indicate that a player did not perform a drill
# or that a feature could not be calculated.


# ============================================================
# 3.9 - Merge Traditional, Tracking, and Player Features
# ============================================================

print("\nPLAYER FEATURE DATASET MERGING")
print("-" * 60)

player_merge_keys = [
    "nfl_id",
    "draft_year"
]

# Identify unmatched players before merging

traditional_player_keys = set(
    traditional_features[player_merge_keys]
    .itertuples(index=False, name=None)
)

tracking_player_keys = set(
    player_tracking_features[player_merge_keys]
    .itertuples(index=False, name=None)
)

print(
    "Players without engineered tracking features:",
    len(traditional_player_keys - tracking_player_keys)
)

print(
    "Tracking players without traditional records:",
    len(tracking_player_keys - traditional_player_keys)
)

# Merge traditional and tracking features

combined_player_features = traditional_features.merge(
    player_tracking_features,
    on=player_merge_keys,
    how="left",
    validate="one_to_one"
)

# Attach descriptive player metadata.
# Do not include career outcomes or draft selection results
# in the athletic feature dataset.

player_metadata_columns = [
    "nfl_id",
    "draft_year",
    "display_name",
    "nfl_position",
    "birth_date",
    "college_name",
    "college_conference"
]

combined_player_features = combined_player_features.merge(
    players_clean[player_metadata_columns],
    on=player_merge_keys,
    how="left",
    validate="one_to_one"
)

# Reorder columns for easier inspection

metadata_columns = [
    "nfl_id",
    "display_name",
    "draft_year",
    "combine_position",
    "nfl_position",
    "birth_date",
    "college_name",
    "college_conference"
]

combined_player_features = combined_player_features[
    metadata_columns +
    traditional_feature_columns +
    tracking_feature_columns
]

print(
    "Players before merging:",
    len(traditional_features)
)

print(
    "Players after merging:",
    len(combined_player_features)
)

print(
    "Total dataset columns:",
    combined_player_features.shape[1]
)

display(
    combined_player_features[
        metadata_columns +
        traditional_feature_columns
    ].head()
)


# ============================================================
# 3.10 - Validate and Summarize Engineered Features
# ============================================================

print("\nFEATURE ENGINEERING VALIDATION")
print("-" * 60)

# Validate player-level cardinality

assert len(combined_player_features) == len(
    traditional_features
), "Player count changed during merging."

assert not combined_player_features.duplicated(
    subset=player_merge_keys
).any(), "Duplicate player-year records detected."

assert combined_player_features["nfl_id"].is_unique, (
    "Duplicate player identifiers detected."
)

assert combined_player_features.columns.is_unique, (
    "Duplicate feature names detected."
)

assert traditional_player_keys == tracking_player_keys, (
    "Traditional and tracking player coverage differs."
)

# Validate attempt-level feature ranges

assert (
    attempt_features["drill_duration"] > 0
).all(), "Invalid drill duration detected."

assert (
    attempt_features["total_distance"] >= 0
).all(), "Negative travel distance detected."

assert (
    attempt_features["path_efficiency"]
    .dropna()
    .between(0, 1 + 1e-9)
    .all()
), "Invalid path efficiency detected."

assert (
    attempt_features["mean_direction_change"]
    .dropna()
    .between(0, 180)
    .all()
), "Invalid angular difference detected."

# Check engineered features for infinite values

all_athletic_feature_columns = (
    traditional_feature_columns +
    tracking_feature_columns
)

infinite_feature_values = np.isinf(
    combined_player_features[
        all_athletic_feature_columns
    ].to_numpy(dtype=float)
).sum()

assert infinite_feature_values == 0, (
    "Infinite feature values detected."
)

print("All feature engineering validation checks passed.")

# Generate feature engineering summary

feature_engineering_summary = pd.DataFrame([
    {
        "Dataset": "Traditional Combine Features",
        "Rows": len(traditional_features),
        "Columns": traditional_features.shape[1]
    },
    {
        "Dataset": "Engineered Tracking Observations",
        "Rows": len(tracking_engineered),
        "Columns": tracking_engineered.shape[1]
    },
    {
        "Dataset": "Drill Attempt Features",
        "Rows": len(attempt_features),
        "Columns": attempt_features.shape[1]
    },
    {
        "Dataset": "Player-Drill Features",
        "Rows": len(player_drill_features),
        "Columns": player_drill_features.shape[1]
    },
    {
        "Dataset": "Player Tracking Features",
        "Rows": len(player_tracking_features),
        "Columns": player_tracking_features.shape[1]
    },
    {
        "Dataset": "Combined Player Features",
        "Rows": len(combined_player_features),
        "Columns": combined_player_features.shape[1]
    }
])

print("\nFeature Engineering Summary:")

display(feature_engineering_summary)

# Summarize candidate feature counts

feature_count_summary = pd.DataFrame({
    "Feature Category": [
        "Traditional Combine",
        "Tracking-Derived",
        "Total Athletic Features"
    ],

    "Feature Count": [
        len(traditional_feature_columns),
        len(tracking_feature_columns),
        len(all_athletic_feature_columns)
    ]
})

display(feature_count_summary)

# Calculate tracking feature availability by position

tracking_feature_availability = (
    combined_player_features
    .groupby("combine_position")[
        tracking_feature_columns
    ]
    .agg(lambda x: x.notna().mean() * 100)
)

# Preliminary coverage thresholds for inspection only

COVERAGE_THRESHOLDS = [50, 70, 80, 90, 100]

coverage_threshold_summary = pd.DataFrame({
    f"{threshold}% Coverage": (
        tracking_feature_availability >= threshold
    ).sum(axis=1)

    for threshold in COVERAGE_THRESHOLDS
})

print("\nAvailable Tracking Features by Coverage Threshold:")

display(coverage_threshold_summary)

# Generate tracking feature catalog

tracking_feature_catalog = pd.DataFrame(
    [
        column.split("__", 3)[1:]
        for column in tracking_feature_columns
    ],

    columns=[
        "drill_type",
        "drill_name",
        "feature"
    ]
)

tracking_feature_catalog.insert(
    0,
    "column_name",
    tracking_feature_columns
)

# Store engineered datasets and summaries

preprocessing_results["tracking_variable_summary"] = (
    tracking_variable_summary
)

preprocessing_results["attempt_quality"] = (
    attempt_quality
)

preprocessing_results["engineered_drill_coverage"] = (
    engineered_drill_coverage
)

preprocessing_results["attempt_features"] = (
    attempt_features
)

preprocessing_results["player_drill_features"] = (
    player_drill_features
)

preprocessing_results["player_tracking_features"] = (
    player_tracking_features
)

preprocessing_results["combined_player_features"] = (
    combined_player_features
)

preprocessing_results["feature_engineering_summary"] = (
    feature_engineering_summary
)

preprocessing_results["tracking_feature_availability"] = (
    tracking_feature_availability
)

preprocessing_results["coverage_threshold_summary"] = (
    coverage_threshold_summary
)

preprocessing_results["tracking_feature_catalog"] = (
    tracking_feature_catalog
)

preprocessing_results["tracking_units_verified"] = (
    TRACKING_UNITS_VERIFIED
)

# Additional feature completeness validation

assert len(attempt_features) == len(valid_attempts), (
    "Drill attempts lost during feature engineering."
)

assert player_drill_features["attempt_count"].sum() == len(
    attempt_features
), "Attempt counts do not match original drill attempts."

assert len(tracking_engineered) == attempt_features[
    "observation_count"
].sum(), "Tracking observations lost during aggregation."

missing_attempt_features = (
    attempt_features[attempt_feature_columns]
    .isna()
    .sum()
)

print("\nMissing Attempt-Level Features:")

display(
    missing_attempt_features.to_frame("Missing Values")
)

print(
    "Total missing attempt-level feature values:",
    missing_attempt_features.sum()
)

print("Additional aggregation validation checks passed.")

# ============================================================
# 3.11 - Save feature definitions
# ============================================================

preprocessing_results["traditional_feature_columns"] = (
    traditional_feature_columns
)

preprocessing_results["attempt_feature_columns"] = (
    attempt_feature_columns
)

preprocessing_results["tracking_feature_columns"] = (
    tracking_feature_columns
)

preprocessing_results["all_athletic_feature_columns"] = (
    all_athletic_feature_columns
)

preprocessing_results["feature_engineering_parameters"] = {
    "tracking_interval": TRACKING_INTERVAL,
    "minimum_attempt_observations": MIN_ATTEMPT_OBSERVATIONS,
    "minimum_movement_speed": MIN_MOVEMENT_SPEED,
    "distance_method": "coordinate_euclidean",
    "attempt_aggregation": "mean",
    "coverage_thresholds": COVERAGE_THRESHOLDS,
    "tracking_units_verified": TRACKING_UNITS_VERIFIED
}

print("\nEngineered features stored successfully.")
print("Section 3 completed successfully.")
