# ============================================================
# 6.15 - Final Primary Model Consolidation
# ============================================================

primary_experiments = {
    "A": "Traditional",
    "B2": "Mean-Centered Tracking",
    "C2": "Traditional + Mean-Centered Tracking"
}

primary_models = {}
primary_feature_sets = {}
primary_selection_records = []
primary_assignment_records = []

for position in adj_positions:

    primary_models[position] = {
        "A": cl_final_models[position]["A"],
        "B2": adj_final_models[position]["B2"],
        "C2": adj_final_models[position]["C2"]
    }

    primary_feature_sets[position] = {
        "A": fs_feature_sets[position]["A"],
        "B2": adj_feature_sets[position]["B2"],
        "C2": adj_feature_sets[position]["C2"]
    }

    for experiment, model_data in (
        primary_models[position].items()
    ):

        selection = model_data[
            "selection_record"
        ].copy()

        selection["Position"] = position
        selection["Experiment"] = experiment

        selection["Experiment Name"] = (
            primary_experiments[experiment]
        )

        primary_selection_records.append(
            selection
        )

        assignments = model_data[
            "assignments"
        ].copy()

        assignments["Experiment"] = experiment

        assignments["Experiment Name"] = (
            primary_experiments[experiment]
        )

        primary_assignment_records.append(
            assignments
        )

        # Confirm identical player samples.

        assert set(assignments["nfl_id"]) == set(
            fs_common_players[position]
        )

primary_model_summary = pd.DataFrame(
    primary_selection_records
)

primary_assignments = pd.concat(
    primary_assignment_records,
    ignore_index=True
)

# Validate the consolidated models.

assert len(primary_model_summary) == 15

assert not primary_assignments.duplicated(
    subset=[
        "nfl_id",
        "combine_position",
        "Experiment"
    ]
).any()

assert primary_assignments[
    "nfl_id"
].nunique() == 479

assert len(primary_assignments) == 479 * 3

primary_summary_columns = [
    "Position",
    "Experiment",
    "Experiment Name",
    "Representation",
    "K",
    "Silhouette",
    "Initialization ARI Mean",
    "Subsample ARI Mean",
    "Draft-Year Cramers V"
]

display(
    primary_model_summary[
        primary_summary_columns
    ].round(4)
)

primary_cluster_counts = (
    primary_model_summary
    .groupby("Experiment")
    .agg(
        Models=("Position", "count"),
        Clusters=("K", "sum")
    )
    .reset_index()
)

display(primary_cluster_counts)

# Store the final primary experimental structure.

section615_results = {
    "experiments": primary_experiments,
    "models": primary_models,
    "feature_sets": primary_feature_sets,
    "model_summary": primary_model_summary,
    "assignments": primary_assignments,
    "cluster_counts": primary_cluster_counts,
    "selection_rationale": (
        "Traditional measurements retained as the baseline. "
        "Mean-centered tracking and combined models retained "
        "to reduce systematic draft-year mean differences "
        "while preserving within-year variability."
    )
}

section6_results[
    "primary_clustering"
] = section615_results

preprocessing_results[
    "section6_results"
] = section6_results

print("FINAL PRIMARY CLUSTERING MODELS")
print("=" * 60)

print(
    f"Primary experiments: "
    f"{len(primary_experiments)}"
)

print(
    f"Primary models: "
    f"{len(primary_model_summary)}"
)

print(
    f"Unique players: "
    f"{primary_assignments['nfl_id'].nunique()}"
)

print(
    f"Player assignments: "
    f"{len(primary_assignments)}"
)

print(
    f"Total primary clusters: "
    f"{primary_model_summary['K'].sum()}"
)

print("Primary model validation passed.")
print("Section 6.15 completed.")
