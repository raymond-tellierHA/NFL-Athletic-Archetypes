# ============================================================
# 7.11 - Final Archetype Interpretation and Naming
# ============================================================

# Names are based exclusively on athletic profiles.
# Football implications are exploratory interpretations,
# not verified professional playing roles.

int_archetype_definitions = {

    # --------------------------------------------------------
    # Defensive Backs
    # --------------------------------------------------------

    "DB_A_C0": (
        "Compact Explosive DB",
        "Smaller physical frame with faster sprint times "
        "and greater vertical and broad jump performance.",
        "Athletic profile consistent with speed and "
        "explosive movement demands in coverage."
    ),

    "DB_A_C1": (
        "Long-Frame DB",
        "Greater height, weight, arm length, wingspan "
        "and hand size relative to positional averages.",
        "Physical dimensions may provide greater reach "
        "during coverage and contested-ball situations."
    ),

    "DB_A_C2": (
        "Moderate-Frame, Lower-Burst DB",
        "Generally average physical dimensions with "
        "slower sprint times and lower jump measurements.",
        "Measured profile is less oriented toward "
        "straight-line speed and jumping explosiveness."
    ),

    "DB_B2_C0": (
        "Lower-Acceleration DB",
        "Lower adjusted acceleration measurements, "
        "particularly during box and W drills.",
        "May represent a lower-acceleration movement "
        "profile, although cluster separation is weak."
    ),

    "DB_B2_C1": (
        "Dynamic-Acceleration DB",
        "Higher adjusted acceleration, acceleration "
        "variability and selected deceleration measurements.",
        "May reflect more dynamic movement during "
        "position-specific acceleration and braking tasks."
    ),

    "DB_C2_C0": (
        "Long-Frame, Variable-Movement DB",
        "Greater arm length, wingspan, height and weight, "
        "with higher box-drill acceleration variability.",
        "Combines greater physical reach with differences "
        "in recorded acceleration patterns."
    ),

    "DB_C2_C1": (
        "Compact Speed-Explosive DB",
        "Smaller frame, faster sprint times, greater "
        "jumping explosiveness and higher adjusted "
        "forty-yard dash speed.",
        "Athletic profile consistent with speed-oriented "
        "coverage movement demands."
    ),

    "DB_C2_C2": (
        "Moderate-Frame, Lower-Speed DB",
        "Lower jumping explosiveness, slower sprint "
        "times and lower adjusted sprint speed.",
        "Represents a comparatively lower-speed and "
        "lower-burst measured athletic profile."
    ),

    # --------------------------------------------------------
    # Defensive Linemen
    # --------------------------------------------------------

    "DL_A_C0": (
        "Long-Frame Heavy DL",
        "Greater wingspan, arm length, height and weight "
        "with lower jumping explosiveness.",
        "Physical dimensions may be relevant to "
        "engagement reach and line-of-scrimmage contact."
    ),

    "DL_A_C1": (
        "Compact Heavy DL",
        "Shorter arms, smaller wingspan and shorter "
        "height combined with greater body weight.",
        "Compact and heavier physical profile potentially "
        "relevant to interior line-of-scrimmage play."
    ),

    "DL_A_C2": (
        "Lightweight Explosive DL",
        "Lower body weight with greater broad jump "
        "and vertical jump performance.",
        "Athletic profile consistent with explosive "
        "movement demands during defensive line play."
    ),

    "DL_B2_C0": (
        "Lower-Tempo DL",
        "Lower adjusted speed and acceleration across "
        "body control, pass rush, four-bag agility "
        "and other movement drills.",
        "Represents a lower-tempo measured movement "
        "profile across multiple defensive line tasks."
    ),

    "DL_B2_C1": (
        "High-Tempo DL",
        "Higher adjusted speed and acceleration across "
        "multiple defensive line movement drills.",
        "Movement characteristics may be relevant to "
        "rapid pursuit and pass-rush movement demands."
    ),

    "DL_C2_C0": (
        "Explosive Mobile DL",
        "Lower weight, greater jumping explosiveness "
        "and higher adjusted speed and acceleration "
        "across defensive line drills.",
        "Combines physical explosiveness with "
        "higher-tempo movement characteristics."
    ),

    "DL_C2_C1": (
        "Mass-Oriented DL",
        "Greater body weight, lower jumping explosiveness "
        "and lower adjusted drill speed and acceleration.",
        "Represents a mass-oriented physical profile "
        "rather than a speed-oriented movement profile."
    ),

    # --------------------------------------------------------
    # Offensive Linemen
    # --------------------------------------------------------

    "OL_A_C0": (
        "Large-Frame OL",
        "Greater wingspan, arm length, height, "
        "weight and hand size.",
        "Greater physical dimensions may be relevant "
        "to blocking reach and engagement geometry."
    ),

    "OL_A_C1": (
        "Compact-Frame OL",
        "Shorter wingspan and arm length with "
        "comparatively lower body weight.",
        "Represents a more compact offensive line "
        "physical profile."
    ),

    "OL_B2_C0": (
        "Lower-Tempo OL",
        "Lower adjusted screen-drill speed and "
        "pass-rush-drop speed and acceleration.",
        "Represents comparatively lower movement tempo "
        "during selected blocking-related drills."
    ),

    "OL_B2_C1": (
        "High-Tempo OL",
        "Higher adjusted screen-drill speed and "
        "pass-rush-drop speed and acceleration.",
        "Movement characteristics may be relevant "
        "to blocking tasks requiring rapid movement."
    ),

    "OL_C2_C0": (
        "Long-Frame Heavy OL",
        "Greater arm length, wingspan, hand size, "
        "height and weight with lower vertical jump.",
        "Physical dimensions dominate the profile "
        "and may be relevant to blocking reach."
    ),

    "OL_C2_C1": (
        "Shorter-Reach OL",
        "Shorter arms and smaller wingspan relative "
        "to the positional reference sample.",
        "Represents a shorter-reach physical profile; "
        "no specific blocking specialization is established."
    ),

    # --------------------------------------------------------
    # Tight Ends
    # --------------------------------------------------------

    "TE_A_C0": (
        "Conventional Athletic TE",
        "Generally near-average traditional measurements "
        "without features exceeding the distinguishing "
        "measurement threshold.",
        "Represents the larger, relatively conventional "
        "athletic grouping rather than a specialized role."
    ),

    "TE_A_C1": (
        "Long-Frame Explosive TE",
        "Greater wingspan, hand size, arm length and "
        "jumping explosiveness with faster sprint times.",
        "Combines greater physical reach with explosive "
        "athletic measurements; interpretation is limited "
        "by the small cluster size."
    ),

    "TE_B2_C0": (
        "Lower-Tempo TE",
        "Lower adjusted sprint speed and acceleration "
        "across selected routes, with higher gauntlet "
        "path efficiency.",
        "Represents a comparatively lower-tempo "
        "movement profile during selected drills."
    ),

    "TE_B2_C1": (
        "High-Tempo TE",
        "Higher adjusted sprint speed and acceleration "
        "across multiple route drills, with lower "
        "gauntlet path efficiency.",
        "Represents a higher-tempo movement profile "
        "potentially relevant to route movement demands."
    ),

    "TE_C2_C0": (
        "Lower-Burst TE",
        "Slower traditional sprint times and lower "
        "adjusted sprint acceleration.",
        "Represents a comparatively lower-burst "
        "athletic profile within the tight end sample."
    ),

    "TE_C2_C1": (
        "Explosive Movement TE",
        "Greater jumping explosiveness, faster sprint "
        "times and higher adjusted sprint speed "
        "and acceleration.",
        "Combines explosive traditional measurements "
        "with higher-tempo tracking characteristics."
    ),

    # --------------------------------------------------------
    # Wide Receivers
    # --------------------------------------------------------

    "WR_A_C0": (
        "Large-Frame WR",
        "Greater height, weight and arm length "
        "relative to positional averages.",
        "Physical dimensions may be relevant to "
        "reach and contested receiving situations."
    ),

    "WR_A_C1": (
        "Compact Speed WR",
        "Smaller height, weight, arm length and "
        "hand size with faster forty-yard dash times.",
        "Athletic profile consistent with "
        "speed-oriented receiving movement demands."
    ),

    "WR_B2_C0": (
        "High Route-Acceleration WR",
        "Higher adjusted acceleration during "
        "dagger, curl and selected slant route drills.",
        "May reflect higher acceleration during "
        "position-specific route movement."
    ),

    "WR_B2_C1": (
        "Lower Route-Acceleration WR",
        "Lower adjusted acceleration during "
        "corresponding dagger, curl and slant routes.",
        "Represents comparatively lower acceleration "
        "during selected route drills."
    ),

    "WR_C2_C0": (
        "Large-Frame WR",
        "Greater height, weight and arm length, "
        "with traditional physical dimensions "
        "dominating the cluster profile.",
        "Represents a size-oriented receiving "
        "athletic profile."
    ),

    "WR_C2_C1": (
        "Compact Sprint-Speed WR",
        "Smaller physical dimensions, faster sprint "
        "times and higher adjusted forty-yard dash speed.",
        "Combines a compact physical frame with "
        "higher straight-line speed measurements."
    )
}


# ============================================================
# Validate archetype definition coverage
# ============================================================

assert set(int_archetype_definitions.keys()) == set(
    int_archetype_catalog["Archetype ID"]
)

assert len(int_archetype_definitions) == 33

# Preserve the preliminary catalog.

int_preliminary_catalog = (
    int_archetype_catalog.copy(deep=True)
)

int_final_archetype_catalog = (
    int_preliminary_catalog.copy(deep=True)
)

# Assign reviewed names and descriptions.

int_final_archetype_catalog["Archetype Name"] = (

    int_final_archetype_catalog["Archetype ID"]

    .map(
        lambda x: int_archetype_definitions[x][0]
    )
)

int_final_archetype_catalog["Archetype Description"] = (

    int_final_archetype_catalog["Archetype ID"]

    .map(
        lambda x: int_archetype_definitions[x][1]
    )
)

int_final_archetype_catalog["Football Interpretation"] = (

    int_final_archetype_catalog["Archetype ID"]

    .map(
        lambda x: int_archetype_definitions[x][2]
    )
)

int_final_archetype_catalog["Interpretation Status"] = (

    np.where(

        int_final_archetype_catalog[
            "Review Flag Count"
        ] > 0,

        "Interpreted - Additional Caution",

        "Interpreted"
    )
)

int_final_archetype_catalog["Evidence Status"] = (

    np.where(

        int_final_archetype_catalog[
            "Distinguishing Feature Count"
        ] == 0,

        "No Features Above Distinguishing Threshold",

        "Distinguishing Features Identified"
    )
)

# Record interpretation limitations for each archetype.

def create_interpretation_limitations(row):

    limitations = [

        "Exploratory athletic grouping, not a "
        "verified professional playing role."
    ]

    if row["Experiment"] in ["B2", "C2"]:

        limitations.append(

            "Tracking characteristics describe "
            "draft-class-relative measurements."
        )

    if row["Review Flags"] != "None":

        limitations.append(

            row["Review Flags"] + "."
        )

    if row["Distinguishing Feature Count"] == 0:

        limitations.append(

            "No measurements exceeded the "
            "distinguishing-feature threshold."
        )

    return " ".join(limitations)


int_final_archetype_catalog[
    "Interpretation Limitations"
] = (

    int_final_archetype_catalog.apply(

        create_interpretation_limitations,

        axis=1
    )
)

# Display the finalized archetype catalog.

print("FINAL ARCHETYPE CATALOG")
print("=" * 70)

for position in int_positions:

    print(f"\nPOSITION: {position}")

    display(

        int_final_archetype_catalog[

            int_final_archetype_catalog["Position"]
            == position

        ][

            [

                "Archetype ID",

                "Archetype Name",

                "Players",

                "Percentage",

                "Distinguishing Feature Count",

                "Archetype Description",

                "Representative Players",

                "Review Flags"
            ]

        ].round(4)
    )


# ============================================================
# 7.12 - Final Validation and Results Storage
# ============================================================

# Attach archetype names to player assignments.

int_named_assignments = (

    int_player_profiles.merge(

        int_final_archetype_catalog[

            [

                "Archetype ID",

                "Archetype Name",

                "Interpretation Status",

                "Evidence Status",

                "Interpretation Limitations"
            ]
        ],

        on="Archetype ID",

        how="left",

        validate="many_to_one"
    )
)

# Attach names to representative player records.

int_named_representatives = (

    int_representative_players.merge(

        int_final_archetype_catalog[

            [

                "Archetype ID",

                "Archetype Name"
            ]
        ],

        on="Archetype ID",

        how="left",

        validate="many_to_one"
    )
)

# Confirm all archetypes were interpreted.

assert len(int_final_archetype_catalog) == 33

assert int_final_archetype_catalog[
    "Archetype ID"
].is_unique

assert int_final_archetype_catalog[
    "Archetype Name"
].notna().all()

assert not (

    int_final_archetype_catalog[
        "Archetype Name"
    ] == "Pending Interpretation"

).any()

assert int_named_assignments[
    "Archetype Name"
].notna().all()

assert len(int_named_assignments) == 1437

assert int_named_assignments[
    "nfl_id"
].nunique() == 479

# Confirm assignment counts remain unchanged.

int_assignment_counts = (

    int_named_assignments

    .groupby("Archetype ID")

    .size()

    .sort_index()
)

int_catalog_counts = (

    int_final_archetype_catalog

    .set_index("Archetype ID")["Players"]

    .sort_index()
)

pd.testing.assert_series_equal(

    int_assignment_counts,

    int_catalog_counts,

    check_names=False
)

# Confirm original cluster membership is unchanged.

int_assignment_validation_columns = [

    "nfl_id",

    "Position",

    "Experiment",

    "Cluster",

    "Archetype ID"
]

pd.testing.assert_frame_equal(

    int_player_profiles[
        int_assignment_validation_columns
    ]

    .sort_values(
        int_assignment_validation_columns
    )

    .reset_index(drop=True),

    int_named_assignments[
        int_assignment_validation_columns
    ]

    .sort_values(
        int_assignment_validation_columns
    )

    .reset_index(drop=True)
)

pd.testing.assert_frame_equal(

    int_original_assignments,

    int_primary["assignments"]
)

pd.testing.assert_frame_equal(

    int_original_features,

    combined_player_features
)


# ------------------------------------------------------------
# Final interpretation summary
# ------------------------------------------------------------

int_final_archetype_catalog["Requires Caution"] = (

    int_final_archetype_catalog[
        "Review Flag Count"
    ] > 0
)

int_final_interpretation_summary = (

    int_final_archetype_catalog

    .groupby("Experiment")

    .agg(

        Archetypes=("Archetype ID", "count"),

        Player_Assignments=("Players", "sum"),

        Flagged_Archetypes=("Requires Caution", "sum"),

        Distinguishing_Features=(

            "Distinguishing Feature Count",

            "sum"
        )
    )

    .reset_index()
)

int_final_interpretation_summary[
    "Unflagged_Archetypes"
] = (

    int_final_interpretation_summary["Archetypes"]

    -

    int_final_interpretation_summary[
        "Flagged_Archetypes"
    ]
)

display(int_final_interpretation_summary)


# ------------------------------------------------------------
# Consolidated combined archetype catalog
# ------------------------------------------------------------

int_combined_archetype_catalog = (

    int_final_archetype_catalog[

        int_final_archetype_catalog["Experiment"]
        == "C2"

    ].copy()
)

print("\nPRIMARY COMBINED ARCHETYPES")
print("=" * 70)

display(

    int_combined_archetype_catalog[

        [

            "Position",

            "Archetype ID",

            "Archetype Name",

            "Players",

            "Percentage",

            "Top Characteristics",

            "Subsample ARI",

            "Review Flags"
        ]

    ].round(4)
)


# ------------------------------------------------------------
# Final visualization: Combined archetype sizes
# ------------------------------------------------------------

plot_data = (
    int_combined_archetype_catalog.copy()
)

plot_data["Display Name"] = (

    plot_data["Position"]

    + " | "

    + plot_data["Archetype Name"]
)

plt.figure(figsize=(12, 8))

sns.barplot(

    data=plot_data,

    y="Display Name",

    x="Players",

    hue="Position",

    dodge=False
)

plt.title("Primary Combined Athletic Archetypes")

plt.xlabel("Number of Players")

plt.ylabel("Athletic Archetype")

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# Store finalized Section 7 results
# ------------------------------------------------------------

section7_results.update({

    "preliminary_archetype_catalog": (
        int_preliminary_catalog
    ),

    "archetype_definitions": (
        int_archetype_definitions
    ),

    "archetype_catalog": (
        int_final_archetype_catalog
    ),

    "final_archetype_catalog": (
        int_final_archetype_catalog
    ),

    "combined_archetype_catalog": (
        int_combined_archetype_catalog
    ),

    "named_assignments": (
        int_named_assignments
    ),

    "named_representative_players": (
        int_named_representatives
    ),

    "final_interpretation_summary": (
        int_final_interpretation_summary
    ),

    "interpretation_complete": True,

    "final_validation_passed": True,

    "career_outcomes_used": False
})

preprocessing_results[
    "section7_results"
] = section7_results


# ------------------------------------------------------------
# Final Section 7 summary
# ------------------------------------------------------------

print("\nFINAL SECTION 7 SUMMARY")
print("=" * 70)

print(

    f"Position groups interpreted: "
    f"{len(int_positions)}"
)

print(

    f"Primary models interpreted: "
    f"{len(int_validation_summary)}"
)

print(

    f"Archetypes named and interpreted: "
    f"{len(int_final_archetype_catalog)}"
)

print(

    f"Combined archetypes: "
    f"{len(int_combined_archetype_catalog)}"
)

print(

    f"Unique players: "
    f"{int_named_assignments['nfl_id'].nunique()}"
)

print(

    f"Named player assignments: "
    f"{len(int_named_assignments)}"
)

print(

    f"Archetypes requiring additional caution: "
    f"{int_final_archetype_catalog['Requires Caution'].sum()}"
)

print(

    f"Archetypes without review flags: "
    f"{(~int_final_archetype_catalog['Requires Caution']).sum()}"
)

print("Original clustering assignments preserved: True")

print("Original engineered features preserved: True")

print("Career outcomes excluded: True")

print("Archetype naming complete: True")

print("Final validation passed: True")

print("\nSection 7 completed successfully.")

print("Ready for Section 8: Career Success Analysis.")
