# NFL Athletic Archetypes

**CSC461 — Machine Learning Final Project**

## Project overview

This project investigates whether unsupervised machine learning can identify athletic archetypes among NFL Combine participants and whether these archetypes are associated with professional career success. Traditional combine measurements are compared with movement features engineered from combine tracking data.

## Research questions

1. Can unsupervised machine learning identify meaningful athletic archetypes within NFL position groups?
2. How does incorporating combine tracking data affect the quality, stability, and characteristics of identified athletic archetypes?
3. Are certain athletic archetypes associated with greater NFL career success, and does incorporating tracking data provide additional career-related insight?

## Data

The analysis uses four NFL datasets covering combine participants from the 2023–2025 draft classes. The original sample contains 510 players across defensive backs (DB), defensive linemen (DL), offensive linemen (OL), tight ends (TE), and wide receivers (WR). The matched analytical sample contains 479 players.

See [dataset instructions](data/README.md) for the required input files. Raw datasets are not included.

## Methodology

- Clean and integrate traditional combine measurements, tracking observations, player metadata, and career outcomes.
- Aggregate tracking observations into drill-level and player-level athletic features.
- Select features using coverage and redundancy criteria, impute missing values, standardize features, and evaluate principal component analysis (PCA) representations.
- Fit position-specific K-means models and compare clustering quality and stability, including hierarchical clustering as a competing method.
- Diagnose draft-year confounding and evaluate within-year tracking adjustments.
- Interpret clusters using athletic feature profiles without using career outcomes to define archetypes.
- Evaluate career associations using draft-year-adjusted regression, rank-based tests, effect sizes, bootstrap intervals, and false discovery rate correction.

### Primary experiments

| Experiment | Feature set |
|---|---|
| A | Traditional combine measurements |
| B2 | Within-draft-year mean-centered tracking features |
| C2 | Traditional measurements and mean-centered tracking features |

## Key findings

The analysis identified 33 candidate athletic archetypes across 15 primary clustering models.

| Metric (mean across positions) | A | B2 | C2 |
|---|---:|---:|---:|
| Silhouette score | 0.2709 | 0.0912 | 0.1392 |
| Subsample adjusted Rand index | 0.7774 | 0.7153 | 0.7905 |
| Incremental adjusted R² for position snaps | 0.0119 | 0.0141 | 0.0097 |

Traditional measurements produced stronger average cluster separation. Combined features produced slightly higher average subsample stability. Raw tracking clusters exhibited substantial draft-year association (mean bias-corrected Cramér's V of 0.9333), which was substantially reduced through mean-centering.

Career-related findings varied by position. No primary career regression was statistically significant after false discovery rate correction. Wide receiver tracking archetypes showed promising exploratory differences in career utilization, but these findings do not establish predictive performance or causation.


## Repository structure

```text
NFL-Athletic-Archetypes/
├── CSC461_Final_Submission.ipynb
├── src/
├── data/
│   └── README.md
├── results/
│   ├── figures/
│   ├── tables/
│   └── documentation/
├── requirements.txt
├── .gitignore
└── README.md
```

The submission notebook executes the supporting scripts in order
within a shared namespace and displays selected analytical results.

The `src/` directory contains the complete analytical implementation.

The `results/` directory contains selected research figures,
aggregate statistical tables, model parameters, software environment
information, and final validation results.

Generated outputs from subsequent executions are written locally
to `outputs/`.


## Reproducing the analysis

1. Download or clone this repository and open its root folder in VS Code or another Jupyter-compatible environment.
2. Obtain the four authorized datasets and place them in `data/` using the filenames specified in the dataset instructions.
3. In a Python environment, install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Open `CSC461_Final_Submission.ipynb` and select the Python environment containing the installed dependencies.
5. Restart the kernel and run all cells in order.

The full pipeline executes even though intermediate displays are suppressed. The submitted notebook includes saved results and selected static figures from the finalized analysis. The author successfully executed and validated the submission notebook locally.

## Limitations

The sample is limited to three draft classes and five position groups. Tracking measurements exhibit draft-year differences, and measurement units and career observation windows have not been independently verified. Career snaps measure utilization rather than overall player performance. Some archetypes have weak separation or stability. Career analyses are exploratory, in-sample associations and should not be interpreted as causal or predictive findings.

## AI use statement

Generative AI was used throughout the project, mainly for methodological development, debugging, statistical summary, and some code generation. Also used to improve organization, readability, and reproducibility for submission.

### Data Attribution and Usage

The data used in this project was provided by the National Football League through the [2027 NFL Big Data Bowl](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) on Kaggle.

This project was developed for academic and noncommercial research purposes. The original competition datasets are not distributed through this repository. Users wishing to reproduce the analysis must obtain the datasets directly from Kaggle and comply with the applicable competition rules and licensing requirements.

The research findings, visualizations, and engineered athletic archetypes represent original analyses of the competition data. This project is not affiliated with or endorsed by the NFL.
