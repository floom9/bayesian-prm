# Bayesian Personalized Reference Models

Code for **Bayesian Personalized Reference Models for Correlated and Repeated Biomarker Measurements** (MIDL 2027). The package reproduces the manuscript's Gaussian simulations and biomedical comparisons from user-supplied inputs.

## Installation and numerical study

Tested with Python 3.12.3 on Linux. Use Python 3.12 and install the pinned dependencies.

```sh
python3.12 -m venv ../prm-venv
. ../prm-venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B simulate.py --out ../prm-simulation-output --jobs 6
```

The numerical study uses simulated measurements only. The five-biomarker allocation study uses seed 20260908 and the Gaussian workflow study uses seed 2026100503, with 200 independent replicates per setting. The verified run took about 70 seconds with six workers. A single worker takes several minutes. The command places the virtual environment and results beside the source folder.

## Biomedical experiments

```sh
python -B run_experiments.py parkinson --input parkinsons_updrs.data --out ../parkinson-output
python -B run_experiments.py nhanes --input nhanes-files --out ../nhanes-output
python -B run_experiments.py ldh --input ldh-long.csv --folds ldh-folds.csv --features BIOMARKER_1 BIOMARKER_2 --out ../ldh-output
```

The **generic long CSV** has one row per acquisition, with columns `participant` (grouping key), `unit` (unique unit key within the dataset, one participant per unit), `visit` (sortable chronological visit key within unit), `order` (within-visit acquisition order), and one numeric column per biomarker. Pass the ordered biomarker names via `--features`. Keep biomarkers in consistent native units across acquisitions. Incomplete vectors are excluded, with their visit metadata retained to identify the originally observed first visit. The pipeline fits scalers on training data only. It evaluates individual acquisitions and per-visit means. Use the same visit and acquisition ordering throughout. It requires sufficient replication and eligible later acquisitions in each validation fold.

The LDH command accepts this generic format. For the manuscript, use the authorized analysis cohort, ordered 12 or 90 biomarker columns, acquisition-day visits, and the original within-day acquisition order. Supply the original outer assignment CSV with columns `participant,fold`, including any nominal fold members without complete acquisitions. The optional `fold` column in the long CSV can supply assignments when all fold members are represented. Without assignments, the generic command uses a seeded, five-fold participant split. LDH data cannot be shared because of participant privacy and ethics restrictions.

Parkinson accepts the original UCI CSV and uses the 16 voice biomarkers in native units, exact recording times as visit keys, and source row order within tied times. NHANES accepts the CDC `adult`, `exam`, and `examse` DAT and SAS layout files anywhere under the input directory. It links the first and repeat MEC exams and uses adult systolic and diastolic measurements in mmHg. It also accepts a prepared CSV with `SEQN,visit,reading_index,age_years,systolic_bp,diastolic_bp,valid_bp_pair`. The two public-data commands reconstruct the manuscript partitions from their inputs.

### Public datasets

- [UCI Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons%2Btelemonitoring)
- [CDC NHANES III Data Files](https://wwwn.cdc.gov/nchs/nhanes/nhanes3/datafiles.aspx)

### Manuscript outputs

| Table | Script and function | Files written to the output directory |
| --- | --- | --- |
| 1 — Biomedical model contrasts | `run_experiments.py`, `evaluate` and `table1` | `table1.csv` per dataset. Use LDH-90 for the LDH rows. |
| 2 — Parkinson baseline allocation | `run_experiments.py`, `build_design` and `table2` | Parkinson `table2.csv` |
| 3 — Biomedical predictive recalibration | `run_experiments.py`, `inner_fit` and `table3` | `table3.csv` per dataset. Use both LDH panels. |
| 4 — Gaussian simulations | `simulate.py`, `allocation_replicate`, `workflow_replicate` and `table4` | `table4a.csv`, `table4b.csv`, `table4c.csv` |

The biomedical command also emits aggregate `summary.csv` across the available baseline sizes, allocations, prediction targets, and eligibility cohorts. Coverage is stored as a proportion. NLPD is per biomarker, in training-standardized coordinates for LDH and Parkinson, and original mmHg coordinates for NHANES. Table 1 uses the dimension-normalized geometric region-volume ratio. Table 4 uses the whole-region geometric ratio. No participant-level outputs are written.
