# Can Time-Series Classifiers Tell C- from M-Class Solar Flares?

Source code for the paper **"Can Time-Series Classifiers Tell C- from M-Class Solar Flares? A Benchmark on SWAN-SF"** by Trevor Ngo (Independent Study, CPSC 499, California State University, Fullerton, Fall 2026, advised by Dr. Anli Ji).

## What this project does

Solar flares are classified by strength (B, C, M, X). M-class flares are ten times stronger than C-class flares and are the ones that disrupt radio communication and satellites. Most machine learning work asks *whether* a big flare will happen. This project asks a narrower question:

> Which magnetic features and time-series models best predict whether the next flare from an active region will be C-class or M-class, and do the findings hold across active regions?

We use **SWAN-SF**, a public benchmark where each sample is a 12-hour multivariate time series (24 magnetic-field parameters, one reading every 12 minutes) of one active region on the Sun, labeled with the largest flare in the next 24 hours. We compare six time-series classifiers from the [aeon](https://www.aeon-toolkit.org/) toolkit, one from each family (feature-based, interval, dictionary, convolution, shapelet, distance), using partition-based cross-validation on partitions 1–4 and a final test on partition 5, which was held out until the end.

## Main results (held-out test, partition 5)

| Model | Family | Test TSS | Recall (M) | False alarm rate |
|---|---|---|---|---|
| Catch22 + random forest | Feature-based | **0.47** | 70% | 23% |
| DrCIF | Interval | 0.44 | 65% | 22% |
| MUSE | Dictionary | 0.42 | 63% | 20% |
| MiniRocket | Convolution | 0.35 | 59% | 24% |
| RDST | Shapelet | 0.32 | 55% | 23% |
| k-NN with DTW | Distance | 0.11 | 36% | 25% |

All rows are models trained on the same 2,000-sample training set, except MUSE (1,000 samples). TSS (True Skill Statistic) = recall − false alarm rate; 0 means no skill. The full results, including cross-validation and other metrics, are in `outputs/`.

The most useful information was the overall level of whole-region magnetic measures such as current helicity and free energy, which is why level-sensitive models (Catch22, DrCIF) did best.

## Repository contents

The notebooks follow the four experiments in the paper, in the order they were run.

| Notebook | Paper section | What it does |
|---|---|---|
| `SWAN-SF_ml_baseline.ipynb` | 5.1, Experiment 1 | Flare vs. no flare on partition 1. Shows how a random split leaks near-identical overlapping windows into training and test, and compares it with a split by active region. |
| `AR11261_C_vs_M.ipynb` | 5.2, Experiment 2 | One active region (NOAA AR 11261 / HARP 750). Rebuilds its time series, summarizes windows into features, and ranks features for C vs. M. |
| `AR11261_time_series_models.ipynb` | 5.3, Experiment 3 | Same region, using each SWAN-SF file as a multivariate time series with three aeon classifiers. |
| `SWAN-SF_all_regions_C_vs_M.ipynb` | 5.4–5.5, Experiment 4 | All active regions. Six classifiers, 4-fold partition-based cross-validation, final test on partition 5, and feature importance. |
| `outputs/` | Tables and figures | Result tables (CSV) and figures produced by the notebooks. |
| `requirements.txt` | | Python packages needed. |

## How to run the code

### 1. Get the code

```bash
git clone https://github.com/trevorngo24/solar-flare-c-vs-m.git
cd solar-flare-c-vs-m
```

Or click the green **Code** button on GitHub and choose **Download ZIP**.

### 2. Install Python and the packages

You need Python 3.10 or newer. Then, in a terminal inside the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the SWAN-SF data

The data is not included in this repository because it is several gigabytes.

1. Go to the SWAN-SF dataset on Harvard Dataverse: <https://doi.org/10.7910/DVN/EBCFKM>
2. Download the five files `partition1_instances.tar.gz` through `partition5_instances.tar.gz`.
3. Make a folder called `swan-data` in your home folder and extract each file into it:

```bash
mkdir -p ~/swan-data
tar -xzf partition1_instances.tar.gz -C ~/swan-data
# repeat for partitions 2 to 5
```

When you are done, the folder should look like this:

```
~/swan-data/
├── partition1/
│   ├── FL/   (windows followed by a flare)
│   └── NF/   (windows not followed by a flare)
├── partition2/
...
└── partition5/
```

The notebooks look for the data in `~/swan-data` by default. If you put it somewhere else, set the `SWAN_DATA` environment variable before starting Jupyter:

```bash
export SWAN_DATA=/path/to/your/swan-data
```

### 4. Open and run the notebooks

```bash
jupyter lab
```

This opens Jupyter in your browser. Double-click a notebook in the left panel, then choose **Run > Run All Cells**. Each notebook saves its tables and figures into `outputs/`.

You can also open the notebooks in VS Code with the Jupyter extension.

## Notes

- **Run time and memory.** Experiment 4 is the slowest. MUSE and k-NN with DTW get slow as the training set grows, so they are trained on samples (see Section 4.6 of the paper). MiniRocket trained on all 10,488 training samples needed more than 4 GB of memory.
- **Saved progress.** Experiment 4 saves each model's predictions in `outputs/cv_results/` and `outputs/test_results/`. If a run stops, running the cell again continues where it left off. These folders are not uploaded to GitHub because of their size.
- **Reproducibility.** All random choices use a fixed seed (`SEED = 0`). Results can differ slightly between aeon versions; the paper's experiments used aeon 1.3 and 1.6.

## Data and references

- Angryk, R. A., et al. (2020). Multivariate time series dataset for space weather data analytics. *Scientific Data*, 7, 227. Dataset: <https://doi.org/10.7910/DVN/EBCFKM>
- Middlehurst, M., et al. (2024). aeon: A Python toolkit for learning from time series. *Journal of Machine Learning Research*, 25(289), 1–10.

The full list of references is in the paper.

## Acknowledgments

Thank you to Dr. Anli Ji for her guidance throughout this independent study. This work uses the SWAN-SF dataset, which is built from data from the Helioseismic and Magnetic Imager on NASA's Solar Dynamics Observatory and flare reports from NOAA's GOES satellites.

## Extra checks (Sections 5.2 to 6.2 of the paper)

The `extra_checks/` folder holds six short scripts used to test explanations in the paper and to redraw two figures. Run them after the notebooks (they use `outputs/cache/`, which `SWAN-SF_all_regions_C_vs_M.ipynb` creates, and the AR 11261 files from Experiments 2 and 3).

| Script | What it checks | Saved output |
|---|---|---|
| `level_check.py` | Repeats the Catch22 and MiniRocket cross-validation (2k sample) after removing each file's average, and after z-normalizing each file. Run `python level_check.py`, or one model/fold at a time: `python level_check.py Catch22 1 original` | `outputs/level_check_by_fold.csv`, `outputs/level_check_summary.csv` |
| `ar11261_checks.py` | Experiment 2: training vs. test TSS (overfitting check). Experiment 3: the same models without imbalance treatment, and with each file's average removed. | `outputs/ar11261_checks_output.txt` |
| `minirocket_offset_check.py` | How many MiniRocket features change when a constant is added to a series. | `outputs/minirocket_offset_check_output.txt` |
| `ranking_check.py` | How close the top three models are (Section 5.4): fold-by-fold TSS differences and a 95% interval for each test TSS. Uses only the saved CSVs in `outputs/`, so it runs without the data. | `outputs/ranking_check_output.txt` |
| `minirocket_cv_check.py` | Reruns the MiniRocket cross-validation on all undersampled training files with the installed aeon version, so it matches the aeon version of its final test. Needs `outputs/cache/`. | `outputs/minirocket_cv_check.csv` |
| `redraw_experiment1_figures.py` | Redraws Figures 1 and 2 (Experiment 1) with the label "split by active region" (the notebook calls it the "sunspot split"). Uses only `outputs/ml_baseline_results.csv`. | `outputs/figure1_split_comparison.png`, `outputs/figure2_flagged_by_class.png` |
