# LiverNoduleRadiomics

Estimates the probability that an indeterminate liver observation (LI-RADS 3 or 4) on gadoxetate-enhanced MRI is
malignant, from MRI radiomics, clinical variables and imaging findings. It ships as a local app and a command line
tool. Everything runs on your computer; no image or patient data leaves it.

The repository has two packages: `livernoduleclf` (the tool and app, also used by the study for mask transfer, feature
extraction and prediction) and `lnstudy` (the code of the study: cohort, feature selection, model development,
statistics, tables and figures; see "Reproduce the study").

**Research use only. This is not a medical device and must not be used for clinical decisions.**

## Install

Python 3.10 or 3.11 and a C compiler are needed (PyRadiomics has no ready-made build for these Python versions).

```bash
conda create -n livernoduleclf python=3.11 -y && conda activate livernoduleclf
pip install "numpy<2" "setuptools<75" wheel cython versioneer
pip install --no-build-isolation "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git@v3.1.0"
pip install torch            # choose the build for your system at https://pytorch.org
pip install -c constraints.txt -e .
```

`constraints.txt` pins the versions the models were developed with; feature values depend on them.
A GPU is optional. Without one, liver segmentation uses a single ensemble member and takes several minutes per sequence.

## Use the app

```bash
livernoduleclf app
```

A browser tab opens on your own machine. The steps are:

1. **Case**: choose a model and a study folder. DICOM files are found recursively; a folder of NIfTI or NRRD volumes also works.
2. **Sequences**: confirm which series is which sequence. A suggestion is filled in from the series descriptions and timing.
3. **Segment**: draw the lesion in 3D on one sequence (brush, eraser, freehand; adjustable overlay opacity).
4. **Process**: the liver is segmented with [LiverSegMRI](https://github.com/TaouliLab/LiverSegMRI), the lesion is
   transferred to the other sequences, and you review the transferred contours and any warnings.
5. **Inputs**: enter clinical values and imaging findings. Any field may be left empty.
6. **Result**: predicted probability on a green-to-red bar, a waterfall of what moved the prediction, and a saved report.

Useful options: `--models-dir DIR`, `--work-dir DIR`, `--device cuda|cpu`, `--threads N`, `--port N`, `--no-browser`.
On a shared machine the app listens on 127.0.0.1 only and the address contains a private token.

## Use the command line

```bash
livernoduleclf models                                   # list available models and what they need
livernoduleclf predict --bundle NAME --clinical values.json \
    --image pre=PATH --image aphe=PATH --image pvp=PATH --image tp=PATH \
    --source aphe --mask lesion.nii.gz --out results/
```

Each `PATH` is a volume file or a DICOM series folder. `--source` names the sequence the lesion mask was drawn on.
`values.json` holds the clinical and imaging-finding values by name, for example
`{"age": 64, "lirads": "LR-4", "ast": 51, "alt": 38, "platelets": 96}`; omit what you do not have.
Models that use no images need only `--bundle` and `--clinical`.

## What it does

1. Volumes are converted to a common orientation; DICOM is converted with dcm2niix.
2. The liver is segmented on every required sequence.
3. The two liver surfaces are aligned rigidly, then locally around the lesion, and the lesion mask is moved as a rigid
   body onto each sequence. Each transfer is checked (position inside the liver, volume, depth, agreement of the
   forward and backward alignment) and warnings are shown.
4. Images are bias-corrected (N4) and radiomic features are extracted with PyRadiomics 3.1.0 using
   `livernoduleclf/radiomics_params.yaml`.
5. The model returns a probability. Contributions of each input are exact SHAP values of the model.

A model is a folder under `models/` with a `manifest.json` (inputs, preprocessing parameters, thresholds) and
`model.json` (the trees of a random forest or an XGBoost model; logistic regression needs none). Models contain
parameters only, no patient data.

The repository ships one model, `dynamic_wo_hbp_clinical_semantic_logistic`: a logistic regression on the 27 inputs
of the primary model of the study (20 radiomic features from the pre-contrast, arterial, portal venous and
transitional phases, and 7 clinical variables and imaging findings). The primary model of the study uses TabPFN on
the same inputs. A fitted TabPFN model holds the lesions it was fitted on, so it cannot be shared as parameters; the
logistic regression had the highest cross-validated AUC of the classifiers that can. The study code refits either
one from the data (see below).

## Reproduce the study

```bash
pip install -c constraints.txt -e ".[study]"
lnstudy <step> --config <experiment>/config.yaml
```

Copy `configs/template.yaml` to `<experiment>/config.yaml` and set the paths. Every output goes under the experiment
folder; image folders are only read. Run the steps in this order:

| Step | What it does | Main outputs |
|---|---|---|
| `cohort` | Lesion table, reference standard, study IDs, development/test split | `cohort/` |
| `register` | Transfers each lesion mask to the sequences it was not drawn on; measures accuracy where the reader drew both | `masks/`, `registration/qc.parquet` |
| `register-report` | Accuracy tables against reader-drawn masks; contact sheets of transfers to review | `results/tables/registration_*.csv` |
| `extract` | 3D radiomics from drawn and transferred masks (`livernoduleclf/radiomics_params.yaml`) | `features/radiomics.parquet` |
| `select` | TabPFN-guided feature selection in five folds of the development set, with a three-of-five vote (see below) | `modeling/selection/` |
| `nested-cv` | Repeated nested 5-fold cross-validation (patients kept together) of every feature set with five classifiers on the development set; imputation, scaling and tuning inside each training fold | `modeling/nested_cv/` |
| `freeze` | Applies the primary-model rule to the development results and writes the protocol. This unlocks the test set and is done once | `modeling/protocol_frozen.json` |
| `final` | Tunes and refits every model on the whole development set, scores the test lesions once, writes model bundles for the feature sets of the primary model and its comparators | `modeling/final/`, `bundles/` |
| `report` | Performance of every model in both sets; comparisons, calibration, thresholds, decision curves, reclassification, subgroups and SHAP values of the primary model; cohort and association tables; figures | `results/tables/`, `results/figures/` |
| `second-reader` | Optional. Radiomics from a second reader's masks (`second_reader_masks` in the config) and their overlap with the first reader's | `second_reader/` |
| `second-reader-report` | Agreement between the readers: Dice of the masks, ICC of the radiomic features, the primary model scored with each reader's masks | `results/tables/second_reader_*.csv`, `results/figures/second_reader.*` |

The feature list of each model is fixed in `lnstudy/feature_sets.json`. `lnstudy/selection.py` holds the selection
procedure of the Supplementary Methods. The development lesions are divided into five folds with the lesions of a
patient in one fold, and the selection runs on the training lesions of each fold: low-variance and redundant
features are dropped, the 200 with the highest single-feature AUC stay when more are left, cross-validated TabPFN chooses the number of features, and
sequential forward selection with TabPFN picks them. A feature is kept when it was selected in at least three of the
five folds, and a model that extends another one keeps that model's features. `select` runs the procedure and writes
its lists to `modeling/selection/`; every later step uses the packaged lists. Forward selection over 200 candidates
takes many GPU hours per model. Because every development lesion takes part in the selection, the cross-validated
results of the models built on the lists are optimistic.

The primary model is the one named in `modeling/protocol_frozen.json`. Bundles are written for the logistic
regression, random forest and XGBoost models; a fitted TabPFN or k-nearest-neighbour model holds training rows and
is not exported.

Rules built into the study code:

- **Test set.** Test-set outcomes are released only for cohort description, or once `modeling/protocol_frozen.json`
  exists. Every access is written to `logs/test_access.log`.
- **Identifiers.** Lesions, exams and patients are referred to by study ID (`E012-L1`, `E012`, `P034`). Files that
  hold identifiers are written to `<experiment>/private/` only.
- **Shared machines.** Batch steps use at most `workers` threads in total (config) and pin the thread count of ITK
  and the numerical libraries. GPUs are hidden from every step except TabPFN, which takes the one with most free memory.

## Tests

```bash
pip install -e ".[test]" && playwright install chromium
pytest tests
```

## License and citation

The code and the model are licensed under CC BY-NC 4.0 (see `LICENSE`): free to use and adapt for non-commercial
purposes with attribution. LiverSegMRI, PyRadiomics, TabPFN and the other dependencies have their own licenses.

The associated article is under review. Its reference will be added here once it is published.
