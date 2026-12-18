# LiverNoduleRadiomics

[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fcancers18244055-blue)](https://doi.org/10.3390/cancers18244055)

Estimates the probability that an indeterminate liver observation (LI-RADS 3 or 4) on gadoxetate-enhanced MRI is
malignant, from MRI radiomics, clinical variables and imaging findings. It ships as a local app and a command line
tool. Everything runs on your computer; no image or patient data leaves it.

The method and its evaluation are described in Yuce et al., *Cancers* 2026, 18(24), 4055,
[doi:10.3390/cancers18244055](https://doi.org/10.3390/cancers18244055) (see "License and citation").

The repository has two packages: `livernoduleclf` (the tool and app, also used by the study for mask transfer, feature
extraction and prediction) and `lnstudy` (the code of the study: cohort, feature selection, model development,
statistics, tables and figures; see "Reproduce the study").

**Research use only. This is not a medical device and must not be used for clinical decisions.**

## Install

### Windows

1. Install [Miniconda](https://www.anaconda.com/download/success) with the default options, unless Anaconda or Miniconda
   is already on the computer.
2. Download this repository (the green **Code** button, then **Download ZIP**) and unzip it, or clone it with git.
3. Double-click **`install_windows.bat`** in the unzipped folder. It sets everything up, which takes several minutes, and
   ends with "Installation finished".
4. Start the app with the **LiverNoduleRadiomics** shortcut on the Desktop, or by double-clicking `start_windows.bat`.

The installer chooses PyTorch with GPU support when the computer has an NVIDIA graphics card. It can be run again at any
time, for example after a graphics card or its driver was added.

### macOS and Linux

Python 3.10 or 3.11 is needed. Run these commands in the folder of the repository:

```bash
conda create -n livernoduleclf python=3.11 -y && conda activate livernoduleclf
pip install torch==2.8.0 torchvision==0.23.0    # Linux with an NVIDIA graphics card: add  --index-url https://download.pytorch.org/whl/cu126
pip install --find-links wheels -c constraints.txt -e .
livernoduleclf check
```

On an Intel Mac, install `torch torchvision` without the versions.

### Graphics card

`livernoduleclf check` lists what is installed and says whether liver segmentation will run on a graphics card. With one,
a case is processed in one to two minutes. Without one, liver segmentation uses a single ensemble member and takes
several minutes per sequence; the app then says so on its first screen and tells you what to do.

### What is installed

`constraints.txt` pins the versions the models were developed with; feature values depend on them. `wheels/` holds
PyRadiomics 3.1.0 built from its official source for Python 3.10 and 3.11 on Windows, macOS and Linux (x86-64), because
PyRadiomics publishes no ready-made package for these Python versions.

Only on a platform that `wheels/` does not cover, PyRadiomics has to be built before the steps above, which needs a C
compiler: `pip install "numpy<2" "setuptools<75" wheel versioneer`, then
`pip install --no-build-isolation "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git@v3.1.0"`.

## Use the app

On Windows, use the **LiverNoduleRadiomics** shortcut. Elsewhere:

```bash
livernoduleclf app
```

A browser tab opens on your own machine. The pictures below follow one example case through the six steps; the numbers
in the text are the markers on each picture. The clinical values in the pictures are illustrative.

### 1. Choose the model and the study

![Choosing the model and the study folder](docs/app-1-model.png)

1. What the prediction is based on. The first choice reads images; the other two need clinical values and imaging
   findings only.
2. The classifier: logistic regression, random forest or XGBoost.
3. The folder of one MRI exam. DICOM files are found in sub-folders too; a folder of NIfTI or NRRD volumes also works.
4. **Scan folder** lists the image volumes in it.

### 2. Confirm the sequences

![Assigning volumes to sequences](docs/app-2-sequences.png)

1. The sequence you will draw the lesion on. Pick the one where it is seen best.
2. One slot for each sequence the model needs, pre-filled from the series names and the acquisition order.
3. Every volume found in the folder. Change a slot with its list, or drag a volume onto it.
4. Liver segmentation starts in the background when you continue.

### 3. Draw the lesion

![Drawing the lesion](docs/app-3-draw.png)

1. Brush, eraser and freehand outline, with the brush size, undo and redo. The keys are listed at the bottom left.
2. The lesion, drawn slice by slice on one sequence. The other sequences scroll with it, and the cross marks the same
   position in each.
3. **Draw here** moves the drawing to another sequence.
4. Volume and slices of the mask.
5. The mask is saved when you continue.

### 4. Review the lesion on every sequence

![Reviewing the transferred contours](docs/app-4-review.png)

1. How the mask of each sequence was obtained, with a warning when a transfer looks unreliable.
2. The liver is segmented with [LiverSegMRI](https://github.com/TaouliLab/LiverSegMRI) and the lesion is moved from
   the sequence it was drawn on to the others. Scroll through it to check the contours.
3. The liver outline can be shown or hidden.
4. If a contour is misplaced, go back and redraw; otherwise continue.

### 5. Enter clinical values and imaging findings

![Entering the inputs](docs/app-5-inputs.png)

1. Only the inputs of the chosen model are asked for. Any field may be left empty.
2. A score such as FIB-4 or MELD 3.0 is computed from its inputs, or you can type the score itself.
3. Imaging findings from the report.
4. **Calculate risk** runs the model.

### 6. Read the result

![The result](docs/app-6-result.png)

1. The predicted probability of malignancy and its risk group.
2. Where the probability lies between the thresholds of the low and the high risk group.
3. How much each input moved the prediction away from the average case; the radiomic features are shown as one bar.
4. Inputs that were left empty and warnings from the lesion transfer.
5. A one-page PDF report, the result files and the masks can be saved to a folder of your choice.

### Models without images

![Inputs of a model without images](docs/app-7-no-images.png)

1. The three image steps are skipped.
2. Enter the values.
3. **Calculate risk** gives the same kind of result page.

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

The repository ships nine models: three sets of inputs, each as a logistic regression, a random forest and an
XGBoost model. You choose the inputs and the classifier in the app, or by name on the command line.

| Inputs | Needs images | Model names |
|---|---|---|
| MRI radiomics (20 features from the pre-contrast, arterial, portal venous and transitional phases), 5 clinical variables and 2 imaging findings | yes | `dynamic_wo_hbp_clinical_semantic_logistic`, `..._forest`, `..._xgboost` |
| 9 clinical variables and 3 imaging findings | no | `clinical_semantic_logistic`, `..._forest`, `..._xgboost` |
| 9 clinical variables | no | `clinical_only_logistic`, `..._forest`, `..._xgboost` |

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

The primary model is the one named in `modeling/protocol_frozen.json`. `final` writes model bundles for the logistic
regression, random forest and XGBoost models.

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

If you use the tool, the models or the code, please cite the article:

> Yuce, M.; Meribout, A.; Pavuluri, S.; Rahi, R.E.; Altinmakas, E.; Lewis, S.; Singal, A.G.; Kanwal, F.; Villanueva, A.;
> Taouli, B. A Multi-Modal Machine Learning Approach Integrating MRI Radiomics Predicts Malignancy in Indeterminate Liver
> Nodules in Cirrhosis: A Single-Center Exploratory Study. *Cancers* **2026**, *18*, 4055.
> https://doi.org/10.3390/cancers18244055

```bibtex
@article{yuce2026livernodule,
  author  = {Yuce, Murat and Meribout, Anis and Pavuluri, Swathi and Rahi, Rayane El and Altinmakas, Emre and
             Lewis, Sara and Singal, Amit G. and Kanwal, Fasiha and Villanueva, Augusto and Taouli, Bachir},
  title   = {A Multi-Modal Machine Learning Approach Integrating {MRI} Radiomics Predicts Malignancy in
             Indeterminate Liver Nodules in Cirrhosis: A Single-Center Exploratory Study},
  journal = {Cancers},
  year    = {2026},
  volume  = {18},
  number  = {24},
  pages   = {4055},
  doi     = {10.3390/cancers18244055}
}
```

The same reference is in `CITATION.cff`, which GitHub shows under "Cite this repository".
