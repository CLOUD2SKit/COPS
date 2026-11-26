![COPS logo](cops/cops_logo.png)

# COPS: Cloud Optical Array Probe (OAP) Processing Software

**COPS** is a Python-based <u>**C**</u>loud <u>**O**</u>ptical array probe <u>**P**</u>rocessing <u>**S**</u>oftware (COPS), which is developed initially following the processing steps in the MATLAB version of [**UIOOPS**](https://github.com/joefinlon/UIOPS), but most functions have been updated or rewritten.
It is developed to process the Optical Array Probe datasets.

## Current Developers & Contributors

- **Yongjie Huang** (huangynj@gmail.com; Yongjie.Huang@ou.edu)

<span style="color: blue;">***If you want to contribute to this software, feel free to Fork and Pull Request.***</span>
Please see [CONTRIBUTING.md](CONTRIBUTING.md) for more detailed guidelines.

## Project Status

COPS is actively maintained and under ongoing development.

## Supported probes

COPS reads data from these optical array probes (OAPs):

- 2DC (Two Dimension Cloud particle imaging probe)
- 2DP (Two Dimension Precipitation particle imaging probe)
- 2DS (both 2D-S (Type 32) and Fast 2D-S (Type 48) format, 2D-Stereo, SPEC Inc.)
- CIP (Cloud Imaging Probe, DMT), including grayscale CIP
- PIP (Precipitation Imaging Probe, DMT)
- HVPS (High Volume Precipitation Spectrometer, SPEC Inc.), including HVPS-4

## Installation

It is recommended to use [`mamba`](https://github.com/mamba-org/mamba) or [`conda`](https://conda.io/) to install this package.

Clone the repository, then choose the base or ML environment below. Run these
commands from the repository root. `conda` can be used in place of `mamba`.

```sh
git clone https://github.com/CLOUD2SKit/COPS.git
cd COPS
```

For base processing and the GUI:

```sh
mamba env create -f environment.yml
mamba activate cops
python -m pip install -e '.[gui]'
```

For ML sizing and classification, including the GUI:

```sh
mamba env create -f environment-ml.yml
mamba activate cops-ml
```

The ML environment installs the local checkout with its `ml` and `gui` extras.
It uses Python 3.12 and **scikit-learn 1.8.0**, matching the fitted RF/HGB
models. COPS checks the version required by each model bundle before loading
tree models. The ML dependencies also include `joblib>=1.3` and
`threadpoolctl>=3.2`; NumPy and SciPy requirements are resolved by the installer.

In an existing Python 3.11 or newer environment, install the ML extra directly:

```sh
python -m pip install -e '.[ml]'
```

Use `'.[all]'` to install the GUI, development tools, and ML dependencies together;
this extra also requires Python 3.11 or newer. Base processing can be installed
with `python -m pip install -e .`. ML processing is optional; see
[Optional ML sizing and classification](#optional-ml-sizing-and-classification).

## Optional ML sizing and classification

COPS has two optional ML products. Each uses kNN, RF or HGB models, with
separate models for entire-in and center-in edge particles. Both are disabled
by default and configured independently in the probe configuration, and both
need the ML environment above and a trusted local model bundle. Fitted bundles
are not included in this repository or installed with the package.

- **ML sizing** (`[ml_sizing]`) corrects the COPS diameter `D_s` and writes
  `D_s_knn`, `D_s_rf` or `D_s_hgb`. With `diameter_choice` 8-11, the selected
  ML diameter drives the bulk products and size distributions. See
  [ML sizing](cops/ml/sizing/README.md).
- **ML classification** (`[ml_classification]`) stores synthetic
  source-category scores (drops, columns, ice) and a derived liquid/ice phase.
  The ML phase is used for bulk products only when `phase_method` is `ml_knn`,
  `ml_rf` or `ml_hgb`. See
  [configuration, bundle export and limitations](cops/ml/classification/README.md).

### Model bundles

The fitted v1 bundles, trained on the synthetic Jeju workshop data (see
[Synthetic data](#synthetic-data)), are archived on Zenodo:
**DOI: [10.5281/zenodo.24547769](https://doi.org/10.5281/zenodo.24547769)**. Each archive
unzips to one bundle directory; set that directory as `ml_bundle_path` in the
sizing or classification section of the probe configuration. The sizing bundle
also serves entire-in-only sizing with `ml_population_mode = entire_only`.

| Archive                                                           | Product                          | SHA-256                                                              |
| ----------------------------------------------------------------- | -------------------------------- | -------------------------------------------------------------------- |
| `cops_ml_sizing_jeju_entire_in_edge_v1.zip`                     | Sizing, entire-in + edge         | `974a72e4c0f970373a428733c8e50f47ada1cddf4b5c682e8023d9d1e207e67d` |
| `cops_ml_classification_jeju_phase_shape_entire_in_edge_v1.zip` | Classification, entire-in + edge | `78d4358e2e8a1f2f429fece32b62d67346ff249739d086ac0820c65eb777db78` |

The RF/HGB models are joblib pickles, and loading a pickle can execute code.
Before unzipping, check each archive against the checksums listed here, not only
against a checksum file downloaded with it:

```sh
shasum -a 256 cops_ml_*.zip   # Linux: sha256sum cops_ml_*.zip
```

COPS then verifies every model file against the SHA-256 in its bundle manifest
when loading. RF/HGB models load only with scikit-learn 1.8.0; kNN models are
portable `.npz` files without a scikit-learn requirement.

## Logging

COPS reports pipeline status and warnings through Python's standard `logging`
module. By default, package messages at `INFO` and above are written to the
console with their severity and module name. Existing handlers attached to the
`cops` logger are respected, and the root logger is never reconfigured.

```python
import os

# Set these before importing COPS.
os.environ["COPS_SHOW_BANNER"] = "0"  # Optional; the banner is on by default.
os.environ["COPS_LOG_LEVEL"] = "DEBUG"

import cops
```

`COPS_LOG_LEVEL` accepts standard Python logging levels:

- unset or `INFO`: show `INFO`, `WARNING`, `ERROR`, and `CRITICAL`;
- `ERROR`: hide `INFO` and `WARNING`, but retain errors;
- `DEBUG`: show all COPS messages;
- `OFF` or `0`: disable COPS console messages.

Calling `cops.configure_logging(...)` explicitly after import overrides the environment-derived level, e.g.,

```python
import logging
import cops

cops.configure_logging(
     level=logging.DEBUG,
     fmt="%(levelname)s: %(processName)s: %(name)s: %(message)s",
     force=True,
 )
```

## Synthetic data

Simulated optical array probe data from the Workshop on Evaluation of Cloud
Probe Processing Software (Jeju, South Korea, 2024) are archived on Zenodo:
**DOI: [10.5281/zenodo.24292124](https://doi.org/10.5281/zenodo.24292124)**.
The record holds simulated 2DS, HVPS, CAPS (binary and greyscale) and PIP
image files for drops, columns and ice, each with a matching `.txt` file, plus a
README and the workshop slides (32 files, about 1 GB). The record has no
single-zip download; fetch the files individually, e.g., with
[`zenodo_get`](https://pypi.org/project/zenodo-get/):

```sh
pip install zenodo_get
zenodo_get 24292124   # downloads and checks each file's MD5
```

If you use these data, please cite:

> Bansemer, A. (2026). Optical array probe simulations for the Workshop on
> Evaluation of Cloud Probe Processing Software (Jeju, South Korea, 2024)
> [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24292124

## Notebooks

The COPS repository contains example notebooks for testing COPS on your system.
For test data, see [Synthetic data](#synthetic-data).

1. [Decode probe raw data to SPIF file](notebooks/COPS_raw2spif.ipynb)
2. [Particle image quicklook](notebooks/COPS_particle_quicklook.ipynb)
3. [Particle image process](notebooks/COPS_imgProc.ipynb)
4. [Particle interarrival time analysis](notebooks/COPS_IntArrAnalysis.ipynb)
5. [Particle size distribution analysis](notebooks/COPS_sizeDist.ipynb)

## Other relevant software/materials

- [University of Illinois/Oklahoma Optical array probe Processing Software (UIOOPS) (MATLAB version)](https://github.com/joefinlon/UIOPS)
- [System for OAP Data Analysis (SODA)](https://github.com/abansemer/soda2)
- [Airborne Data Processing and Analysis (ADPAA)](https://sourceforge.net/projects/adpaa/)
- [Airborne Data Testing and Evaluation (ADTAE)](https://sourceforge.net/projects/adtae/)
- [EUFAR General Airborne Data-processing Software (EGADS)](https://github.com/eufarn7sp/egads-eufar)
- [EOL/RAF Optical Array Probe translator](https://github.com/NCAR/aircraft_oap)
- [Community Packages for Airborne Science (CoPAS)](https://github.com/daviddelene/CoPAS)
- [Single Particle Image Format (SPIF) document](https://graemenott.github.io/SPIF/index.html)
- [Single Particle Image Format (SPIF) Standard](https://github.com/FAAM-146/spif.git)
- [Single Particle Image Format (SPIF) conversion utility (NRC-SPIFpy)](https://github.com/nrc-cnrc/NRC-SPIFpy)

## Citation

If you use COPS in your research, please cite the COPS paper listed in
[CITATION.cff](CITATION.cff), which GitHub also shows as "Cite this repository":

> Huang, Y., McFarquhar, G. M., Bansemer, A., Wolde, M., Nichman, L., and
> Woods, S.: COPS v1.0: Python Software for Optical Array Probe Data Processing
> and Synthetic Evaluation of Particle Sizing and Size Distributions.
> *Submitted*.

If you use the ML model bundles, please also cite their Zenodo record
([10.5281/zenodo.24547769](https://doi.org/10.5281/zenodo.24547769)).

## License

The COPS software is licensed under the GNU General Public License, version 3
or any later version (`GPL-3.0-or-later`), at your option. You may use, modify,
and redistribute it, subject to the license
conditions. Distributed modified
versions must preserve the GPL rights of recipients and provide corresponding
source code as required by the license. COPS comes without any warranty. See
[LICENSE](LICENSE) for the full terms.

Third-party components retain their own licenses. In particular, NRC-SPIFpy is
MIT-licensed, and the optional PyQt6 GUI dependency is available under GPLv3 or a
Riverbank commercial license. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
