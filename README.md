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
with `python -m pip install -e .`. ML processing remains disabled until enabled
in the probe configuration. See [ML sizing](cops/ml/sizing/README.md)
and [ML classification](cops/ml/classification/README.md) for model bundles
and configuration. Fitted model bundles are not included in this repository or
installed with the package; ML processing needs a trusted local bundle.

## Dependencies
**Current supported Optical Array Probes (OAP):**

- 2DC (Two Dimension Cloud particle imaging probe)
- 2DP (Two Dimension Precipitation particle imaging probe)
- 2DS (both 2D-S (Type 32) and Fast 2D-S (Type 48) format, 2D-Stereo, SPEC Inc.)
- CIP (Cloud Imaging Probe, DMT)
- PIP (Precipitation Imaging Probe, DMT)
- HVPS (High Volume Precipitation Spectrometer, SPEC Inc.)

## Optional ML classification

COPS can store synthetic source-category scores (drops, columns, ice) and derived
liquid/ice phase from kNN, RF or HGB, with separate entire-in and center-in edge
models. Classification is disabled by default and configured independently of ML
sizing. See [configuration, bundle export and limitations](cops/ml/classification/README.md).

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

## Notebooks
The COPS repository contains notebooks and sample data for you to test COPS on your system. 

1. [Decode probe raw data to SPIF file](notebooks/COPS_raw2spif.ipynb)
2. [Particle image quicklook](notebooks/COPS_particle_quicklook.ipynb)
3. [Particle image process](notebooks/COPS_imgProc.ipynb)
4. [Particle interarrival time analysis](notebooks/COPS_IntArrAnalysis.ipynb)
5. [Particle size distribution analysis](notebooks/COPS_sizeDist.ipynb)
6. [Simple ML classification with the pipeline](notebooks/COPS_ml_pipeline_simple.ipynb) (needs a local model bundle)
7. [ML sizing and classification models](notebooks/COPS_ml_models.ipynb) (needs local model bundles)

## Other relevant software/materials
- [University of Illinois/Oklahoma Optical array probe Processing Software (UIOOPS) (MATLAB version)](https://github.com/joefinlon/UIOPS)
- [System for OAP Data Analsis (SODA)](https://github.com/abansemer/soda2)
- [Airborne Data Processing and Analysis (ADPAA)](https://sourceforge.net/projects/adpaa/)
- [Airborne Data Testing and Evaluation (ADTAE)](https://sourceforge.net/projects/adtae/)
- [EUFAR General Airborne Data-processing Software (EGADS)](https://github.com/eufarn7sp/egads-eufar)
- [EOL/RAF Optical Array Probe translator](https://github.com/NCAR/aircraft_oap)
- [Community Packages for Airborne Science (CoPAS)](https://github.com/daviddelene/CoPAS)
- [Single Particle Image Format (SPIF) document](https://graemenott.github.io/SPIF/index.html)
- [Single Particle Image Format (SPIF) Standard](https://github.com/FAAM-146/spif.git)
- [Single Particle Image Format (SPIF) conversion utility (NRC-SPIFpy)](https://github.com/nrc-cnrc/NRC-SPIFpy)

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
