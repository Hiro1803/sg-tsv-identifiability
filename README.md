# Identifiability-Aware Equivalent-Circuit Extraction and Physics-Inspired GPR Modeling of SG-TSVs

Code accompanying the manuscript submitted to *IEEE Transactions on Components, Packaging and Manufacturing Technology* (TCPMT-2026-1045).

## Contents

```
code/
  miv_model.py           symmetric T-network model and normalised cost function
  extract.py             single-geometry extraction (DE + L-BFGS-B) and Jacobian spectrum
  batch_extract.py       batch extraction over the parametric sweep
  ml_pipeline.py         Gaussian-process surrogate and the four validation protocols
  closure_validation.py  geometry → parameters → S-parameters closure test
```

## Data

The full dataset (78 Touchstone files, extracted parameters, all validation and revision
analysis results, the HFSS project) is archived on ScienceDB:

> **DOI: [https://doi.org/10.57760/sciencedb.01g7v]**

## Requirements

Python 3.8+; numpy, scipy, pandas, scikit-learn, matplotlib.

## Usage

```bash
python code/extract.py --s2p path/to/geometry.s2p --topology tsv_pi
python code/batch_extract.py --help
python code/ml_pipeline.py
python code/closure_validation.py
```

The scripts assume the data layout described in the ScienceDB README (`data/`, `s2p/`).

## License

MIT License — see `LICENSE`.

## Citation

If you use this code, please cite the paper and the dataset DOI.
