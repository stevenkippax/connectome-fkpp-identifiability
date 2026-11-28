# HCP group structural connectome, Desikan–Killiany 68 cortical regions

`strucMatrix_ctx.csv` (68 × 68 weights) and `strucLabels_ctx.csv` (region names, same order) are copied unchanged from the ENIGMA Toolbox.

- Source: https://github.com/MICA-MNI/ENIGMA, path `enigmatoolbox/datasets/matrices/hcp_connectivity/`, commit `b08974b55243060cbc1fad12c87048037446e8f7`.
- SHA-256:
  - `strucMatrix_ctx.csv`: `e57b94ec8de0b30f128899413b02a09538a2911633db41fff00ff4715d5841b5`
  - `strucLabels_ctx.csv`: `47a5301cb4f956782fa99c6c0b110fc4717c4bb626a65a4d04890ed72a745a35`
  - `verify_noise_and_finite_m3.py` checks both hashes before loading.
- Licence: the ENIGMA Toolbox is distributed under the BSD 3-Clause licence.

## What the matrix is

The ENIGMA Toolbox documentation describes it as follows.

- It is a group-average normative structural connectome from unrelated healthy adults in the Human Connectome Project.
- It was built with MRtrix3:
  - anatomically constrained tractography;
  - multi-shell, multi-tissue constrained spherical deconvolution;
  - 40 million streamlines;
  - SIFT2 weighting.
- Streamlines were mapped onto the 68 Desikan–Killiany cortical regions.
- Distance-dependent consensus thresholding was applied.
- Weights are log-transformed streamline counts.

Checked here:
- The matrix is symmetric, with zero diagonal and 30.1% density.
- Every region has non-zero degree, and the graph is connected (λ₂ > 0).

In the analysis, weights are rescaled so that the mean weighted degree is 1. This keeps ρ in per-year units, matching the other connectome in the script.

## Cite and acknowledge

- Larivière S, Paquola C, Park B-y, et al. The ENIGMA Toolbox: multiscale neural contextualization of multisite neuroimaging datasets. *Nature Methods* 18, 698–700 (2021).
- Van Essen DC, Smith SM, Barch DM, et al. The WU-Minn Human Connectome Project: an overview. *NeuroImage* 80, 62–79 (2013).
- Data were provided in part by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657), funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research, and by the McDonnell Center for Systems Neuroscience at Washington University.
