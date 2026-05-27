# Sample-level EEG-based Selective Auditory Attention Decoding with Markov Switching Models

MATLAB implementation of the **Markov Switching Model (MSM)** for sample-level
selective auditory attention decoding (sAAD), as described in:

> Y. Yao, T. Tuytelaars, S. Geirnaert, A. Bertrand,
> *"Sample-level EEG-based Selective Auditory Attention Decoding with Markov Switching Models."*
> KU Leuven (STADIUS / PSI / ExpORL).

---

## Overview

Selective auditory attention decoding aims to identify which of several
concurrent speakers a listener is attending to, from their EEG. Most methods
work at the **window level** and face a trade-off between temporal resolution
(short windows) and decoding accuracy (long windows). HMM post-processing
(Heintz et al.) smooths noisy window-level decoder outputs to relax this
trade-off.

Instead of a *separate* smoothing step, this work integrates decoding and
smoothing into a **single probabilistic model**. The attended speaker at time
`t` is a hidden state `S_t ∈ {1, 2}` evolving as a first-order Markov chain.
Conditioned on `S_t`, the difference of the two speech envelopes
`y_t = y_{1,t} − y_{2,t}` is modeled as a linear regression on the
spatio-temporal EEG vector plus Gaussian noise.

Compared to HMM post-processing, the MSM achieves comparable decoding accuracy
while giving **significantly shorter attention-switch detection latency**. Fitting
the MSM needs no attention labels (labels are only used to *initialize* the
state-dependent decoders, and only for evaluation), so it can run fully
unsupervised at test time.

---

## Methods compared

The codebase implements three methods, selected via the `METHOD` variable
(`"msm"`, `"hmm"`, `"ls"`) at the top of each `main_*` script:

| `METHOD` | Description | Output | Core function |
|----------|-------------|--------|---------------|
| `"ls"`  | Linear least-squares decoder; correlation per window between reconstructed and candidate envelopes. No smoothing (baseline / reference). | per-window correlations | `ls_backward.m` |
| `"hmm"` | HMM **post-processing** of the LS window correlations (Heintz et al.), with unsupervised emission estimation via a 2-component GMM. | per-window posterior | `hmm_selective.m`, `hmm_postprocessing.m` |
| `"msm"` | Proposed integrated Markov switching model; EM on raw EEG/speech. | **per-sample** posterior | `msm_backward.m` |

---

## Repository structure

### Entry-point scripts (run these)

The paper's main experiments use the selective-attention (sAAD) dataset and
correspond to three initialization settings for the pretrained decoder `β`:

| Script | Setting | Decoder `β` initialization | Cross-validation |
|--------|---------|----------------------------|------------------|
| `main_saad.m`        | **Sup-US** (supervised, user-specific)     | LS on the same subject's labeled training folds | 3-fold within subject |
| `main_saad_unsup.m`  | **Unsup-US** (unsupervised, user-specific) | iterative unsupervised decoder (Geirnaert et al.) on the same subject | 3-fold within subject |
| `main_saad_loso.m`   | **Sup-UI** (supervised, user-independent)  | LS on all *other* subjects concatenated | leave-one-subject-out |

Each script loops over subjects, runs the method chosen by `METHOD`, and saves
per-subject results. **Run each script three times** (once per `METHOD`) to
populate all results needed for the comparison.

### Decoder training, preprocessing & utilities

| File | Role |
|------|------|
| `preprocessing.m`     | Band-pass filter (0.1–4 Hz Butterworth, zero-phase), downsample, and concatenate audio/EEG trials. Handles both per-trial scalar labels (sAAD) and per-sample labels (aAAD). Optional diagnostic plots. |
| `hankelize.m`         | Time-lag embedding (Hankel/Toeplitz) to build spatio-temporal EEG vectors `x̂_t`. |
| `lwcov.m`             | Ledoit–Wolf shrinkage (well-conditioned) covariance estimator. |
| `train_test_split.m`  | Block-based k-fold cross-validation split, with optional sub-sampling of training blocks. |
| `get_decoder_unsup.m` | Unsupervised decoder via iterative label prediction + retraining (Unsup-US setting). |
| `pre_clustering.m`    | GMM-based pre-clustering of window correlations to select high-confidence windows and refine the decoder. |
| `gmm_customized.m`    | 2-component, shared-variance 1-D Gaussian mixture via custom EM (used for unsupervised HMM emission estimation). |

### Secondary / earlier experiments

| File | Role |
|------|------|
| `msm_selective.m`      | Alternative **bivariate** MSM on `[y1 y2]` (footnote in the paper). Kept for reference; observed to train less stably than the univariate version. |
| `main_unsup.m`         | Earlier experiments on the absolute AAD task. Not included in the main paper. |

---

## Data

- The publicly available KU Leuven two-speaker sAAD dataset
  (Das et al., 2019, [Zenodo](https://doi.org/10.5281/zenodo.4004271)): ~72 min
  of audio with two competing speakers and 64-channel EEG from 16 normal-hearing
  participants. 

