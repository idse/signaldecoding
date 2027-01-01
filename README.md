# signaldecoding

Code for the Sig2Fate framework and the figures of the manuscript "Interpretable decoding of cell fate from a snapshot of combinatorial signaling" (Cell Systems). The code is archived at Zenodo: https://doi.org/10.5281/zenodo.25832431 (all versions). The version that accompanies the paper is v1.0.1: https://doi.org/10.5281/zenodo.25871139. It supersedes v1.0.0 (https://doi.org/10.5281/zenodo.25832432), in which some analyses still used manual instead of posterior marker thresholds (see the release notes).

Sig2Fate is a variational information bottleneck (VIB) encoder-decoder that maps the combinatorial signaling state of a cell to its fate marker expression through a low-dimensional latent space. The Python code in this repository trains the models, analyzes their predictions and produces the figure panels of the paper.

## Contents

| Path | Content |
|---|---|
| `2D_gastruloids_v5/fns_NN.py` | the networks: Sig2Fate as a VIB, and a variational autoencoder used to test the compressibility of the signaling space |
| `2D_gastruloids_v5/IIF_analysis.py` | functions for analyzing the quantified data and the Sig2Fate predictions: loading and cleaning, fate calls, cross-validation, mutual information, latent-space analysis, cross-experiment alignment, perturbation predictions, microscopy panel helpers |
| `2D_gastruloids_v5/fns_plotting_scripts.py` | plotting helpers |
| `fig*.ipynb`, `toy_model.ipynb` | one notebook per figure, see below |
| `environment.yml` | software environment (the versions used for the paper) |

## Data

The data are deposited at Zenodo: https://doi.org/10.5281/zenodo.25872401. The record contains the processed single-cell data (per-cell signaling and marker intensities, positions and fate assignments) and the maximum intensity projections (MIPs) used for the microscopy panels. Zenodo stores files without folders, so put them back as follows. Make one data root folder that will contain the experiment folders listed below; `fig5n.ipynb` uses it as `dataDir`, and the other notebooks use its `230121_data_BMPdoses` subfolder (see Setup):

| File in the record | Place in the data root |
|---|---|
| `exp20_data_bgsub_scaled_250509.csv` | `230121_data_BMPdoses/` |
| `exp28_data_bgsub_scaled_251211.csv` | `data_BMPdoses_repeat/` |
| `expX7_data_scaled_bgsub_4_cols_250909.csv` | `250909_Perturbation6i_LATSi/` |
| `expZ2_data_scaled_bgsub_6_cols_251002.csv`, `expZ2_junk_labels_nans_removed.csv` | `250930_Perturbation6i_MEKi_WntSeci/` |
| `MIP_230121_data_BMPdoses.zip`, `MIP_250909_Perturbation6i_LATSi.zip`, `MIP_250930_Perturbation6i_MEKi_WntSeci.zip` | unzip in the data root; the paths inside the zips start with the experiment folder name |

`MANIFEST.csv` in the record lists every file with its checksum. The MIPs are the 100 images that the notebooks read, not all the raw data. The raw images and the quantification were made with the MATLAB image-processing pipeline described in the Methods of the paper (MATLAB R2023b); the code in this repository starts from the quantified data.

Each of the four single-cell CSV files has a last column `fate` with the measured cell fate, as used in the figures: `AMLC`, `PGCLC`, `PSLC`, `ecto`, `meso`, `pluri`, `unassigned` (the markers match none of these fates) or `excluded` (removed from the analysis: negative or missing intensities, intensities above 10^4, and for Z2 the cells flagged as junk). Fates are computed with `return_fates` in `2D_gastruloids_v5/IIF_analysis.py` and the automatic (posterior) thresholds of Fig. S2d, fitted on the Exp20 control condition (`FigS2/marker_threshold_parameters.csv`). The same Exp20 thresholds are used for all four experiments: Exp28, X7 and Z2 are first aligned to the intensity scale of Exp20 (affine alignment, Methods). X7 and Z2 measured only seven fate markers, and only these enter their fates. `make_fate_column.py` regenerates the column from the CSV files (`python make_fate_column.py DATA_ROOT OUTPUT_DIR`; see its docstring); run on the files of the previous record version, it reproduces the files of the current version exactly.

## Precomputed files

`precomputed/` holds the small files the notebooks load that are not in the Zenodo data record (23 MB): the trained model weights (`*.pth`), the fate map arrays (`fatemap_*.npy`), the marker thresholds and a few small tables. Its subfolders mirror the layout of the data root: copy the contents of `precomputed/` into your data root, merging with the files from the Zenodo record, before running the notebooks.

The notebooks also cache their predictions as CSV files in `dataDir` (about 29 GB for all figures) and retrain when a cache file is missing. `toy_model.ipynb` needs no data, and `fig4n_5D.ipynb` runs from the Zenodo data plus `precomputed/` in a few minutes (checked: the Fig. 4 and S9 panels are reproduced exactly), and `fig1n.ipynb` only needs the CSV and the microscopy images from the Zenodo record. `fig2n.ipynb`, `fig3n_5D.ipynb`, `fig3n_spatialconfound.ipynb` and `fig5n.ipynb` train many models and take much longer without the cache files.

## Setup

```
conda env create -f environment.yml
conda activate sig2fate
jupyter lab
```

The notebooks use an Apple GPU (`mps`) if there is one and the CPU otherwise. The first cells of every notebook set `dataDir`, the folder that holds the data; edit this path before running. The output of each notebook is written to subfolders of `dataDir`, one per figure (`Fig2`, `FigS2`, `FigS3`, and so on). `fig5n.ipynb` expects `dataDir` to be the parent folder that holds the control experiment and the two drug perturbation experiments (MEKi/WntSeci and LATSi); the other notebooks expect the control (Exp20) folder. The folder and file names used are the ones in the first cells of each notebook.

## Notebooks

| Notebook | Figures | Notes |
|---|---|---|
| `fig1n.ipynb` | Fig. 1 (microscopy panels), Fig. S1k | percent of marker-positive cells per colony; microscopy panels, see below |
| `fig2n.ipynb` | Fig. 2, S2, S3 | trains Sig2Fate on the main iterative immunofluorescence data (B50), hyperparameter and method comparisons, fate marker thresholds (`FigS2/marker_threshold_parameters.csv`, used by the other notebooks) |
| `fig3n_5D.ipynb` | Fig. 3, S4, S5, S7, S8 | mutual information between signals and fate markers, cumulative information, the latent angle, the 20 independently seeded models and the reproducibility of the latent angle (`Fig3/latent_reproducibility`); saves the fate map used by Figs. 4 and 5 |
| `fig3n_spatialconfound.ipynb` | Methods, "Radial position as a confounder" | signals versus edge distance as predictors of fate, within narrow radial bins; output in `FigS_spatialconfound` |
| `fig4n_5D.ipynb` | Fig. 4, S9 | the B50-trained map applied to B10 and B200 |
| `fig5n.ipynb` | Fig. 5, S10 | drug perturbations (MEKi, WntSeci, LATSi): measured and predicted signaling, naive and projected predictions, cross-model uncertainty |
| `toy_model.ipynb` | Fig. S6 | toy dataset in which fate depends on the difference of two signals |

`fig2n.ipynb` and `fig3n_5D.ipynb` should be run before `fig3n_spatialconfound.ipynb`, `fig4n_5D.ipynb` and `fig5n.ipynb`, which use the thresholds, models and fate map that they save. `fig1n.ipynb` and `toy_model.ipynb` are independent.

The training cells save their results next to the data. With `RECOMPUTE = False` (set in the first cells) the notebooks reuse these files when they exist and train when they do not; `RECOMPUTE = True` retrains everything. The saved models are named only by the number of signals (`model_{run}_{N}D.pth`), not by the training data, so delete them when you change the training data. Training is seeded; the 95% bootstrap intervals in Fig. 5k use a fixed seed.

## Microscopy panels

The panels made from the raw maximum intensity projections are produced by the last cells of the figure notebooks, and saved next to the other output of each figure: `fig1n.ipynb` makes the Figure 1 panels (six-sector RGB pie, signal grid, fate grid; folder `Fig1`), `fig3n_5D.ipynb` the eight-signal pies of Figure 3b (`Fig3`), `fig4n_5D.ipynb` the colony images of Figure 4 (`Fig4`) and `fig5n.ipynb` the signaling stains and the fate marker stains of Figure 5a and 5d (`Fig5`). The helpers they share (`flat_rgb`, `pixel_angles`, `add_scalebar`, `save_panel`, `load_panel_colonies`, `XRES`) are in `IIF_analysis.py`. `fig1n.ipynb` uses a macOS font path for the panel labels.

Crop centres, stain assignments and most intensity limits were not recorded and were recovered by fitting the raw images to the panels of the paper. Two warnings apply, and are repeated in the cells:
- The Fig. 3b pies in the paper were made from single z-slices, which were not available; the cells draw a maximum intensity projection instead, which differs in content, contrast and grain.
- The Fig. 5 panels in the paper are smoother than the projections; a 5x5 median filter is applied as the closest match, but the original processing is unknown.

No scale bar text is drawn: state the bar length (100 µm) in the figure legend.

## License

GNU General Public License v3.0, see `LICENSE`.
