#!/usr/bin/env python
"""Add the `fate` column to the four single-cell CSV files of the Zenodo data record.

The record (https://doi.org/10.5281/zenodo.25872401) contains these files with a last
column `fate`: the cell fate measured from the fate marker intensities. This script
regenerates that column from the files of the previous record version
(https://doi.org/10.5281/zenodo.25795248) or from the current files; it overwrites an
existing `fate` column.

How the fate is defined
-----------------------
- Fates are called with `return_fates` in 2D_gastruloids_v5/IIF_analysis.py, the
  function used for all figures. It uses the markers TFAP2C, SOX17, NANOG, ISL1, TBXT,
  TBX6 and SOX2.
- The thresholds are the automatic (posterior) thresholds of Fig. S2d, fitted on the
  Exp20 control condition (FigS2/marker_threshold_parameters.csv, column
  `threshold_posterior`). The same Exp20 thresholds are used for all four experiments.
- Exp28, X7 and Z2 are first aligned to the intensity scale of Exp20 with the affine
  alignment of the Methods (IIF.fit_gene_alignment / IIF.apply_alignment), as in Fig. 5.
  Exp28 is aligned on all 16 markers, X7 and Z2 on their 7 common markers.

Values of `fate`
----------------
AMLC, PGCLC, PSLC, ecto, meso, pluri: the fates of the paper.
unassigned: the marker pattern matches none of these fates (`other` in the code).
excluded: cells removed from the analysis by the notebooks, i.e.
    - Exp20, Exp28: a missing or negative value in any of the 8 signals or 16 markers;
      for Exp20 also any marker above 10^4 (Exp28 is not filtered for this, as in fig2n);
    - X7, Z2: a missing or negative value in the 5 signals of Fig. 5 or the 7 markers,
      or any marker above 10^4; for Z2 also the cells flagged as junk (value 2) in
      expZ2_junk_labels_nans_removed.csv.

Column handling
---------------
Only the `fate` column is added. In the Exp20 file the three columns
`threshold_clusters`, `Cluster` and `louvain_clusters` are removed (unused in the
paper; pass --keep-legacy-columns to keep them). All other columns, values and the row
order are copied byte for byte: the files are edited as text, not re-written by pandas.
Input files are never modified.

Usage
-----
    python make_fate_column.py DATA_ROOT OUTPUT_DIR [--keep-legacy-columns]

DATA_ROOT is the data root folder described in the README (experiment folders as in
the Zenodo record, plus FigS2/marker_threshold_parameters.csv in 230121_data_BMPdoses,
which is provided in precomputed/). OUTPUT_DIR receives the four files in the same
subfolders. Run it from the repository root in the environment of environment.yml.
Takes a few minutes (it fits the marker distributions needed for the alignment).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '2D_gastruloids_v5'))
import IIF_analysis as IIF

# ---- layout and column names ---------------------------------------------------------
EXP20 = '230121_data_BMPdoses/exp20_data_bgsub_scaled_250509.csv'
EXP28 = 'data_BMPdoses_repeat/exp28_data_bgsub_scaled_251211.csv'
EXPX7 = '250909_Perturbation6i_LATSi/expX7_data_scaled_bgsub_4_cols_250909.csv'
EXPZ2 = '250930_Perturbation6i_MEKi_WntSeci/expZ2_data_scaled_bgsub_6_cols_251002.csv'
JUNKZ2 = '250930_Perturbation6i_MEKi_WntSeci/expZ2_junk_labels_nans_removed.csv'
THRESHOLDS = '230121_data_BMPdoses/FigS2/marker_threshold_parameters.csv'

SIGNALS_8 = ['pSMAD1', 'ncYAP', 'BCat', 'LEF1', 'ncSMAD2', 'ncSMAD23', 'cytopERK', 'cytopAKT']
SIGNALS_5 = ['pSMAD1', 'ncYAP', 'LEF1', 'ncSMAD23', 'cytopERK']   # signals of Fig. 5
MARKERS_16 = ['ISL1', 'GATA3', 'HAND1', 'CDX2', 'TFAP2C', 'SOX17', 'PRDM1', 'SNAI1', 'MIXL1',
              'EOMES', 'TBXT', 'TBX6', 'OCT4', 'NANOG', 'SOX2', 'OTX2']
MARKERS_7 = ['ISL1', 'TFAP2C', 'SOX17', 'NANOG', 'TBX6', 'TBXT', 'SOX2']   # measured in X7 and Z2
FOREGROUND_MARKERS = {'OCT4', 'SOX2', 'NANOG'}   # markers fitted with a foreground population
RAW_CUTOFF = 10**4                               # intensities above this are segmentation artifacts
LEGACY_COLUMNS = {'threshold_clusters', 'Cluster', 'louvain_clusters'}
# raw column names -> names used in the analysis
RENAME = {'SOX17_1': 'SOX17', 'TBX6_2': 'TBX6', 'SOX2_2': 'SOX2', 'DAPI_1': 'DAPI'}


def invalid_rows(df, columns):
    """Boolean array, True for rows with a missing or negative value in any of `columns`."""
    return (df[columns].isna() | (df[columns] < 0)).any(axis=1).to_numpy()


def above_cutoff(df, columns):
    """Boolean array, True for rows with a value above RAW_CUTOFF in any of `columns`."""
    return (df[columns] > RAW_CUTOFF).any(axis=1).to_numpy()


def call_fates(df, thresholds):
    """Fate labels for the rows of `df` (intensities in Exp20 units), with 'other' -> 'unassigned'."""
    labels, _ = IIF.return_fates(df, thresh=thresholds)
    return np.where(labels == 'other', 'unassigned', labels)


def assemble(kept, labels):
    """Full-length fate array: `labels` for the rows where `kept` is True, 'excluded' elsewhere."""
    fate = np.full(len(kept), 'excluded', dtype=object)
    fate[kept] = labels
    return fate


def fates_exp20(raw, thresholds):
    """Fate of every row of the Exp20 table; also returns the cleaned table (the alignment reference)."""
    df = raw.rename(columns=RENAME)
    excluded = invalid_rows(df, SIGNALS_8 + MARKERS_16)
    excluded |= above_cutoff(df.fillna(0), MARKERS_16)
    clean = df[~excluded]
    return assemble(~excluded, call_fates(clean, thresholds)), clean


def fates_exp28(raw, thresholds, clean20):
    """Fate of every row of the Exp28 table, aligned to Exp20 on all 16 markers."""
    df = raw.rename(columns=RENAME)
    excluded = invalid_rows(df, SIGNALS_8 + MARKERS_16)
    clean = df[~excluded]
    fits_ref = IIF.fit_marker_distributions(clean20[clean20['condition'] == 'B50'], MARKERS_16,
                                            foreground_markers=FOREGROUND_MARKERS, bandwidth_scale=1)
    fits_self = IIF.fit_marker_distributions(clean[clean['condition'] == 'B50'], MARKERS_16,
                                             foreground_markers=FOREGROUND_MARKERS)
    alignment = IIF.fit_gene_alignment(clean, clean20, MARKERS_16, fits_self=fits_self, fits_ref=fits_ref)
    aligned = IIF.apply_alignment(clean, alignment, MARKERS_16)
    return assemble(~excluded, call_fates(aligned, thresholds))


def fates_perturbation(raw, thresholds, clean20_fig5, junk=None):
    """Fate of every row of the X7 or Z2 table, aligned to Exp20 on the 7 common markers.

    clean20_fig5 is the Exp20 table cleaned as in Fig. 5 (5 signals, 16 markers); it is only
    the alignment reference. junk: boolean array, True for cells flagged as junk (Z2)."""
    df = raw.rename(columns=RENAME)
    excluded = invalid_rows(df, SIGNALS_5 + MARKERS_7) | above_cutoff(df.fillna(0), MARKERS_7)
    if junk is not None:
        excluded |= junk
    clean = df[~excluded]
    fits_ref = IIF.fit_marker_distributions(clean20_fig5[clean20_fig5['condition'] == 'B50'], MARKERS_7,
                                            foreground_markers=FOREGROUND_MARKERS, bandwidth_scale=1)
    fits_self = IIF.fit_marker_distributions(clean[clean['condition'] == 'B50'], MARKERS_7,
                                             foreground_markers=FOREGROUND_MARKERS)
    alignment = IIF.fit_gene_alignment(clean, clean20_fig5, MARKERS_7, fits_self=fits_self, fits_ref=fits_ref)
    aligned = IIF.apply_alignment(clean, alignment, MARKERS_7)
    return assemble(~excluded, call_fates(aligned, thresholds))


def write_with_fate(src, dst, fate, drop_columns=()):
    """Copy csv `src` to `dst` with a last column `fate`, optionally dropping columns.

    Works on the raw text (CRLF or LF line ends, no quoted fields) so that every remaining
    field is copied exactly as it is."""
    raw = open(src, 'rb').read()
    sep = b'\r\n' if b'\r\n' in raw else b'\n'
    lines = raw.split(sep)
    if lines[-1] == b'':
        lines = lines[:-1]
    assert len(lines) == len(fate) + 1, f'{src}: {len(lines) - 1} rows but {len(fate)} fates'
    header = lines[0].split(b',')
    drop = {i for i, h in enumerate(header) if h.decode() in drop_columns}

    def edit(fields, last):
        assert len(fields) == len(header), 'unexpected number of fields (quoted commas?)'
        return b','.join([x for i, x in enumerate(fields) if i not in drop] + [last])

    out = [edit(header, b'fate')] + [edit(l.split(b','), str(f).encode()) for l, f in zip(lines[1:], fate)]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as fh:
        fh.write(sep.join(out) + sep)


def main():
    """Command line entry point: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('data_root', help='data root folder (layout of the Zenodo record)')
    ap.add_argument('output_dir', help='folder for the new files (must differ from data_root)')
    ap.add_argument('--keep-legacy-columns', action='store_true',
                    help='keep threshold_clusters, Cluster and louvain_clusters in the Exp20 file')
    args = ap.parse_args()
    root, out = os.path.abspath(args.data_root), os.path.abspath(args.output_dir)
    assert root != out, 'output_dir must differ from data_root'

    thresholds = pd.read_csv(os.path.join(root, THRESHOLDS), index_col='marker')['threshold_posterior'].to_dict()
    raw = {k: pd.read_csv(os.path.join(root, f), index_col=0 if k == 'exp20' else None)
           for k, f in [('exp20', EXP20), ('exp28', EXP28), ('X7', EXPX7), ('Z2', EXPZ2)]}
    junk = pd.read_csv(os.path.join(root, JUNKZ2)).iloc[:, 0].to_numpy() == 2

    fate = {}
    fate['exp20'], clean20 = fates_exp20(raw['exp20'], thresholds)
    fate['exp28'] = fates_exp28(raw['exp28'], thresholds, clean20)
    # Fig. 5 cleans Exp20 with the 5 signals of that figure instead of 8; reference for X7 and Z2 only
    df20 = raw['exp20'].rename(columns=RENAME)
    bad = invalid_rows(df20, SIGNALS_5 + MARKERS_16) | above_cutoff(df20.fillna(0), MARKERS_16)
    clean20_fig5 = df20[~bad]
    fate['X7'] = fates_perturbation(raw['X7'], thresholds, clean20_fig5)
    fate['Z2'] = fates_perturbation(raw['Z2'], thresholds, clean20_fig5, junk=junk)

    for k, f in [('exp20', EXP20), ('exp28', EXP28), ('X7', EXPX7), ('Z2', EXPZ2)]:
        drop = LEGACY_COLUMNS if (k == 'exp20' and not args.keep_legacy_columns) else ()
        write_with_fate(os.path.join(root, f), os.path.join(out, f), fate[k], drop)
        values, counts = np.unique(fate[k], return_counts=True)
        print(k, len(fate[k]), 'cells:', dict(zip(values, counts.tolist())))


if __name__ == '__main__':
    main()
