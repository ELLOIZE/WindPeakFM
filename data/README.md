# Preparing the pressure records

Use the two public releases below. The panel uses four pressure channels at 500 Hz. The source records come from atmospheric boundary layer wind. The target records combine a downburst-like flow and atmospheric boundary layer wind. The four sensor pairs correspond to nearby normalized roof positions on the two models. See [manifest.json](manifest.json) for their names, coordinates, record IDs and fixed splits.

| Role | Dataset and attribution | Data in this study |
| --- | --- | --- |
| Source | F. Ricciardelli et al., [Probabilistic Modelling of Thunderstorm Wind Actions, ERIES-ProMoTWA, Volume 1](https://doi.org/10.5281/zenodo.17882780) | S2.E1, 14 records, first 30 s each |
| Target | A. Mariotti et al., [Wind Field and Aerodynamic Data for Low-Rise Building in Downburst-like Experimental Flows, ERIES-TFCA, Volume 2](https://doi.org/10.5281/zenodo.18702612) | S4.E3, 35 records, 60 s each |

Both releases use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The DOI pages list the full author credits. The project selects records and channels, trims the source duration, converts pressure units, pairs sensors and computes forecasting features and aggregate statistics. The source DOI in this version identifies the volume containing the S2.E1 files.

## Build the local panel

1. Install the packages in [requirements.txt](../requirements.txt). Download the two ZIP archives from the DOI pages. You may also supply extracted directories containing only the required records. Keep the raw files outside the repository.
2. Run this command from the repository root, replacing the two example paths.

```sh
python export_data.py --source "/path/to/ERIES ProMoTWA (Volume 1).zip" --target "/path/to/TFCA - Volume 2 - Wind Field and Aerodynamic Data for Low-Rise Building in Downburst-like Experimental Flows.zip"
python export_data.py --check-only
```

The exporter looks for one `<record ID>_01.mat` file per record by basename, including the literal `#` in source IDs. It reads only the selected members. Duplicate or missing members stop the import. An existing `data/wind.npz` is replaced only after the new panel passes verification.

| Source tap | Target tap |
| --- | --- |
| 401-01 | 15-20 |
| 401-02 | 15-19 |
| WT14-04 | 15-22 |
| WT14-05 | 15-17 |

[export_data.py](../export_data.py) reads `sDATA.sCHANNEL.cID` and `sDATA.sRECORD.nDataSamples`, checks the sample rate and extracts the channels by name. It multiplies inches of water by 249.08891 to obtain Pa before converting to little-endian float32. Source arrays have shape (4, 15000) and target arrays (4, 30000). [geometry.json](geometry.json) supplies the two fixed (4, 4, 5) pairwise sensor feature arrays used in the original study.

[arrays.json](arrays.json) stores SHA-256 checksums of the 51 arrays in row-major order. This checks the actual numerical inputs across compression libraries. The manifest also records the original archive hash. A run records the hash of its own local archive to detect changes on resume.

## Splits and transformations

The 20 target training records determine the target scales and the 90th-percentile peak threshold. Three validation records determine the baseline alarm cutoff. All six records at each of 60° and 90° are held out for testing. [wind.py](../wind.py) applies the first-second pressure reference, causal filtering, history features, 50 Hz waveform representation and training-set normalization downstream of the export.

The measurements, local panel and trained weights are excluded from Git. To inspect the reported statistics without the two archives, run `python paper.py` from the repository root.
