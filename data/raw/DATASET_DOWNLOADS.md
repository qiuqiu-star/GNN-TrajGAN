# Dataset download locations

The raw datasets are intentionally not redistributed inside this repository because they are large and are maintained by their original publishers.

Run:

```bash
python scripts/download_datasets.py --all
```

- **T-Drive**: Microsoft Research official dataset page. Browser download may be required. Extract the taxi text files to `data/raw/tdrive/taxi_log_2008_by_id/`.
- **GeoLife GPS Trajectories 1.3**: downloaded from the Microsoft Download Center and extracted to `data/raw/geolife/`.
- **Porto taxi trajectories**: downloaded from UCI Machine Learning Repository dataset 339 and extracted to `data/raw/porto/`.
