# Mobility datasets

Download and extract datasets manually. Raw files, processed traces and simulation output are excluded from Git.

- **San Francisco.** Open the [CRAWDAD epfl/mobility landing page](https://doi.org/10.15783/C7J010), sign in to IEEE DataPort if prompted, download the archive, and extract the `new_<cabid>.txt` files under `data/raw/sf/`. Records contain latitude, longitude, occupancy and Unix seconds, with recent fixes first.
- **Beijing.** Open the [Microsoft Research T-Drive page](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/), choose **Download the Trajectory Data**, review the dataset terms, and extract the numbered taxi files under `data/raw/tdrive/`. Records contain taxi ID, local timestamp, longitude and latitude. The parser interprets timestamps in Beijing time.

The builder accepts nested directories below the raw input root and checks file formats when parsing. The first two commands below are alternatives where the raw data is present. The third produces the synthetic fallback.

```sh
python -m traces.build_topology --source sf --edges 16
python -m traces.build_topology --source tdrive --edges 16
python -m traces.build_topology --source synthetic
```

Use `--out` for distinct edge-count variants, such as `data/processed/sf_map_m32`. Each output contains `topology.npz`, `P_train.npy`, `sessions_train.jsonl`, `sessions_test.jsonl` and `summary.json`. The NPZ stores cell coordinates as row/column grid indices and projected plot coordinates as x/y in km. Taxi distances default to km with Manhattan hops also available. `summary.json` reports AP and edge counts, cab and session counts, mean session length, the fraction of exact zeros in the training transition matrix, and each split’s fraction of slots filled by carrying forward the previous AP.

JSONL is directly readable by Spark. For the course Docker mount, set the output directory to a dataset-specific path under `~/foo/docker-spark/data/edge/` when building on the host. The corresponding container path starts with `/tmp/data/edge/`.
