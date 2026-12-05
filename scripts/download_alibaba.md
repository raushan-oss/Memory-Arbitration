# Downloading the Alibaba Cluster Trace 2018 (`cluster-trace-v2018`)

The simulator uses **only** `container_meta.csv` and `container_usage.csv` from the `cluster-trace-v2018` dataset. Do not download these files inside Python code—follow these manual steps and place the extracted CSVs into `data/raw/`.

> **Note:** `container_usage.tar.gz` is tens of gigabytes compressed (and larger uncompressed), so ensure sufficient disk space before extracting.

## 1. Official Source

- Repository: <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018>
- Schema reference: `cluster-trace-v2018/schema.csv` in the repository above.

Alibaba hosts the trace archives on Aliyun OSS (linked from `fetchData.sh` in the repository):

- `container_meta.tar.gz`
- `container_usage.tar.gz`

## 2. Manual Download & Extraction

From the `cluster-trace-v2018` folder or using `curl` / browser against the OSS URLs listed in `fetchData.sh`:

```powershell
# Create data/raw if it does not exist
New-Item -ItemType Directory -Force -Path data\raw | Out-Null

# Download container_meta.tar.gz and container_usage.tar.gz from the official OSS URLs
# (see https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/fetchData.sh)
# Then extract both archives into data/raw/:
tar -xzf container_meta.tar.gz -C data\raw
tar -xzf container_usage.tar.gz -C data\raw
```

Verify that the following two headerless CSV files exist:

- `data/raw/container_meta.csv`
- `data/raw/container_usage.csv`

## 3. Prepare Processed Parquet Files

Once the CSVs are in `data/raw/`, run:

```powershell
$env:PYTHONPATH = "src"
python scripts/explore_alibaba.py --prepare
```

This streams `container_usage.csv` in chunks (`chunksize`), samples 300 containers with `>= 90%` trace coverage, resamples to 1-minute steps, forward-fills gaps up to 5 steps, multiplies `mem_util_percent * mem_size`, and writes:

- `data/processed/alibaba_mem.parquet` (full sample, default 300 containers)
- `data/processed/alibaba_sample.parquet` (20-container subset for lightweight testing)
