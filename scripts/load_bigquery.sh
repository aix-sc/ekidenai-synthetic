#!/usr/bin/env bash
# Loads the release files into BigQuery.
# Usage: scripts/load_bigquery.sh PROJECT DATASET DIR
#   DIR holds the unzipped tables.zip and the fit_records_YYYY-MM.parquet files.
# Loading is free; queries are billed by bytes scanned, so fit_records requires a filter on start_time.
set -euo pipefail
PROJECT="$1"; DATASET="$2"; DIR="$3"
bq --project_id "$PROJECT" mk --dataset --location asia-northeast1 "${PROJECT}:${DATASET}" || true
for t in athletes activities fit_sessions fit_laps events sleeps hr_metrics body_comps; do
  bq --project_id "$PROJECT" load --replace --source_format PARQUET "${DATASET}.${t}" "${DIR}/${t}.parquet"
done
# Local files cannot be loaded with a wildcard: create the table from the first month, then append the others.
first=1
for f in "${DIR}"/fit_records_*.parquet; do
  if [ "$first" = 1 ]; then
    bq --project_id "$PROJECT" load --replace --source_format PARQUET \
      --time_partitioning_type MONTH --time_partitioning_field start_time --require_partition_filter \
      --clustering_fields athlete_id,activity_id "${DATASET}.fit_records" "$f"
    first=0
  else
    bq --project_id "$PROJECT" load --noreplace --source_format PARQUET "${DATASET}.fit_records" "$f"
  fi
done
