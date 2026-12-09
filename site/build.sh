#!/usr/bin/env bash
# Assemble the GitHub Pages site from site/ plus the pipeline outputs.
# Usage (from the repo root): bash site/build.sh [output-dir, default _site]
# Preview locally:            bash site/build.sh && python -m http.server -d _site 8000
set -euo pipefail

out="${1:-_site}"
rm -rf "$out"
mkdir -p "$out/data" "$out/figures"

cp site/index.html site/style.css site/app.js "$out/"
# Aggregates only: no raw listings are copied (the Kaggle data may not be redistributed).
cp reports/metrics.json reports/stats.json reports/shap_importance.json reports/data_quality.json \
   reports/hedonic_effects.csv reports/rent_index.csv models/app_data.json "$out/data/"
cp reports/figures/*.png "$out/figures/"

echo "Site written to $out/"
