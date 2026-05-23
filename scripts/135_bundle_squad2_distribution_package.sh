#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="${SQUAD2_DIST_OUT_DIR:-outputs/final_distribution_analysis}"
FIG_DIR="${SQUAD2_DIST_FIG_DIR:-outputs/final_distribution_analysis/figures_by_method}"
STAMP="$(date +%Y%m%d_%H%M%S)"
BUNDLE_BASE="${BUNDLE_BASE:-outputs/bundles}"
mkdir -p "$BUNDLE_BASE"
PKG_ROOT="$BUNDLE_BASE/dpq_squad2_distribution_package_${STAMP}"

rm -rf "$PKG_ROOT"
mkdir -p "$PKG_ROOT"/{data,figures,code,manifests}

cp -a "$OUT_DIR/squad2_distribution_data.csv" "$PKG_ROOT/data/" 2>/dev/null || true
cp -a "$OUT_DIR/squad2_distribution_coverage.csv" "$PKG_ROOT/data/" 2>/dev/null || true
cp -a "$OUT_DIR/squad2_distribution_duplicates.csv" "$PKG_ROOT/data/" 2>/dev/null || true
cp -a "$OUT_DIR/squad2_distribution_selected_files.csv" "$PKG_ROOT/data/" 2>/dev/null || true
cp -a "$OUT_DIR/README_EXTRACTED_DATA.md" "$PKG_ROOT/data/" 2>/dev/null || true

cp -a "$FIG_DIR"/. "$PKG_ROOT/figures/" 2>/dev/null || true

cp -a scripts_py/extract_squad2_distribution_data.py "$PKG_ROOT/code/" 2>/dev/null || true
cp -a scripts_py/plot_squad2_distribution_figures.py "$PKG_ROOT/code/" 2>/dev/null || true
cp -a scripts/133_extract_squad2_distribution_data.sh "$PKG_ROOT/code/" 2>/dev/null || true
cp -a scripts/134_plot_squad2_distribution_figures.sh "$PKG_ROOT/code/" 2>/dev/null || true
cat > "$PKG_ROOT/README.md" <<'EOF'
# SQuAD2 Distribution Diagnostic Package

This package contains compact derived CSVs and figure files for the SQuAD2 answerability-distribution diagnostic. It intentionally excludes raw prediction JSONL files, model checkpoints, caches, and private credentials.

Regenerate the package from the main repository with:

```bash
bash scripts/133_extract_squad2_distribution_data.sh
bash scripts/134_plot_squad2_distribution_figures.sh
bash scripts/135_bundle_squad2_distribution_package.sh
```
EOF

find "$PKG_ROOT" -type f | sort > "$PKG_ROOT/manifests/file_list.txt"
find "$PKG_ROOT/figures" -type f \( -name "*.pdf" -o -name "*.png" \) | sort > "$PKG_ROOT/manifests/figure_files.txt" || true
find "$PKG_ROOT/data" -type f -name "*.csv" | sort > "$PKG_ROOT/manifests/csv_files.txt" || true

# Safety check: this package should not contain sample JSONL predictions, model caches, checkpoints, or secrets.
if find "$PKG_ROOT" | grep -Ei "hf_cache|quantized|token|private|\.jsonl|\.lock|\.incomplete"; then
  echo "[bundle_error] sensitive or unintended files detected" >&2
  exit 1
fi

du -sh "$PKG_ROOT" > "$PKG_ROOT/manifests/package_size.txt"

ARCHIVE="$BUNDLE_BASE/dpq_squad2_distribution_package_${STAMP}.tar.gz"
tar -czf "$ARCHIVE" -C "$BUNDLE_BASE" "$(basename "$PKG_ROOT")"
ls -lh "$ARCHIVE"
echo "[bundle_done] $ARCHIVE"
