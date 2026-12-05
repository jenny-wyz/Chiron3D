#!/bin/bash
#SBATCH --job-name=fill_table
#SBATCH --output=fill_table.output.txt
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --mem=64G

# USAGE: sbatch fill_table.sbatch

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
set -u
GT=data/TableS3_boundaries.xlsx
CHROM=chrX
mkdir -p results/versions

# ---- 1. EDIT THIS LIST: tag=dump_directory (missing directories are skipped, nothing breaks) ----
DUMPS=(
  borzoi=dump_borzoi_f1024
  v1=dump_dcnn
  v2=dump_dcnn_v2
  v4a=dump_dcnn_v4a
  v4b=dump_dcnn_v4b_chrX
  v4c_s50=dump_dcnn_v4c_s50_chrX
  v4c_s80=dump_dcnn_v4c_s80_chrX
  v4c_s95=dump_dcnn_v4c_s95_chrX
  v5a=dump_dcnn_v5a_fix_chrX
  v6a_max=dump_dcnn_v6a_max_chrX
  v6a_meanmax=dump_dcnn_v6a_meanmax_chrX
  v6b_std=dump_dcnn_v6b_std_chrX
  v6b_slim=dump_dcnn_v6b_slim_chrX
  v7a_w2=dump_dcnn_v7a_w2_chrX
  v7a_w5=dump_dcnn_v7a_w5_chrX
  v7a_w10=dump_dcnn_v7a_w10_chrX
  v8=dump_dcnn_v8_w1_chrX
  v7r_recipe=dump_dcnn_v7r_recipe_chrX
  v7r_rc=dump_dcnn_v7r_rc_chrX
  v7r_reg=dump_dcnn_v7r_reg_chrX
  v9_mean=dump_dcnn_v9_mean_chrX
  v9_max=dump_dcnn_v9_max_chrX
  v9_max_scratch=dump_dcnn_v9_max_scratch_chrX
)
# ---------------------------------------------------------------------------------------------------

echo "JOB STARTED $(date)"
PRESENT=()
for kv in "${DUMPS[@]}"; do
  tag=${kv%%=*}; dir=${kv#*=}
  if [ -f "$dir/matrices_${CHROM}.npz" ]; then PRESENT+=("$kv"); echo "[found]   $tag  $dir"
  else echo "[missing] $tag  $dir  (no $dir/matrices_${CHROM}.npz)"; fi
done

echo; echo "===== 1. map metrics (MSE, insulation r, pooled map r, band skill) on $CHROM ====="
python3 scripts/version_metrics.py $(for kv in "${PRESENT[@]}"; do echo "${kv#*=}"; done) \
  --chrom $CHROM --out results/versions/map_metrics_${CHROM}.tsv

echo; echo "===== 2. TAD metrics (IS_Pearson, F1, depth) on the predicted maps ====="
for kv in "${PRESENT[@]}"; do
  tag=${kv%%=*}; dir=${kv#*=}
  python3 scripts/tad_eval.py --chiron-dump "$dir" --tag "$tag" --gt $GT --chroms $CHROM \
    --out results/versions/tad_${tag} --no-plots > results/versions/tad_${tag}.log 2>&1 \
    && echo "[ok]   tad_eval $tag" || echo "[FAIL] tad_eval $tag  (see results/versions/tad_${tag}.log)"
done

echo; echo "===== 3. TAD head tracks (v7a only) ====="
for kv in "${PRESENT[@]}"; do
  tag=${kv%%=*}; dir=${kv#*=}
  case "$tag" in v7a*)
    python3 scripts/tad_eval.py --chiron-dump "$dir" --tag "${tag}_head" --head --gt $GT --chroms $CHROM \
      --out results/versions/tad_${tag}_head --no-plots > results/versions/tad_${tag}_head.log 2>&1 \
      && echo "[ok]   tad_eval --head $tag" || echo "[FAIL] tad_eval --head $tag  (see results/versions/tad_${tag}_head.log)";;
  esac
done

echo; echo "===== 4. one table (8 kb headline radius) ====="
python3 scripts/tad_table.py results/versions/tad_*/tad_summary.json --radius 8000 --chrom $CHROM \
  --out results/versions/tad_table_${CHROM}_8kb.md
cat results/versions/tad_table_${CHROM}_8kb.md
echo; cat results/versions/map_metrics_${CHROM}.tsv
echo "JOB ENDED $(date)"