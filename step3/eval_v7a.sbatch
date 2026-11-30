#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=eval_v7a
#SBATCH --output=eval_v7a_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --mem=128G

# Submit from the repo root:
#   sbatch step3/eval_v7a.sbatch v7a_w5 checkpoints_dcnn_v7a_w5/models/epoch=XX-step=YYYY.ckpt
TAG=${1:?tag, e.g. v7a_w5}
CKPT=${2:?checkpoint path}
COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800
GT=data/TableS3_boundaries.xlsx; [ -e data/TableS3_boundaries.tsv ] && GT=data/TableS3_boundaries.tsv

cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
conda activate chiron
mkdir -p results/tad
echo "JOB STARTED $(date) tag=$TAG ckpt=$CKPT"

for CHROM in chrX chr3R chr2L; do          # chrX = held out (result); chr3R = training chr (memorisation check); chr2L = validation (pick w)
  DUMP=dump_dcnn_${TAG}_${CHROM}
  python3 -m src.models.evaluation.evaluation \
    --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
    --cool-file "$COOL" --genomic-feature UNUSED --num-genom-feat 0 \
    --ckpt-path "$CKPT" --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
    --test-chroms $CHROM --dump-matrices $DUMP
  echo "--- bands $TAG $CHROM (map quality; compare with v4c_s80) ---"
  python3 scripts/eval_bands_masked.py $DUMP
  echo "--- TAD metrics from the predicted MAP ---"
  python3 scripts/tad_eval.py --chiron-dump $DUMP --tag chiron_${TAG}_map  --gt $GT --out results/tad/chiron_${TAG}_map_${CHROM}
  echo "--- TAD metrics from the HEAD track ---"
  python3 scripts/tad_eval.py --chiron-dump $DUMP --tag chiron_${TAG}_head --gt $GT --out results/tad/chiron_${TAG}_head_${CHROM} --head
done

echo "===== chrX table, all models ====="
python3 scripts/tad_table.py results/tad/*/tad_summary.json --radius 8000 --chrom chrX --out results/tad/table_chrX_r8000.md
python3 scripts/tad_table.py results/tad/*/tad_summary.json --radius 4000 --chrom chrX --out results/tad/table_chrX_r4000.md
echo "JOB ENDED $(date)"
