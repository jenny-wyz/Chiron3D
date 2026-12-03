#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=eval_v7r
#SBATCH --output=eval_v7r_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --mem=128G

# Evaluates the three v7r arms on chrX (test) and chr3R (training chromosome), prints band tables next to s80,
# then the training curves (newest run per folder only).

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800
declare -A CKPT=(
  [recipe]=checkpoints_dcnn_v7_recipe/models/epoch=39-step=3280.ckpt
  [rc]=checkpoints_dcnn_v7_rc/models/epoch=45-step=3772.ckpt
  [reg]=checkpoints_dcnn_v7_reg/models/epoch=56-step=4674-v2.ckpt
)

echo "JOB STARTED $(date)"

for ARM in recipe rc reg; do
  for CHROM in chrX chr3R; do
    python3 -m src.models.evaluation.evaluation \
      --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
      --cool-file $COOL --genomic-feature UNUSED --num-genom-feat 0 \
      --ckpt-path ${CKPT[$ARM]} --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
      --test-chroms $CHROM --dump-matrices dump_dcnn_v7r_${ARM}_${CHROM} 2>&1 | grep -E "MSE|Pearson|Spearman|\[eval\] (balance|checkpoint)"
    echo "--- bands v7r_$ARM $CHROM ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v7r_${ARM}_${CHROM}
  done
done
echo "--- bands s80 chrX (reference) ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v4c_s80_chrX
echo "--- training curves ---"
python3 scripts/curves.py checkpoints_dcnn_v7_recipe checkpoints_dcnn_v7_rc checkpoints_dcnn_v7_reg

echo "JOB ENDED $(date)"
