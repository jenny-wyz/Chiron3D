#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=eval_v9
#SBATCH --output=eval_v9_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --mem=128G

# Same evaluation as v7r_eval.sbatch, for the three v9 arms: chrX (test) and chr3R (training chromosome),
# band tables, then v7r_rc as the reference (its dumps already exist) and the training curves.

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800
declare -A CKPT=(
  [mean]=checkpoints_dcnn_v9_mean/models/epoch=31-step=2624.ckpt
  [max]=checkpoints_dcnn_v9_max/models/epoch=20-step=1722.ckpt
  [max_scratch]=checkpoints_dcnn_v9_max_scratch/models/epoch=36-step=3034.ckpt
)

echo "JOB STARTED $(date)"
for ARM in mean max max_scratch; do
  [ -f "${CKPT[$ARM]}" ] || { echo "[STOP] missing checkpoint ${CKPT[$ARM]}"; exit 1; }
done

for ARM in mean max max_scratch; do
  for CHROM in chrX chr3R; do
    python3 -m src.models.evaluation.evaluation \
      --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
      --cool-file $COOL --genomic-feature UNUSED --num-genom-feat 0 \
      --ckpt-path ${CKPT[$ARM]} --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
      --test-chroms $CHROM --dump-matrices dump_dcnn_v9_${ARM}_${CHROM} 2>&1 | grep -E "MSE|Pearson|Spearman|\[eval\] (balance|checkpoint)"
    echo "--- bands v9_$ARM $CHROM ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v9_${ARM}_${CHROM}
  done
done
for CHROM in chrX chr3R; do
  echo "--- bands v7r_rc $CHROM (reference) ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v7r_rc_${CHROM}
done
echo "--- training curves ---"
python3 scripts/curves.py checkpoints_dcnn_v7_rc checkpoints_dcnn_v9_mean checkpoints_dcnn_v9_max checkpoints_dcnn_v9_max_scratch

echo "JOB ENDED $(date)"
