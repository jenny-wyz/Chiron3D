#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=eval_v10
#SBATCH --output=eval_v10_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --mem=128G

# Evaluates the v10 arms on chrX (test), chr2L (validation autosome) and chr3R (training chromosome),
# with v9_max next to them. The best checkpoint of each arm is found automatically.

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800
echo "JOB STARTED $(date)"

declare -A CKPT
for ARM in shift seed2; do
  mapfile -t found < <(ls checkpoints_dcnn_v10_${ARM}/models/epoch=*.ckpt 2>/dev/null)
  if [ "${#found[@]}" -ne 1 ]; then
    echo "[STOP] expected exactly 1 best checkpoint in checkpoints_dcnn_v10_${ARM}/models, found ${#found[@]}:"
    printf '   %s\n' "${found[@]}"
    echo "   keep only the one named in the training output ('Best checkpoint ... is:') or edit this file."
    exit 1
  fi
  CKPT[$ARM]="${found[0]}"; echo "[ckpt] $ARM: ${CKPT[$ARM]}"
done

for ARM in shift seed2; do
  for CHROM in chrX chr2L chr3R; do
    python3 -m src.models.evaluation.evaluation \
      --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
      --cool-file $COOL --genomic-feature UNUSED --num-genom-feat 0 \
      --ckpt-path "${CKPT[$ARM]}" --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
      --test-chroms $CHROM --dump-matrices dump_dcnn_v10_${ARM}_${CHROM} 2>&1 | grep -E "MSE|Pearson|Spearman|\[eval\] (balance|checkpoint)"
    echo "--- bands v10_$ARM $CHROM ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v10_${ARM}_${CHROM}
  done
done
for CHROM in chrX chr2L chr3R; do
  if [ -f dump_dcnn_v9_max_${CHROM}/matrices_${CHROM}.npz ]; then
    echo "--- bands v9_max $CHROM (reference) ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v9_max_${CHROM}
  fi
done
echo "--- training curves ---"
python3 scripts/curves.py checkpoints_dcnn_v9_max checkpoints_dcnn_v10_shift checkpoints_dcnn_v10_seed2
echo "JOB ENDED $(date)"
