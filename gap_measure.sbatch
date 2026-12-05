#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=gap_measure
#SBATCH --output=gap_measure_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --mem=128G

# Three measurements of the train-vs-test gap, for the baseline (v7r_rc) and the best model (v9_max):
#   1. evaluate both on chr2L (an autosome whose DNA never trained the weights)
#   2. replicate ceiling of the band skill on chr3R / chr2L / chrX, and the share of it each model reaches
#   3. test-time averaging of the 4 overlapping window predictions (step 0a)

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800
H1=data/lbm.800.h1.cool          # half-split coolers (replicate_ceiling.py split), must be balanced
H2=data/lbm.800.h2.cool
declare -A CKPT=(
  [v7r_rc]=checkpoints_dcnn_v7_rc/models/epoch=45-step=3772.ckpt
  [v9_max]=checkpoints_dcnn_v9_max/models/epoch=20-step=1722.ckpt
)

echo "JOB STARTED $(date)"
for f in "$H1" "$H2" "${CKPT[v7r_rc]}" "${CKPT[v9_max]}" scripts/gap_ceiling.py scripts/step0a_tta.py; do
  [ -e "$f" ] || { echo "[STOP] missing $f"; exit 1; }
done
for T in v7r_rc v9_max; do for C in chrX chr3R; do
  [ -f dump_dcnn_${T}_${C}/matrices_${C}.npz ] || { echo "[STOP] missing dump_dcnn_${T}_${C}"; exit 1; }
done; done

echo; echo "===== 1. evaluation on chr2L ====="
for T in v7r_rc v9_max; do
  python3 -m src.models.evaluation.evaluation \
    --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
    --cool-file $COOL --genomic-feature UNUSED --num-genom-feat 0 \
    --ckpt-path ${CKPT[$T]} --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
    --test-chroms chr2L --dump-matrices dump_dcnn_${T}_chr2L 2>&1 | grep -E "MSE|Pearson|Spearman|\[eval\] (balance|checkpoint)"
  echo "--- bands $T chr2L ---"; python3 scripts/eval_bands_masked.py dump_dcnn_${T}_chr2L
done

echo; echo "===== 2. replicate ceiling and share of ceiling ====="
python3 scripts/gap_ceiling.py --cool1 $H1 --cool2 $H2 \
  --model v7r_rc=dump_dcnn_v7r_rc --model v9_max=dump_dcnn_v9_max \
  --chroms chr3R chr2L chrX --out results/gap

echo; echo "===== 3. test-time averaging of overlapping windows ====="
for T in v7r_rc v9_max; do for C in chrX chr2L; do
  echo "--- $T $C ---"; python3 scripts/step0a_tta.py dump_dcnn_${T}_${C} --out results/gap/tta_${T}_${C}.json
done; done

echo "JOB ENDED $(date)"
