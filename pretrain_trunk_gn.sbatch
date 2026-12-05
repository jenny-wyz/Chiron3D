#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=trunk_pretrain_gn
#SBATCH --output=trunk_pretrain_gn.output.txt
#SBATCH --time=24:00:00
#SBATCH --mem=64G

# USAGE: sbatch pretrain_trunk_gn.sbatch

# Stage 1 with GroupNorm in the trunk = matches the v7 recipe (--trunk-norm gn) of the v7r_rc baseline.
cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

echo "JOB STARTED $(date)"

OUT=checkpoints_trunk_pretrain/p1_gn
RESUME=""
if [ -f "$OUT/last.pt" ]; then RESUME="--resume"; fi   # re-submitting continues the same run

python3 scripts/pretrain_trunk.py \
  --trunk-norm gn \
  --fasta  /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
  --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb_s200.npz \
  --out    $OUT $RESUME

echo "JOB ENDED $(date)"
