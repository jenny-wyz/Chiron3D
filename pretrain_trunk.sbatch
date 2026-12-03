#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=trunk_pretrain
#SBATCH --output=trunk_pretrain.output.txt
#SBATCH --time=24:00:00
#SBATCH --mem=64G

# USAGE: sbatch pretrain_trunk.sbatch

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

OUT=checkpoints_trunk_pretrain/p1
RESUME=""
if [ -f "$OUT/last.pt" ]; then RESUME="--resume"; fi   # re-submitting continues the same run

echo "JOB STARTED $(date)"

python3 scripts/pretrain_trunk.py \
  --fasta  /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
  --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb_s200.npz \
  --out    $OUT $RESUME

echo "JOB ENDED $(date)"