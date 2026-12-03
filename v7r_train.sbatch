#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:4
#SBATCH --job-name=dcnn_v7r
#SBATCH --output=dcnn_v7r_%x_%j.output.txt
#SBATCH --cpus-per-task=16
#SBATCH --time=0-20:00:00
#SBATCH --mem=128G

# All arms = v4c_s80 (ICE, O/E, 80 % near-diagonal loss weights, seed 2077) + the v7 recipe:
#   GroupNorm in the trunk, warmup + cosine LR over exactly 60 epochs, no early stopping.
#   recipe : nothing else                     -> is the recipe alone better/more stable than s80?
#   rc     : + reverse-complement augmentation -> v5a on the clean recipe
#   reg    : + reverse complement + weight decay 0.05 + shift +-81 bins
# Usage:  sbatch --job-name=v7_recipe train_v7.sbatch recipe
ARM=${1:?arm: recipe | rc | reg}
case "$ARM" in
  recipe) EXTRA="" ;;
  rc)     EXTRA="--use-aug" ;;
  reg)    EXTRA="--use-aug --weight-decay 0.05 --shift-bins 81" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date) on $(hostname), arm=$ARM extra='$EXTRA'"

python3 -m src.models.training.train \
  --seed 2077 \
  --save_path checkpoints_dcnn_v7_${ARM} \
  --regions-file data/windows_dm6_C523200_f1024.bed \
  --fasta-dir data/dmel_chromosomes \
  --cool-file /cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800 \
  --resolution 800 --n-bins 654 \
  --trunk dcnn --flank 1024 \
  --num-genom-feat 0 --accum 2 \
  --save-top-n 1 \
  --num-gpu 4 --batch-size 4 --ddp-disabled --num-workers 16 \
  --balance --matrix-scale 2621.2 \
  --oe-target \
  --dist-weight-file data/dist_weights_800_band54_s80.npy \
  --trunk-norm gn --sched cosine --warmup-epochs 2 --max-epochs 60 --patience 60 \
  $EXTRA

echo "JOB ENDED $(date)"
