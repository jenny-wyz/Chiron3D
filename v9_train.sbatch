#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:4
#SBATCH --job-name=dcnn_v9
#SBATCH --output=dcnn_v9_%x_%j.output.txt
#SBATCH --cpus-per-task=16
#SBATCH --time=0-15:00:00
#SBATCH --mem=128G

# v9 = v7r_rc (the baseline: s80 + v7 recipe + reverse complement), changing ONLY what is listed:
#   mean        : + pretrained trunk (GroupNorm), trunk fixed for 3 epochs      -> the clean test of pretraining
#   max         : + pretrained trunk, fixed for 3 epochs, + --pool max          -> pretraining with the matching pooling
#   max_scratch : + --pool max, NO pretrained trunk                             -> control for the max arm
# Usage:  sbatch --job-name=v9_mean v9_train.sbatch mean
ARM=${1:?arm: mean | max | max_scratch}
TRUNK=checkpoints_trunk_pretrain/p1_gn/trunk_best.pt
case "$ARM" in
  mean)        EXTRA="--trunk-ckpt $TRUNK --freeze-trunk-epochs 3" ;;
  max)         EXTRA="--trunk-ckpt $TRUNK --freeze-trunk-epochs 3 --pool max" ;;
  max_scratch) EXTRA="--pool max" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date) on $(hostname), arm=$ARM extra='$EXTRA'"

python3 -m src.models.training.train \
  --seed 2077 \
  --save_path checkpoints_dcnn_v9_${ARM} \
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
  --use-aug \
  $EXTRA

echo "JOB ENDED $(date)"
