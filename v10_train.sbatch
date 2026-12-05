#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:4
#SBATCH --job-name=dcnn_v10
#SBATCH --output=dcnn_v10_%x_%j.output.txt
#SBATCH --cpus-per-task=16
#SBATCH --time=0-20:00:00
#SBATCH --mem=128G

# v10 = v9_max (v7r_rc recipe + pretrained GroupNorm trunk fixed for 3 epochs + max pooling), changing ONE thing:
#   shift : random window positions. Each training window is moved by up to +-81 bins (+-64.8 kb) every time
#           it is drawn. Windows are 163 bins apart, so every position of the training chromosomes can be a
#           window start (v9_max: +-9 bins = +-7.2 kb).
#   seed2 : nothing changed except the random seed (2078 instead of 2077). Shows how much two identical runs
#           differ, which is the yardstick for every other comparison.
# Usage:  sbatch --job-name=v10_shift v10_train.sbatch shift
ARM=${1:?arm: shift | seed2}
TRUNK=checkpoints_trunk_pretrain/p1_gn/trunk_best.pt
BASE="--trunk-ckpt $TRUNK --freeze-trunk-epochs 3 --pool max"
case "$ARM" in
  shift) SEED=2077; EXTRA="$BASE --shift-bins 81" ;;
  seed2) SEED=2078; EXTRA="$BASE" ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date) on $(hostname), arm=$ARM seed=$SEED extra='$EXTRA'"
[ -f "$TRUNK" ] || { echo "[STOP] missing $TRUNK"; exit 1; }

python3 -m src.models.training.train \
  --seed $SEED \
  --save_path checkpoints_dcnn_v10_${ARM} \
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
