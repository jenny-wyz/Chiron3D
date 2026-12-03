#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:4
#SBATCH --job-name=dcnn_v8
#SBATCH --output=dcnn_v8_%j.output.txt
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --mem=128G

# v8 = v4c_s80 + embryo nc14 (Batut et al., GSE171396, WT1+WT2) as a second target on decoder channel 1.
# Everything else identical to s80. val_loss (checkpoint selection, early stopping, LR schedule) = larval part only.

W=${1:-1.0}            # embryo loss weight; usage: sbatch train_v8.sbatch 1.0

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date) on $(hostname), aux weight $W"

python3 -m src.models.training.train \
  --seed 2077 \
  --save_path checkpoints_dcnn_v8_embryo_w${W} \
  --regions-file data/windows_dm6_C523200_f1024.bed \
  --fasta-dir data/dmel_chromosomes \
  --cool-file /cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800 \
  --resolution 800 --n-bins 654 \
  --trunk dcnn --flank 1024 \
  --num-genom-feat 0 --accum 2 \
  --patience 25 --max-epochs 150 --save-top-n 1 \
  --num-gpu 4 --batch-size 4 --ddp-disabled --num-workers 16 \
  --balance --matrix-scale 2621.2 \
  --oe-target \
  --dist-weight-file data/dist_weights_800_band54_s80.npy \
  --aux-cool data/embryo_yw.800.cool \
  --aux-matrix-scale 3579.5 \
  --aux-expected-file data/expected_log_800_bal_embryo.npy \
  --aux-bad-bins-file data/bad_bins_800_bal_embryo.npz \
  --aux-weight $W

echo "JOB ENDED $(date)"