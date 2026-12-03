#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=step0e_probe
#SBATCH --output=step0e_probe_v6amax.output.txt
#SBATCH --time=01:00:00
#SBATCH --mem=64G

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron

echo "JOB STARTED $(date)"

python3 scripts/step0e_chip_probe.py \
  --ckpt "checkpoints_dcnn_v6a_max/models/epoch=36-step=3034.ckpt" \
  --fasta /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
  --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb.npz \
  --out results/step0e/v6amax

echo "JOB ENDED $(date)"