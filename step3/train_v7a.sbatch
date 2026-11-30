#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:4
#SBATCH --job-name=dcnn_v7a
#SBATCH --output=dcnn_v7a_%j.output.txt
#SBATCH --cpus-per-task=16
#SBATCH --time=0-24:00:00
#SBATCH --mem=128G

# v7a = v4c_s80 + TAD head.  Submit from the repo root:   sbatch step3/train_v7a.sbatch [tad_weight]
W=${1:-5}                                   # weight of the TAD loss (default 5)
TAG=v7a_w${W}

cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date) on $(hostname), tad_weight=$W"

# stop early with a clear message if an input is missing (symlink them from the old repo's data/ if so)
for f in data/windows_dm6_C523200_f1024.bed data/dmel_chromosomes data/expected_log_800_bal.npy \
         data/bad_bins_800_bal.npz data/dist_weights_800_band54_s80.npy src/models/model/tad_head.py; do
  [ -e "$f" ] || { echo "MISSING: $f"; exit 1; }
done

# identical to v4c_s80 except the three --tad-* flags and --save_path
python3 -m src.models.training.train \
  --seed 2077 \
  --save_path checkpoints_dcnn_${TAG} \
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
  --tad-radii 8000 4000 --tad-weight ${W}

echo "JOB ENDED $(date)"
