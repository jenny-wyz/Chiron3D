#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=probe_v9
#SBATCH --output=probe_%x_%j.output.txt
#SBATCH --time=02:00:00
#SBATCH --mem=64G

# ChIP probe (step0e) on one trunk. Usage:  sbatch --job-name=probe_v9_mean v9_probe.sbatch v9_mean
#   pre_gn       : the stage-1 GroupNorm trunk, fed 525,248 bp inputs like Chiron3D (2 kb score was 0.688)
#   v7r_rc       : baseline trunk, trained from scratch on Micro-C
#   v9_mean / v9_max / v9_max_scratch : trunks after v9 Micro-C training
ARM=${1:?arm: pre_gn | v7r_rc | v9_mean | v9_max | v9_max_scratch}
case "$ARM" in
  pre_gn)         CK=checkpoints_trunk_pretrain/p1_gn/trunk_best.pt ;;
  v7r_rc)         CK=checkpoints_dcnn_v7_rc/models/epoch=45-step=3772.ckpt ;;
  v9_mean)        CK=checkpoints_dcnn_v9_mean/models/epoch=31-step=2624.ckpt ;;
  v9_max)         CK=checkpoints_dcnn_v9_max/models/epoch=20-step=1722.ckpt ;;
  v9_max_scratch) CK=checkpoints_dcnn_v9_max_scratch/models/epoch=36-step=3034.ckpt ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
echo "JOB STARTED $(date), arm=$ARM ckpt=$CK"
[ -f "$CK" ] || { echo "[STOP] missing $CK"; exit 1; }

python3 scripts/step0e_chip_probe.py \
  --ckpt "$CK" \
  --fasta /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
  --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb.npz \
  --out results/step0e/$ARM

echo "JOB ENDED $(date)"
