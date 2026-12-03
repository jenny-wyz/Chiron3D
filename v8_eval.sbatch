#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --job-name=eval_v8
#SBATCH --output=eval_v8_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --mem=128G

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
CKPT=checkpoints_dcnn_v8_embryo_w1.0/models/epoch=20-step=1722.ckpt
COOL=/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800

for CHROM in chrX chr3R; do
  python3 -m src.models.evaluation.evaluation \
    --regions-file data/windows_dm6_C523200_f1024.bed --fasta-dir data/dmel_chromosomes \
    --cool-file $COOL --genomic-feature UNUSED --num-genom-feat 0 \
    --ckpt-path $CKPT --resolution 800 --n-bins 654 --trunk dcnn --flank 1024 \
    --test-chroms $CHROM --dump-matrices dump_dcnn_v8_w1_$CHROM
  echo "--- bands v8 $CHROM ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v8_w1_$CHROM
done
echo "--- bands s80 chrX (reference) ---"; python3 scripts/eval_bands_masked.py dump_dcnn_v4c_s80_chrX

echo "--- training curves ---"
python3 scripts/curves.py checkpoints_dcnn_v4c_s80 checkpoints_dcnn_v8_embryo_w1.0
python3 -c "
import pandas as pd, glob
f = sorted(glob.glob('checkpoints_dcnn_v8_embryo_w1.0/csv/**/metrics.csv', recursive=True))[0]
d = pd.read_csv(f)
cols = [c for c in ('val_loss', 'val_aux_loss') if c in d.columns]
print(d.groupby('epoch')[cols].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else float('nan')).to_string())"