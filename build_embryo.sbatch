#!/bin/bash
#SBATCH --job-name=embryo_build
#SBATCH --output=embryo_build_%j.output.txt
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem=96G
# Builds the nc14 embryo maps (Batut et al., GSE171396, yw WT1 + WT2) at 800 bp (for Chiron3D) and 1 kb
# (only for the check against Chimaera's published arrays), balanced exactly like the larval map
# (cooler defaults: ignore_diags 2, mad_max 5, min_nnz 10, cis+trans).
set -e
source ~/.bashrc
conda activate chiron
D=/cluster/work/boeva/wangyiz/chim_rawdata/chim_rawdata
cd /cluster/work/boeva/wangyiz/Chiron3D
echo "JOB STARTED $(date)"

# 1. merge the two replicates at their native 100 bp, then coarsen
cooler merge $D/WT12.100.cool $D/GSM5224834_WT1.cool $D/GSM5224835_WT2.cool
cooler coarsen -k 8  -p 8 -o data/embryo_yw.800.cool  $D/WT12.100.cool
cooler coarsen -k 10 -p 8 -o data/embryo_yw.1000.cool $D/WT12.100.cool

# 2. balance (same settings as the larval map)
cooler balance -p 8 data/embryo_yw.800.cool
cooler balance -p 8 data/embryo_yw.1000.cool

# 3. sanity
for f in data/embryo_yw.800.cool data/embryo_yw.1000.cool; do
  echo "== $f"; cooler info $f | grep -E '"bin-size"|"nbins"|"sum"'
  python3 -c "
import cooler, numpy as np
c = cooler.Cooler('$f'); w = c.bins()[:]['weight']
main = c.bins()[:]['chrom'].isin(['chr2L','chr2R','chr3L','chr3R','chr4','chrX'])
print('good bins on chr2L..chrX:', round(float(np.isfinite(w[main]).mean()), 3))"
done
echo "JOB ENDED $(date)"