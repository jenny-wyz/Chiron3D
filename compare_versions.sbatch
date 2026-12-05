#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --output=compare_%j.output.txt
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mem=64G

cd /cluster/work/boeva/wangyiz/Chiron3D
source ~/.bashrc
conda activate chiron
python3 scripts/compare_versions.py \
  --version v4b=dump_dcnn_v4b \
  --version s80=dump_dcnn_v4c_s80 \
  --version v6a_max=dump_dcnn_v6a_max \
  --version v5a=dump_dcnn_v5a_fix \
  --version v8=dump_dcnn_v8_w1

# check output: path/