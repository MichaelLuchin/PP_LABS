#!/bin/bash -l
#SBATCH --job-name=lab6_saxpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:tesla:2
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=lab6_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f main.cu && -f ../main.cu ]]; then
    cd ..
fi

module load intel/icc18
module load cuda/8.0
hostname
uname -sr
LC_ALL=C lscpu
grep MemTotal /proc/meminfo
nvcc --version
g++ --version

make -B
./lab6_saxpy
