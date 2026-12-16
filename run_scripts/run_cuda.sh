#!/bin/bash -l
#SBATCH --job-name=lab4_cuda
#SBATCH --nodes=1 --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=lab4_cuda_%j.out

set -e

cd "${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")/..}"
if [[ ! -f kernel_cuda.cu && -f ../kernel_cuda.cu ]]; then
    cd ..
fi

module load intel/icc18
module load cuda/8.0

if ! command -v nvcc >/dev/null 2>&1; then
    printf 'nvcc is unavailable after loading cuda/8.0 on %s.\n' "${HOSTNAME:-the compute node}" >&2
    exit 127
fi

make -B
./lab4_cuda
