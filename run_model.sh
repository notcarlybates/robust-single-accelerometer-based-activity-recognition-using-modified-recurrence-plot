#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/bates.car/jobs/resnet_har/%j/job_%j.out
#SBATCH --error=/scratch/bates.car/jobs/resnet_har/%j/job_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# Navigate to repo
cd /home/bates.car/github/robust-single-accelerometer-based-activity-recognition-using-modified-recurrence-plot

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"

# Load CUDA
module load cuda/11.8
echo "CUDA loaded"

# Activate venv
source .venv/bin/activate
echo "Virtual environment activated"

# Verify
echo "=== Environment Check ==="
which python
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
nvidia-smi

echo "=== Running Script ==="
python Model/ResNet.py

echo "=== Finished at $(date) ==="