#!/bin/bash
#SBATCH --job-name=modes_training       
#SBATCH --output=/home/apxye/multimodal/ID3/logs/%x_%j.out 
#SBATCH --error=/home/apxye/multimodal/ID3/logs/%x_%j.err       
#SBATCH --partition=debug     
#SBATCH --gres=gpu:1                   
#SBATCH --cpus-per-task=8             
#SBATCH --mem=32G                      
#SBATCH --time=24:00:00              

# Bricht das Skript sofort ab, wenn ein Befehl fehlschlägt
set -e

# Log-Verzeichnis erstellen, falls es noch nicht existiert
mkdir -p logs

echo "Job gestartet auf Node: $(hostname)"
echo "Aktuelles Verzeichnis: $(pwd)"
uv sync

echo "Starte main.py..."
uv run python -u main.py \
    --data_dir "/home/apxye/multimodal/ID3/m3di" \
    --cache_path "/home/apxye/multimodal/ID3/cache/" \
    --config_path "/home/apxye/multimodal/ID3/exp/l1l2/5epoch/nomask/" 
