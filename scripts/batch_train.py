"""Run all optimized training configurations sequentially on Apple Silicon (M2 Pro)."""

import os
import subprocess
import time
from pathlib import Path

# All optimized configurations to run
CONFIGS_DIR = Path("configs/optimized")
CONFIGS = [
    "isic2019_mobilenetv2_mps.yaml",
    "isic2019_vgg16_mps.yaml",
    "ham10000_resnet18_mps.yaml",
    "ham10000_mobilenetv2_mps.yaml",
    "ham10000_vgg16_mps.yaml",
    "derm12345_resnet18_mps.yaml",
    "derm12345_mobilenetv2_mps.yaml",
    "derm12345_vgg16_mps.yaml",
]

def run_training(config_file):
    # Check if this model is already trained or in progress
    output_dir = Path("outputs") / config_file.replace(".yaml", "")
    if (output_dir / "best_model.pt").exists():
        print(f"⏩ SKIPPING: {config_file} (Found existing checkpoint)")
        return

    print(f"\n" + "="*50)
    print(f"🚀 STARTING: {config_file}")
    print("="*50)
    
    cmd = [
        ".venv/bin/python3", "-m", "comp472_cnn.cli.train_mps",
        "--config", str(CONFIGS_DIR / config_file)
    ]
    
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    start_time = time.time()
    try:
        process = subprocess.run(cmd, env=env, check=True)
        duration = time.time() - start_time
        print(f"✅ SUCCESS: {config_file} (Duration: {duration/60:.2f} mins)")
    except subprocess.CalledProcessError as e:
        print(f"❌ FAILED: {config_file}")
        print(e)

if __name__ == "__main__":
    # Wait for the first one to finish or just start from the next one
    # Currently, pilot 8ab665c2 is already running.
    # We should skip it or wait.
    
    print("Starting batch training for optimized models...")
    for cfg in CONFIGS:
        # Check if already running or skip
        print(f"Waiting to launch {cfg}...")
        run_training(cfg)
    
    print("\n🎉 ALL TRAINING COMPLETE.")
