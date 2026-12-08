## 1. Set Up the Environment

```bash
conda create -n bridgeremoval python=3.12 pip -y
conda activate bridgeremoval
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 2. Download Model Weights

Download the VAE, UMT5 encoder, and tokenizer from the official Wan2.1-Fun-V1.1-1.3B-InP model repository. Place them in `base_model/` next to the inference script, preserving the `google/umt5-xxl/` directory structure. [Official Wan 1.3B model files](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/tree/main)

```text
base_model/
├── Wan2.1_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── google/
    └── umt5-xxl/
```

## 3. Download Benchmark Data

Download `BridgeRemoval-Bench.csv` and place it next to `BridgeRemoval_inference.py`. [Download the CSV](https://huggingface.co/datasets/zijielou/BridgeRemoval-Bench/resolve/main/BridgeRemoval-Bench.csv)

Download the original videos from `videos/` and their corresponding mask videos from `masks/`. Keep the original filenames and place the files in the directories shown below. [BridgeRemoval-Bench dataset](https://huggingface.co/datasets/zijielou/BridgeRemoval-Bench)

```text
BridgeRemoval/
├── BridgeRemoval_inference.py
├── BridgeRemoval-Bench.csv
└── BridgeRemoval-Bench/
    ├── BridgeRemoal-Bench-videos/
    │   └── stock_videos_01.mp4
    └── BridgeRemoal-Bench-masks/
        └── stock_videos_01.mp4
```

## 4. Run Inference

Run inference on the first row of the CSV to check that it produces an output. Remove `--limit 1` to process the entire CSV.

```bash
python BridgeRemoval_inference.py \
  --csv ./BridgeRemoval-Bench.csv \
  --data-root ./BridgeRemoval-Bench \
  --base-model-dir ./base_model \
  --output-dir ./results \
  --limit 1
```
