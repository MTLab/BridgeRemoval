# [ICML'26] Learning Stochastic Bridges for Video Object Removal via Video-to-Video Translation

<h3 align="center">
  <a href="https://bridgeremoval.github.io/">🌐 Project Page</a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2601.12066">📄 Paper</a>
  &nbsp;·&nbsp;
  <a href="https://github.com/MTLab/BridgeRemoval">💻 Code</a>
</h3>

<h3 align="center">
  <a href="https://huggingface.co/zijielou/BridgeRemoval">🤗 Model</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/zijielou/BridgeRemoval-Bench">🤗 BridgeRemoval-Bench</a>
</h3>

## Framework
<p align="center">
  <img src="assets/network.png" width="100%">
</p>

## Environment Setup

```bash
conda create -n bridgeremoval python=3.12 pip -y
conda activate bridgeremoval
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Download Model Weights

Download the VAE, UMT5 encoder, and tokenizer from the official Wan2.1-Fun-V1.1-1.3B-InP model repository. Place them in `base_model/` next to the inference script, preserving the `google/umt5-xxl/` directory structure. [Official Wan 1.3B model files](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/tree/main)

```text
base_model/
├── Wan2.1_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── google/
    └── umt5-xxl/
```

## Download Benchmark Data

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

## Run Inference

Run inference on the first row of the CSV to check that it produces an output. Remove `--limit 1` to process the entire CSV.

```bash
python BridgeRemoval_inference.py \
  --csv ./BridgeRemoval-Bench.csv \
  --data-root ./BridgeRemoval-Bench \
  --base-model-dir ./base_model \
  --output-dir ./results \
  --limit 1
```

## Citation
If you use this code for your research, please cite our paper
```
@inproceedings{lou2026learning,
  title={Learning Stochastic Bridges for Video Object Removal via Video-to-Video Translation},
  author={Lou, Zijie and Feng, Xiangwei and Wang, Jiaxin and Yao, Jiangtao and Che, Fei and Liu, Tianbao and Wu, Chengjing and Qu, Xiaochao and Liu, Luoqi and Liu, Ting},
  booktitle={ICML},
  year={2026}
}
```
## License
Licensed under a [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) for Non-commercial use only.
Any commercial use should get formal permission first.