
# HandXFM: Semantic-Structural Distillation for Hand Radiograph Foundation Models

**Accepted at NeurIPS 2026**

[[Paper]](https://neurips.cc/virtual/2026/loc/sydney/poster/150797) | [[Pretrained Model]](https://huggingface.co/Yuesai/HandXFM)

HandXFM is a foundation model for hand radiograph analysis. It learns transferable visual representations through semantic-structural distillation from two medical experts: BiomedCLIP and a chest X-ray Vision Transformer.

The pretraining framework combines multi-expert latent alignment, masked latent reconstruction, edge-aware masking, and exponential moving average (EMA) consistency.

HandXFM can be adapted to downstream tasks including bone age estimation, rheumatoid arthritis scoring, abnormality classification, joint detection, bone segmentation, and visual question answering.

This repository provides the **pretraining implementation**. The pretrained vision encoder is available on [Hugging Face](https://huggingface.co/Yuesai/HandXFM).

## Installation

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/HandXFM.git
cd HandXFM

pip install -r requirements.txt
```

Access to the DINOv3 and teacher-model weights is subject to their respective licenses.

## Pretraining

The implementation is available at `scripts/pretrain.py`.

Prepare the training image directories and provide their paths through command-line arguments. Only training splits should be used for pretraining; validation and test images must be excluded.

Example:

```bash
python scripts/pretrain.py \
  --data-roots /path/to/dataset1/train /path/to/dataset2/train \
  --student-model facebook/dinov3-vitb16-pretrain-lvd1689m \
  --chest-model /path/to/chest-xray-vit \
  --output-dir ./checkpoints \
  --epochs 10 \
  --batch-size 128 \
  --num-workers 8 \
  --mask-type edge \
  --mask-ratio 0.5 \
  --mask-edge-alpha 0.8 \
  --cls-loss-weight 0.01 \
  --use-ema \
  --ema-m 0.996 \
  --ema-loss-weight 0.01 \
  --enc-lr 3e-5 \
  --head-lr 1e-4 \
  --freeze-epochs 2 \
  --optimizer adam \
  --save-every 1
```

The example uses representative training settings. The original training configuration and optimizer should be verified before attempting exact experimental reproduction.

The script supports configurable data paths, model sources, training hyperparameters, masking strategies, EMA, checkpointing, and optional Muon optimization.

To view all options:

```bash
python scripts/pretrain.py --help
```

## Pretrained Model

The pretrained HandXFM encoder can be loaded directly from Hugging Face:

```python
from transformers import AutoModel, AutoImageProcessor

model_id = "Yuesai/HandXFM"

model = AutoModel.from_pretrained(model_id)
processor = AutoImageProcessor.from_pretrained(model_id)
```

The released checkpoint contains the pretrained vision encoder, without the pretraining experts or downstream task-specific heads.

## Citation

If you find HandXFM useful in your research, please cite:

```bibtex
@inproceedings{long2026handxfm,
  title     = {{HandXFM}: Semantic-Structural Distillation for Hand Radiograph Foundation Models},
  author    = {Long, Yuxi and Feng, Ganlin and Chen, Lianghong and O'Neil, Liam J. and Hitchon, Carol A. and Hu, Pingzhao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/150797}
}
```
