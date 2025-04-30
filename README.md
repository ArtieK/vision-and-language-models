# Vision and Language Models

Deep learning implementations for image classification and text generation using PyTorch.

## Overview

- **LeNet-5 CNN**: Image classification on CIFAR-100 dataset
- **nanoGPT**: Character-level language model on Shakespeare text
- **DistilGPT2**: Fine-tuned transformer for text generation

## Installation

```bash
pip install -r requirements.txt
```

Or with conda:

```bash
conda create -n vision-lang-models pytorch torchvision torchaudio tqdm cpuonly -c pytorch
conda activate vision-lang-models
pip install transformers datasets accelerate
```

## Usage

### CNN Training

```bash
python train_cifar100.py
python eval_cifar100.py --load ./outputs/model_best.pth.tar
```

### nanoGPT

```bash
git clone https://github.com/karpathy/nanoGPT.git
cd nanoGPT
python data/shakespeare_char/prepare.py
python train.py config/train_shakespeare_char.py --device=cpu --compile=False
python sample.py --out_dir=out-shakespeare-char --device=cpu
```

### DistilGPT2

```bash
python make_data_csv.py
python distilgpt2_sft_cpu.py --data data.csv --mode train
python distilgpt2_sft_cpu.py --mode gen
```

## License

MIT
