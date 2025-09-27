# Prototype-based Scatter Learning for Smoke Segmentation
This repository is the implementation of **Prototype-based Scatter Learning for Smoke Segmentation**.

## Abstract
Smoke segmentation enables precise localization of smoke for firefighting and gas leak detection. While current approaches focus on multi-scale feature aggregation, challenges remain in handling blurred edges and diverse smoke patterns. We propose **prototype scatter learning** (PSL), which improves smoke segmentation through unified optimization of feature extractors and prototypes. PSL introduces two key innovations: bottomK eigenvalues scatter (BES) loss for enhanced discrimination, and prototype uncorrelated optimization (PUO) for maintaining prototype diversity. 

## PSL Overview
Unlike previous single-centric methods, PSL addresses smoke segmentation challenges through prototype-based scatter learning. The method optimizes both feature extractors and prototypes via scatter matrices.

![Pipeline](imgs/PSL_pipeline.png)

## Key Features

### BottomK Eigenvalues Scatter (BES) Loss
- Enhances discriminative capability by constraining eigenvalue distributions
- Avoids single eigenvalue dominance through bottom-K optimization
- Improves feature separability for challenging smoke patterns

### Prototype Uncorrelated Optimization (PUO)
- Prevents prototype degradation through scatter constraints
- Maintains prototype diversity for multi-centric modeling
- Uses Stiefel manifold optimization for orthogonal constraints



## Visualization
PSL effectively handles blurred edges and diverse smoke patterns, achieving superior segmentation results compared to existing methods.
![Visualization](imgs/PSL_prediction.png)

## Main Code Infrastructure
- [psl_config.py](config/psl_config.py)
    - Configuration file for PSL training and testing parameters
- [PSL_main.py](mmseg/models/decode_heads/PSL_main.py/)
    - Core implementation of prototype scatter learning components including BES loss and PUO optimization

## Prerequisites
- Linux
- Python 3.8
- PyTorch 1.8.0
- Cuda 11.1
- GCC 7.3.0+
 

## Installation
**Step 1.** Create new environment.
```shell
conda create -n PSL python=3.8 -y
conda activate PSL
```

**Step 2.** Install [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install mmcv-full
```

**Step 3.** Install PSL.

```shell
cd psl
pip install -v -e .
```

**Step 4.** Install other packages.
```shell
pip install -r requirements.txt
```

## Dataset Preparation
We take SmokeSeg dataset as an example for dataset preparation:

### SmokeSeg Dataset
- **Description**: 6,144 real smoke images with high transparency and varying smoke sizes
- **Download**: [Google Drive](https://drive.google.com/file/d/1AIHZ5PckjHGqeaG3VY5WZgH-Y-5lAzA0/view?usp=sharing)

### Directory Structure
The dataset is organized following the PASCAL VOC format:

```shell
psl
├── mmseg
├── tools
├── config
├── data
│   ├── SmokeSeg
│   │   ├── JPEGImages
│   │   ├── SegmentationClass
│   │   ├── SmokeSeg_ImageSets
│   │   │   ├── Segmentation
```

## Training
```shell
python tools/train.py config/psl_config.py
```

## Evaluation
```shell
python tools/test.py --config config/psl_config.py --checkpoint ${path/to/checkpoint}
```


## Acknowledgement

This code is built upon the [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) framework. Please refer to their [training](https://github.com/open-mmlab/mmsegmentation/blob/master/docs/en/train.md) and [inference](https://github.com/open-mmlab/mmsegmentation/blob/master/docs/en/inference.md) documentation for detailed usage. Thanks for their amazing work.
