<!--
 * @Author: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
 * @Date: 2025-08-05 18:10:58
 * @LastEditors: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
 * @LastEditTime: 2025-08-05 18:20:07
 * @FilePath: \undefinedc:\Users\Administrator\Desktop\AAAI2025\Code\NISP\README.md
 * @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
-->
<h1 align="center"> Open-Set Test-Time Adaptation in VLMs via Noise‑Immune Self‑Purification </h1>

## Declaration

[Correction to an author name in the references (PDF)](./Declaration.pdf)

## Setup
### Dependencies
```bash
# make sure you have installed anaconda
conda create -n zs_NISP
conda activate zs_NISP
pip install -r requirements.txt
```

### Dataset Preparation
Please set the base path of all datasets to `config.data.path` in the `configs/default_configs.py`.
#### In-distribution Datasets
ID datasets: [`CIFAR-10/100`](https://www.cs.toronto.edu/~kriz/cifar.html), [`CUB-200-2011`](http://www.vision.caltech.edu/datasets/cub_200_2011/), [`Food-101`](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/), [`Oxford-IIIT Pet`](https://www.robots.ox.ac.uk/~vgg/data/pets/), [`ImageNet-1k`](https://image-net.org/challenges/LSVRC/2012/index.php#), [`ImageNet-A`](https://github.com/hendrycks/natural-adv-examples), [`ImageNet-V2`](https://github.com/modestyachts/ImageNetV2), and [`ImageNet-R`](https://github.com/hendrycks/imagenet-r).

#### Out-of-Distribution Datasets

OOD datasets: [`iNaturalist`](https://arxiv.org/abs/1707.06642), [`SUN`](https://vision.princeton.edu/projects/2010/SUN/), [`Places`](https://arxiv.org/abs/1610.02055), [`SVHN`](http://ufldl.stanford.edu/housenumbers/), [`LSUN`](https://github.com/fyu/lsun).

## Quick Start
```sh
# Taking ImageNet as an example
bash scripts/imagnet.sh
```