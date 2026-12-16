<h2 align="center">
<a href="https://github.com/wanjiashan/GAI2P" target="_blank">GAI2P</a>
</h2>

<!-- TODO: add the full paper title and the author list here -->

<p align="center">
  <a href="https://github.com/wanjiashan/GAI2P/stargazers"><img src="https://img.shields.io/github/stars/wanjiashan/GAI2P?style=social" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.3.0-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.3.0">
  <img src="https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white" alt="CUDA 11.8">
  <!-- TODO: add paper / arXiv badge and license badge once available -->
</p>

<p align="center">
  Image-to-point-cloud (I2P) registration, evaluated on <b>KITTI</b>, <b>UAVScenes</b> and <b>HFUT-OP360</b>.
</p>

<!-- TODO: add links to paper / arXiv / project page, e.g.
<p align="center"><a href="">Paper</a> | <a href="">arXiv</a> | <a href="">Project Page</a></p>
-->

## 📑 Table of Contents

- [Overview](#-overview)
- [Framework](#-framework)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Data Preparation](#data-preparation)
  - [Evaluation](#evaluation)
  - [Training](#training)
- [Release Plan](#-release-plan)
- [Acknowledgements](#-acknowledgements)
- [Contact](#-contact)

## 📌 Overview

<!-- TODO: 3-5 sentences: the problem (cross-modal I2P registration), the limitation of existing methods, what GAI2P proposes, and the main result. -->

GAI2P is an image-to-point-cloud registration method that estimates the relative pose between a 2D image and a 3D point cloud. It achieves state-of-the-art registration recall on **KITTI** (98.80%) and **HFUT-OP360** (95.05%), and the best RRE and registration recall among the compared methods on **UAVScenes**.

**Highlights**

- 🔹 **Prior-guided coarse-to-fine registration.** We propose GAI2P, a geometry-aware prior-guided I2P registration network that integrates an application-available coarse pose prior (e.g., from nominal sensor calibration and platform navigation) into learned coarse-to-fine correspondence estimation. The prior only provides auxiliary geometric guidance and is never treated as the final registration result.
- 🔹 **Superpixel–superpoint region-level matching.** We build superpixel and superpoint-anchor tokens to bridge 2D appearance regions and 3D geometric structures, turning ambiguous global pixel-to-point search into a region-guided local matching process.
- 🔹 **Geometry-aware I2P Transformer.** We combine intra-modal contextual modeling (global token self-attention) with prior-guided cross-modal attention. The coarse pose prior is converted into a projection-consistency bias and a buffered field-of-view validity constraint, which suppress geometrically implausible coarse candidates.

## 🧩 Framework

<p align="center">
  <img src="image/README/1797384384965.png" alt="Overall framework of GAI2P" width="95%">
</p>
<p align="center"><em>Figure 1. Overall framework of GAI2P.</em></p>

<!-- TODO: add 2-3 sentences walking through the figure (input, main modules, output) -->

## 📊 Results

### Quantitative comparison

<p align="center">
  <img src="image/README/1797334264498.png" alt="Quantitative comparison on KITTI, UAVScenes and HFUT-OP360" width="85%">
</p>
<p align="center"><em>Table 1. Comparison on KITTI, UAVScenes and HFUT-OP360. RTE: relative translation error; RRE: relative rotation error; RR: registration recall.</em></p>

### Qualitative comparison

<p align="center">
  <img src="image/README/1797334235193.png" alt="Qualitative registration results: Ground Truth, DeepI2P (2D), CoFiI2P, ICLI2P and GAI2P" width="95%">
</p>
<p align="center"><em>Figure 2. Qualitative results. Boxes mark regions where the differences between methods are most visible.</em></p>

## 🛠 Installation

The code has been tested with `CUDA=11.8` and `PyTorch=2.3.0`.

```bash
# 1. create environment
conda create -n gai2p python=3.9 -y
conda activate gai2p

# 2. install PyTorch (CUDA 11.8)
pip3 install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118

# 3. install other dependencies
pip3 install fvcore
pip3 install open3d==0.17.0
pip3 install opencv-python
```

```bash
# clone the repo
git clone https://github.com/wanjiashan/GAI2P.git
cd GAI2P
```

## 🚅 Usage

### Data Preparation

**KITTI Odometry.** Download the processed data [here](https://drive.google.com/drive/folders/1ykHg5y65Qsp0tMpiZ8lRZvydpIXrO_4D) (~102 GB), or process it from source by following [CorrI2P](https://github.com/rsy6318/CorrI2P).

**HFUT-OP360 / UAVScenes.**

<!-- TODO: add download links and preprocessing instructions for HFUT-OP360 and UAVScenes -->

The expected directory layout is:

<!-- TODO: replace with your real layout -->

```
GAI2P
├── checkpoints/
│   └── i2p_kitti.t7
├── data_set/
│   ├── kitti/
│   ├── hfut_op360/
│   └── uavscenes/
├── evaluation/
└── train.py
```

<!-- TODO: state where the data path is configured (config file or command-line argument) -->

### Evaluation

Pre-trained models for the KITTI Odometry and HFUT-OP360 datasets are available on
[Baidu Disk](https://pan.baidu.com/s/1xAx6SS7VBlORSP_ZPANmQQ?pwd=q8rr).
Download the GAI2P weights and put them in a folder named `checkpoints/`.

Example: evaluate GAI2P on the KITTI Odometry dataset (the last argument is the dataset name).

**Step 1.** Compute the per-frame registration error and save the intermediate results:

```bash
python -m evaluation.eval_all ./checkpoints/i2p_kitti.t7 kitti
```

**Step 2.** Aggregate the results:

```bash
python -m evaluation.calc_result
```

The results should be close to the following:

| Dataset        |   RTE (m)   |   RRE (°)   | RR (%) |
| :------------- | :----------: | :----------: | :----: |
| KITTI Odometry | 0.49 ± 1.07 | 1.45 ± 2.55 | 98.80 |
| HFUT-OP360     | 2.07 ± 1.55 | 2.06 ± 1.46 | 95.05 |

<!-- TODO: add the evaluation command for HFUT-OP360 (and UAVScenes, if weights are released) -->

### Training

Example: train GAI2P on the KITTI Odometry dataset.

```bash
python -m train kitti
```

<!-- TODO: mention GPU requirements (e.g. number / memory of GPUs used), training time, and where checkpoints and logs are saved -->

## ✅ Release Plan

- [X] Evaluation code and pre-trained weights (KITTI Odometry, HFUT-OP360)
- [X] Training code
- [ ] Data preparation scripts for HFUT-OP360 and UAVScenes
- [ ] Pre-trained weights for UAVScenes
- [ ] Paper and citation information

<!-- TODO: tick or edit the items above to match the real status -->

## 🔗 Acknowledgements

We sincerely thank the following excellent projects:

- [CorrI2P](https://github.com/rsy6318/CorrI2P) for the correspondence-based I2P method;
- [DeepI2P](https://github.com/lijx10/DeepI2P) for the pioneering I2P registration method;
- [FreeReg](https://github.com/WHU-USI3DV/FreeReg) for the excellent template;
- [CoFiI2P](https://github.com/WHU-USI3DV/CoFiI2P) for the coarse-to-fine image-to-point-cloud registration framework.

## 📮 Contact

For questions about the code or the paper, please open an [issue](https://github.com/wanjiashan/GAI2P/issues) or contact us at .
