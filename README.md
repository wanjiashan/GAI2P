<h2> 
<a href="https://github.com/wanjiashan/GAI2P" target="_blank">GAI2P</a>
</h2>

## Installation

An example for ``CUDA=11.8`` and ``pytorch=2.3.0``:

```
pip3 install fvcore
pip3 install open3d==0.17.0
pip3 install opencv-python
pip3 install torchvision=0.18.0
```

## 🚅 Usage

### KITTI data preprocessing

You could download the processed data [here](https://drive.google.com/drive/folders/1ykHg5y65Qsp0tMpiZ8lRZvydpIXrO_4D)(~102G) or process it from source. For more details, please refer to [CorrI2P](https://github.com/rsy6318/CorrI2P).

### Evaluation

For the KITTI Odometry dataset and HFUT-OP360 dataset, we provide pre-trained models on [OneDrive](https://1drv.ms/f/s!AhENMf-PTXKL0Bq11ewNUGBbA9m3?e=xGthS3) and [Baidu Disk](https://pan.baidu.com/s/1Vo4WiyJ6J4sKgveFXrycVQ?pwd=51p0).
Please download the weights of GAI2P from webdrive and put them in a folder like ``ckpt/``.
Example: evaluate ``GAI2P`` on the KITTI Odometry dataset

```
python -m evaluation.eval_all ./checkpoints/i2p_kitti.t7 kitti
```

Above operation calculates the per-frame registration error and save intermediate results.

Then:

```
python -m evaluation.calc_result
```

The evaluation results on the KITTI Odometry dataset should be close to:

```
RRE = , RTE = 
```

The evaluation results on the HFUT-OP360 dataset should be close to:

```
RRE = , RTE = 
```

### Training

Example: train ``CoFiI2P`` on the KITTI Odometry dataset

```
python -m train kitti
```

## 💡 Citation

If you find this repo helpful, please give us a star~.Please consider citing Mobile-Seed if this program benefits your project.

```
@article{kang2024cofii2p,
  title={},
  author={},
  journal={},
  year={2026},
  publisher={IEEE}
}
```

## 🔗 Related Projects

We sincerely thank the excellent projects:

- [CorrI2P](https://github.com/rsy6318/CorrI2P) for correspondence-based I2P method;
- [DeepI2P](https://github.com/lijx10/DeepI2P) for pionerring I2P registration method;
- [Freereg](https://github.com/WHU-USI3DV/FreeReg) for excellent template;
- [CoFiI2P](https://github.com/WHU-USI3DV/CoFiI2P) for the coarse-to-fine image-to-point cloud registration framework;
