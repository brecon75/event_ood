# HybridDetection host model

Host-model source for the MDD extraction and evaluation scripts, based on
*Efficient Event-Based Object Detection: A Hybrid Neural Network with Spatial
and Temporal Attention* (CVPR 2025).

Use the root repository's `requirements.txt` and `run.py` for MDD experiments.
The original host training entry points are not included in this distribution.

## Datasets

Use the preprocessed Prophesee datasets released with RVT:

| Dataset | Download | CRC32 |
|---|---|---|
| Gen1 | [gen1.tar](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar) | `5acab6f3` |
| Gen4 | [gen4.tar](https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen4.tar) | `c5ec7c38` |

Set `VMEM_GEN1_ROOT` or pass `--gen1-root` to the extraction command.

## Checkpoints

Download checkpoints from [Google Drive](https://drive.google.com/drive/folders/1M16UZ_3p2CvV3Q1io5PpwSGWIvnpkPMF?usp=sharing)
and place them in this directory:

| Dataset | File | Reported test mAP |
|---|---|---|
| Gen1 | `gen1_mAP36.ckpt` | 0.36 |
| Gen4 | `gen4_mAP29.ckpt` | 0.29 |

## Project Links

- [Project page](https://soikathasanahmed.github.io/hybrid/)
- [Video](https://www.youtube.com/watch?v=9OA2cnTd8WA)
- [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Ahmed_Efficient_Event-Based_Object_Detection_A_Hybrid_Neural_Network_with_Spatial_CVPR_2025_paper.pdf)

## Code Acknowledgements

This repository builds on ideas and code from the following projects:

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), for the detection head and PAFPN components.
- [RVT](https://github.com/uzh-rpg/RVT), for event-camera object detection infrastructure and preprocessed dataset support.

We thank the authors of these projects for releasing their code and datasets.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{ahmed2025efficient,
  title={Efficient Event-Based Object Detection: A Hybrid Neural Network with Spatial and Temporal Attention},
  author={Ahmed, Soikat Hasan and Finkbeiner, Jan and Neftci, Emre},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={13970--13979},
  year={2025}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
