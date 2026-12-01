# [CVPR 2026] StaCOM: Stability-Driven Motion Generation for Object-Guided Human-Human Co-Manipulation

Official codebase for CVPR 2026 paper **"Stability-Driven Motion Generation for Object-Guided Human-Human Co-Manipulation"**.

**[Jiahao Xu](https://openreview.net/profile?id=~Jiahao_Xu9)**, **[Xiaohan Yuan](https://yuan-xiaohan.github.io/)**, **[Xingchen Wu](https://openreview.net/profile?id=~Xingchen_Wu1)**, **[Chongyang Xu](https://github.com/Wil909)**, **[Kun Li](https://cic.tju.edu.cn/faculty/likun/)**, **[Buzhen Huang](https://www.buzhenhuang.com/)**  
Tianjin University, National University of Singapore, Sichuan University

[Project](http://www.buzhenhuang.com/works/StaCOM.html) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Stability-Driven_Motion_Generation_for_Object-Guided_Human-Human_Co-Manipulation_CVPR_2026_paper.pdf) · [Arxiv](https://arxiv.org/abs/2604.20336)

![figure](assets/teaser.png)

<p align="center">
  <img src="assets/living-room-desk001-b984faa1.gif" width="49%" alt="Two people carrying a desk in the living room" />
  <img src="assets/kitchen-box024-1623ee95.gif" width="49%" alt="Two people carrying a box in the kitchen" />
</p>

---

## Installation

Tested on Ubuntu with Python 3.10, CUDA 11.8 and one NVIDIA RTX 3090 (24 GB). Run the commands below from the repository root.

Create the conda environment and install the system libraries for headless video rendering.

```bash
conda create -n stacom python=3.10 pip -y
conda activate stacom
sudo apt-get update
sudo apt-get install -y ffmpeg libegl1 libgl1 unzip
```

Install PyTorch with CUDA 11.8.

```bash
python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
```

Install the remaining dependencies.

```bash
python -m pip install setuptools==69.5.1 wheel numpy==1.23.5 scipy==1.10.1
python -m pip install --no-build-isolation -r requirements.txt
```

Download the official **SMPL-X** model from the [SMPL-X website](https://smpl-x.is.tue.mpg.de/) and place it in `data/SMPLX_NEUTRAL.pkl`.

## Demo

Demo assets (checkpoints) are provided here:

- [Google Drive](https://drive.google.com/drive/folders/13i8O2_aMN1OlQFN4qs9gTag5cGFOozbj?usp=drive_link)

Download and place the files as follows:
```text
StaCOM/
└── data/
    ├── SMPLX_NEUTRAL.pkl
    ├── contact_best.pkl
    └── hoi_best.pkl
```

### Input format

- `object.obj` — object mesh in its local coordinate frame
- `trajectory.npy` — object 6D pose sequence, shape `(T, 4, 4)`

### Run

```bash
python demo.py \
    --obj-mesh     data/test/01/Box024.obj \
    --obj-traj     data/test/01/trajectory.npy \
    --contact-ckpt data/contact_best.pkl \
    --motion-ckpt  data/hoi_best.pkl \
    --out          output/demo
```

The output video is saved to `output/demo/Box024/01/motion.mp4`.

**Optional arguments**

| Argument      | Default | Description                                          |
| ------------- | ------- | ---------------------------------------------------- |
| `--gpu-index` | `0`     | CUDA device index                                    |
| `--physics`   | off     | Enable stability-driven physics simulation (CMA-ES). |

Run the visualization demo below for contact point:

```bash
PYTHONPATH=src python -m mix.demo.visualize_contacts
```

The demo expects uploaded inputs such as:

- mesh (`.obj`)
- object trajectory (`trajectory.npy`)
- GT contact (`gt_contact.npz`) — optional, for comparison

---

## Condition Generation

<table>
  <tr>
    <td align="center"><b>BPS</b></td>
    <td align="center"><b>Object Trajectory + Contact Points</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/condition1.jpg" width="250" height="250" alt="BPS" /></td>
    <td align="center"><img src="assets/condition3.gif" width="250" height="250" alt="Object trajectory and contact points" /></td>
  </tr>
  <tr>
    <td align="center">Basis Point Set representation encoding the object geometry and distance features.</td>
    <td align="center">Object motion trajectory together with human-object contact locations.</td>
  </tr>
</table>


## Training

Download [SDF loss](https://github.com/penincillin/SDF_ihmr) for the original penetration evaluation. MIX training builds its distance grids with libigl.

Training datasets (repaired Core4D and OMOMO) are provided here:

- [Google Drive](https://drive.google.com/drive/folders/1Oo0S4X6RcdROrxbP4AMXs9pWhchqPQKn?usp=drive_link)

Download and place the files as follows:

```text
data/
├── Core4D_repaired/
│   ├── train_repaired.pkl
│   ├── train_metadata.json
│   ├── aggregate_manifest.json
│   ├── real_repaire_stastic.xlsx
│   └── official_hands_refined/
├── omomo_stacom/
│   ├── train_diffusion_manip_seq_joints24.p
│   ├── test_diffusion_manip_seq_joints24.p
│   ├── min_max_mean_std_data_window_120_cano_joints24.p
│   ├── J_regressor_halpe_smplx.npy
│   ├── captured_objects/
│   └── test/
└── SMPLX_NEUTRAL.pkl
```

To train the motion model with the released contact predictor, place `contact_best.pkl` in `data/` and run

```bash
python main.py \
    --data_folder    data \
    --epoch          100 \
    --batchsize      1 \
    --lr             0.0001 \
    --worker         0 \
    --output         output/mix_result
```

## Citation

The original StaCOM method is described in the following paper.

```bibtex
@inproceedings{xu2026stability,
  title={Stability-Driven Motion Generation for Object-Guided Human-Human Co-Manipulation},
  author={Xu, Jiahao and Yuan, Xiaohan and Wu, Xingchen and Xu, Chongyang and Li, Kun and Huang, Buzhen},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

<!-- Add the MIX publication citation here when available. -->
