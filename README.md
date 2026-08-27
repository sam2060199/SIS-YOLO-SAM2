# SIS-YOLO-SAM2

PyTorch implementation of **Detection-Guided and Sparse Trajectory-Prompted
Foundation Model for Fast Surgical Instrument Segmentation in Video**.

## Overview

Fast and accurate surgical instrument segmentation is a fundamental component
of surgical video understanding and objective performance assessment. We
introduce SIS-YOLO-SAM2, a detection-guided and sparse trajectory-prompted video
segmentation framework that:

- Uses a surgical detector to automatically initialize instrument regions and
  periodically recover targets without manual prompts.
- Converts initialization masks into representative foreground points with
  K-Medoids and propagates them through each 32-frame window using CoTracker3.
- Refreshes temporal point prompts every four frames while relying on
  EfficientTAM-S-512 and bounded video memory for intervening-frame segmentation.
- Maintains instrument identities across adjacent windows through lightweight
  detection-to-mask association.
- Processes a 960x540 LPD video clip at 41.15 FPS on an RTX 3090 under the
  reported controlled timing protocol.

![Method overview](assets/method_overview.png)

## Getting Started

### Dependencies

- Python 3.10
- PyTorch 2.6.0
- CUDA 12.4

### Environment Setup

```bash
conda env create -f environment.yml
conda activate SIS_YOLO_SAM2

mkdir third_party
git clone https://github.com/yformer/EfficientTAM.git third_party/EfficientTAM
git clone https://github.com/facebookresearch/co-tracker.git third_party/co-tracker
pip install -e third_party/EfficientTAM --no-deps
pip install -e third_party/co-tracker
pip install -e .
```

EfficientTAM and CoTracker3 are installed from their official repositories and
kept outside this repository's version control.

## Model Weights

Download the model weights and place them in `checkpoints/`:

- [EfficientTAM-S-512](https://huggingface.co/yunyangx/efficient-track-anything)
- [CoTracker3 scaled-online](https://huggingface.co/facebook/cotracker3)
- [Surgical detector](#)
- [Surgically adapted EfficientTAM weights](#)

```text
checkpoints/
|-- efficienttam_s_512x512.pt
|-- scaled_online.pth
|-- surgical_detector.pt
`-- efficienttam_s_512_surgical.pt
```

The last two links are placeholders for the author-trained weights.

## Run Demo

Place a test video and the required weights in the paths shown below, then run:

```bash
python scripts/infer_video.py \
  --config configs/paper_efficienttam_s_512.yaml \
  --video data/demo/video.mp4 \
  --output outputs/demo \
  --num-frames 64 \
  --save-visualization
```

## Datasets

- **LPD:** 12 laparoscopic pancreaticoduodenectomy videos with 3,600 annotated
  frames and four instrument categories. The dataset will be uploaded after
  public release is approved by the hospital.
- [UCL dVRK](https://www.ucl.ac.uk/interventional-surgical-sciences/weiss-open-research/weiss-open-data-server/ex-vivo-dvrk-segmentation-dataset-kinematic-data)
- [CholecSeg8k](https://www.kaggle.com/datasets/newslab/cholecseg8k)
- [EndoVis 2017](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/)
- [EndoVis 2018](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/home/)

LPD, UCL dVRK, and CholecSeg8k use five-fold evaluation with an approximately
8:2 development/test split. EndoVis17 and EndoVis18 are used to augment the
training data.

Prepare image-mask pairs with the following basic layout:

```text
data/<dataset>/
|-- train/
|   |-- images/
|   `-- masks/
`-- val/
    |-- images/
    `-- masks/
```

## Training

Train the surgical detector:

```bash
python scripts/train_detector.py \
  --data configs/data/yolo_surgical.yaml \
  --weights <pretrained-detector>.pt
```

Train EfficientTAM:

```bash
python train_efficienttam.py \
  --efficienttam-root third_party/EfficientTAM \
  --pretrained checkpoints/efficienttam_s_512x512.pt \
  --train-images data/<dataset>/train/images \
  --train-masks data/<dataset>/train/masks \
  --val-images data/<dataset>/val/images \
  --val-masks data/<dataset>/val/masks \
  --output checkpoints/efficienttam_s_512_surgical.pt
```

The training entry point adapts selected image-encoder and mask-decoder attention
projections while keeping the remaining pretrained parameters frozen.

## Inference

```bash
python scripts/infer_video.py \
  --config configs/paper_efficienttam_s_512.yaml \
  --video data/demo/video.mp4 \
  --output outputs/demo \
  --num-frames 256 \
  --save-visualization
```

Binary instance masks, label masks, overlay frames, an overlay video, and timing
metrics are written to the selected output directory. The LPD data and clinical
demo will be added after institutional approval for public release.

## Citation

```bibtex
@article{liang2026sisyolosam2,
  title   = {Detection-Guided and Sparse Trajectory-Prompted Foundation Model
             for Fast Surgical Instrument Segmentation in Video},
  author  = {Liang, Sixin and Zhang, Jianzhou and Bian, Ang and You, Jiaying and Peng, Bing},
  journal = {Applied Intelligence},
  year    = {2026}
}
```

## Acknowledgements

This project builds on [EfficientTAM](https://github.com/yformer/EfficientTAM),
[CoTracker3](https://github.com/facebookresearch/co-tracker),
[Ultralytics](https://github.com/ultralytics/ultralytics), and
[SIS-PT-SAM](https://github.com/zijianwu1231/SIS-PT-SAM).

