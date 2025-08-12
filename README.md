# Cancer Detection ML (Educational Demo)

This repository contains **two simple deep learning examples** for detecting and segmenting tumors using public datasets.  
⚠️ **DISCLAIMER**: This is for research and education only — not for clinical use.

## Features
- **Classification** (ResNet34 transfer learning) – classifies tumor vs. normal tissue.
- **Segmentation** (Mini U-Net) – outlines suspicious tumor regions.

## Dataset
You can use:
- [PatchCamelyon (PCam)](https://github.com/basveeling/pcam) for histopathology patches.
- [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/) for MRI/CT images.

Place your dataset under the `data/` directory:
```
data/
  train/tumor/
  train/normal/
  val/tumor/
  val/normal/
```

## Installation
```bash
git clone https://github.com/yourusername/cancer_detection_ml.git
cd cancer_detection_ml
pip install -r requirements.txt
```

## Usage
**Train classifier:**
```bash
python train_classifier.py
```

**Train segmentation model:**
```bash
python unet_small.py
```

## License
MIT License – see [LICENSE](LICENSE) for details.
