## LaForge10k: Synthetic Herbarium Specimen Images with Semantic Segmentation Annotations

This repository contains the code used to evaluate the influence of synthetic data on semantic segmentation tasks in herbarium specimen images.

### Synthetic Dataset

**LaForge10k** ([Zenodo link](https://doi.org/10.5281/zenodo.14675918)) is a procedurally generated synthetic training dataset for semantic segmentation of herbarium specimen images.

#### Class IDs in LaForge10k

Class IDs are intentionally spaced to be visually distinct:

```
class_ids = {'other': 0,  
             'paper': 5,  
             'crc': 50,  
             'scale': 100,  
             'woody': 150,  
             'label': 200,  
             'leaf': 250}
```

At load time these raw values are remapped to contiguous per-task indices by `convert_mask()` in `run_experiments_mixing_v3.py` and `normalize_mask()` in `inference_example.py`: the Hussein experiments (binary) keep only leaf pixels as foreground, while the 5-class Milleville task maps paper/other → background, leaf + woody → plant (1), scalebar → scale bar (2), label → notes (3; merged with barcode/stamp/attachment on real data), and crc → color reference chart (4). The full harmonization table, including real-data source IDs, is maintained in the [reference-models repository](https://huggingface.co/CapPow/laforge10k-reference-models).

---

## Setup & Quickstart

### Environment

Reported experiments were run on Python 3.12 with PyTorch 2.3.1 (CUDA 12.1) and torchvision 0.18.1, trained on NVIDIA A100 GPUs via ASU's Sol supercomputer (Jennewein et al., 2023 — see References). `requirements.txt` at the repository root covers training, inference, plotting and dataset conversion; please read its comments before installing rather than blindly copying it — several entries are pinned to match the environment used for the reported experiments, while a few that were exercised outside that environment are deliberately left as version bounds.

- **Training** requires a CUDA GPU and substantial system RAM: the trainer loads entire splits into memory at initialization (~7.4 MB per 640×960 image), so full 10k-synthetic arms need tens of GB — HPC jobs requested up to 160 GB. Smaller data-mixing arms are far lighter.
- **Inference** (`inference_example.py`) runs on CPU or a modest GPU and needs only the core stack (torch, torchvision, numpy, pillow, scipy, huggingface_hub).

### Inference example

`inference_example.py` loads a released reference checkpoint, verifies it against its harmonized test split, and can render prediction overlays. On first run for a dataset it downloads **every** released checkpoint for that dataset (four, ~680 MB each) plus the test split from the [reference-models repository](https://huggingface.co/CapPow/laforge10k-reference-models), so budget a few GB of disk.

```bash
# verify a released checkpoint's reported metrics:
python training_code/inference_example.py --checkpoint Hussein_mixing_4_real_377_synth.pt --dataset hussein
python training_code/inference_example.py --checkpoint Milleville_mixing_38_real_500_synth.pt --dataset milleville

# additionally render a prediction overlay (random image, or pass an image stem):
python training_code/inference_example.py --checkpoint Milleville_mixing_38_real_500_synth.pt --dataset milleville \
    --visualize

python training_code/inference_example.py --checkpoint Milleville_mixing_38_real_500_synth.pt --dataset milleville \
    --visualize 10737 --output my_overlay.png
```

### Training experiments

The released configs (`training_code/Hussein_mixing_config.yaml`, `training_code/Milleville_mixing_config.yaml`) contain **machine-specific absolute paths** from the author's machines — repoint every `*_dir` entry at your own data locations before running: real train/validation/test image and mask directories in harmonized format (see /dataset_conversions), plus the LaForge10k synthetic source images and masks. Then run the current trainer with a single positional argument (the config path):

```bash
python training_code/run_experiments_mixing_v3.py Milleville_mixing_config.yaml
```

Each real×synthetic combination trains for `num_epochs` epochs, appends its result line to `metric_log_file`, and writes checkpoints to the working directory.

### Data access

- **LaForge10k** (synthetic training set): [Zenodo](https://doi.org/10.5281/zenodo.14675918)
- **Reference checkpoints + harmonized test splits**: [Hugging Face](https://huggingface.co/CapPow/laforge10k-reference-models). Only converted **test** splits are hosted there, not the complete validation datasets; source-data citations and access links for those splits live in that repository's README.
- **Full real validation sets**: from the original authors — see Validation Datasets below and the conversion notebooks in /dataset_conversions.

---

## /training_code

- `run_experiments_mixing_v3.py` — **Current.** Replaces `run_experiments_mixing.py`. Corrects the learning rate scheduler and switches to PyTorch's standard cross-entropy loss for segmentation, yielding results closer to the values reported by Milleville et al. and Hussein et al.
- `run_experiments_mixing.py` — Evaluates segmentation model performance using various combinations of real and synthetic training data.
- `inference_example.py` — Verifies released reference checkpoints against their harmonized test splits (auto-downloaded from Hugging Face) and optionally renders prediction overlays; usage examples are in Setup & Quickstart above.
- `Milleville_mixing_config.yaml` — Example configuration file for an experimental suite (5-class task, 50 epochs).
- `Hussein_mixing_config.yaml` — Configuration for the binary leaf-segmentation suite (2-class task, 50 epochs).

Both configs ship with hardcoded data paths that must be repointed before use.

---

## /dataset_conversions

- `Hussein_dataset_conversion.ipynb` — Notebook for converting the Hussein dataset to a harmonized format.
- `Milleville_dataset_conversion.ipynb` — Notebook for converting the Milleville dataset (PlantCLEF panoptic COCO) to a harmonized format.

Converted outputs use the harmonized class scheme documented in the [reference-models repository](https://huggingface.co/CapPow/laforge10k-reference-models), which also hosts the converted test splits used by `inference_example.py`.

---

## /synthesis

Procedural generation pipeline for LaForge10k, provided for transparency only. It is not supported as runnable standalone code — it targets Blender 4.x and the tree-gen addon at versions that have since changed upstream; see `synthesis/README.md` for a description of the process.

---

## /results

Evaluation figures and reproducible plotting pipeline. Contains training log outputs (`.txt`), the plotting script, and generated heatmaps. The training logs (`Hussein_datamixing_results.txt`, `Milleville_mixing_results.txt`) and per-experiment CSVs are included in this repository, so all figures can be reproduced without retraining.

- `plot_results.py` — parses `Model:` lines from training logs and produces one heatmap per test metric (PNG + SVG). Also writes a `results.csv` co-output per experiment.
- `hussein_mixing/`, `milleville_mixing/` — generated outputs (CSVs, heatmaps)

### Reproducing figures

```bash
cd results
python plot_results.py Milleville_mixing_results.txt
python plot_results.py Hussein_datamixing_results.txt
# single metric:
python plot_results.py Milleville_mixing_results.txt -m test_miou
```

---

## Validation Datasets

This work would not be possible without the real-world validation datasets. We thank the authors for making their segmentation training data publicly available. Harmonized **test** splits of both sets — with source-data citations and access links — are hosted on [Hugging Face](https://huggingface.co/CapPow/laforge10k-reference-models) alongside the reference checkpoints; only converted test data is hosted there, not the complete datasets.

- **Hussein et al. (2020):**
  Hussein, B. R., Malik, O. A., Ong, W. H., & Slik, J. W. F. (2020). *Semantic segmentation of herbarium specimens using deep learning techniques*. In *Computational Science and Technology: 6th ICCST 2019, Kota Kinabalu, Malaysia, 29–30 August 2019* (pp. 321–330). Springer Singapore.

- **Milleville et al. (2023):**
  Milleville, K., Chandrasekar, K. K. T., Van de Weghe, N., & Verstockt, S. (2023, October). *Evaluating segmentation approaches on digitized herbarium specimens*. In *International Symposium on Visual Computing* (pp. 65–78). Cham: Springer Nature Switzerland.

---

## References

- Jennewein, D. M., et al. The Sol Supercomputer at Arizona State University. In *Practice and Experience in Advanced Research Computing* (PEARC), pp. 296–301. Association for Computing Machinery, 2023. doi:10.1145/3569951.3597573
