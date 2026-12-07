# RetinaCare combined-dataset retraining

The Windows paths and conservative batch settings are recorded in [aptos-retraining.toml](aptos-retraining.toml). This is the configuration for the upcoming combined-data pipeline. The current trainers and Colab notebook still run one dataset at a time. Use the current notebook only for an APTOS-only experiment.

## Hardware and execution

The inspected laptop has an Intel Core i5-6300U with four logical processors, 11.90 GiB RAM (4.72 GiB available at inspection), and Intel HD Graphics 520. Windows did not expose the graphics memory reading. The existing environment has Python 3.14.3 and PyTorch 2.15.0+cpu, with CUDA unavailable. Free space measured 14.53 GiB on C:, 38.48 GiB on D:, and 29.57 GiB on E:.

Recommend a cloud GPU for the combined full run. Use the existing Windows environment for dataset inspection and a small smoke test once the download is confirmed. Stream images from ZIP archives, so bulk extraction requires zero extra disk space. The original ZIP occupies 2.14 GiB. A 768-component float32 DINOv2 feature takes 3 KiB per image, about 17.3 MiB for up to 5,912 images before exclusions, excluding cache metadata. Float32 model input batches at the configured sizes take about 1.17 MiB for CNN and 1.15 MiB for DINOv2 before model activations, optimizer state and image decoding. Peak process RAM and GPU memory still need measurement during the smoke test.

## Original archive baseline

The existing ZIP inspection used the original archive annotations and exact-duplicate policy. Four redundant files were excluded. The original holdout is reserved.

| Split | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 829 | 204 | 356 | 116 | 68 | 1,573 |
| Validation | 178 | 44 | 76 | 25 | 14 | 339 |
| Test | 178 | 44 | 76 | 25 | 15 | 338 |

The original archive has no documented patient identifier. APTOS patient identifiers, actual class counts, image integrity, dimensions, cross-source duplicates and licensing terms still need verification. Sources are the [original Kaggle dataset](https://www.kaggle.com/datasets/mohamedabdalkader/retinal-disease-detection) and the [APTOS competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules).

## Next milestone

After download confirmation, validate the completed APTOS files in place and build a manifest that references archive members. Preserve the original test split, and reserve an independent APTOS test split. Compare exact duplicates and review near-duplicate candidates before splitting. Exclude any training or validation image that overlaps a held-out image. Use patient groups when verified identifiers exist and document any limits on patient-level separation.

Reuse the CNN's 160-pixel preprocessing and training-only flips, and DINOv2's 224-pixel ImageNet-normalized preprocessing and frozen CLS-plus-mean-patch embeddings. Keep the screening enhancement pipeline and current app checkpoints in place. Full training is subject to approval after reporting the dataset audit and smoke-test resource usage.
