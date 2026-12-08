# RetinaCare combined training in Google Colab

Open [the complete workflow in Colab](https://colab.research.google.com/github/Ifrah-Waheed/FYP/blob/feature/combined-dataset-three-models/notebooks/RetinaCare_Complete_Training.ipynb), or upload the master notebook through **File → Upload notebook**. Select a GPU runtime for training. No local training or full dataset download is required.

## Files to place in Google Drive

| Drive path under `MyDrive/RetinaCare` | Contents |
| --- | --- |
| `datasets/original/archive.zip` | Original RetinaCare archive with split-specific DR annotation CSVs |
| `datasets/aptos2019/train.zip` | Official labelled APTOS training images |
| `datasets/aptos2019/train.csv` | Official APTOS labels |
| `pretrained/dr-cnn.pt` | Existing original CNN checkpoint, required for comparison |
| `pretrained/dr-dinov2.pt` | Existing original DINOv2 classifier checkpoint, required for comparison |

Review the [original dataset listing](https://www.kaggle.com/datasets/mohamedabdalkader/retinal-disease-detection) and [APTOS competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules) before using the data. The notebooks can use manually uploaded archives. For the optional APTOS download, accept the competition rules and add a `KAGGLE_API_TOKEN` secret to Colab, grant notebook access, and enable the download cell. Keep dataset files, predictions and images in private Drive storage.

## Cell order

1. Run **Mount Drive and prepare the runtime**. Check the reported source commit, paths and available memory. For a private GitHub repository, upload a trusted source-only checkout to the runtime or authenticate in Colab without embedding tokens in cells.
2. Leave the optional Kaggle cell disabled when both APTOS files are already uploaded. Run **Audit and inspect the combined manifest**. Review its saved distribution figures and `manifests/audit.json` before training.
3. Run **Train Custom CNN**. The checkpoint name is `dr-cnn-combined-v2.pt`.
4. Run **Train DINOv2 ViT-S/14**. The notebook retrieves the pinned backbone source and weights once. It caches image embeddings in Drive and saves `dr-dinov2-combined-v2.pt`.
5. Run **Train EfficientNet-B1**. It saves `dr-efficientnet-b1-combined-v1.pt`.
6. Run **Compare the models on held-out data**, followed by **Review model attribution**. Review the original and APTOS cohorts independently before drawing conclusions.

Use notebooks `01` to `05` in that order if you prefer shorter sessions. After a disconnect, rerun the setup and interrupted training cell. The training script resumes from the latest completed epoch in `checkpoints/<model>/<manifest-hash-prefix>/resume.pt`. Existing DINOv2 embeddings are reused. Keep one active training session per checkpoint directory. Rebuild the manifest if the source archives or patient mapping change. Evaluation can be rerun from the saved checkpoints.

## Experimental methodology

The audit reads the five supplied image grades and verifies image decoding, native dimensions, file type, grade values and archive membership. SHA-256 identifies identical files. A 64-bit difference hash with Hamming distance at most four finds candidate near-duplicates including across sources. Groups use transitive links. Conflicting visual groups are listed in the audit for review and excluded. Perceptual hashing can miss crops and other substantial transformations or flag visually similar images. Inspect borderline groups before deriving final results.

Identified patients are grouped when a reliable optional mapping with columns `source,image_path,patient_id` is provided. IDs must be consistent across sources for the same patient. APTOS image IDs are used as image identifiers. Patient-wise isolation cannot be confirmed without reliable patient IDs. The audit retains original split priorities in test, validation and training order. Remaining APTOS groups are stratified by a deterministic representative grade at seed 42, with approximately 15% each for validation and test. Mixed-grade patient groups can affect image-level class proportions. The audit records actual counts. All three models consume the same hashed manifest.

The Custom CNN starts from scratch at 160 pixels. The frozen DINOv2 ViT-S/14 extracts 224-pixel ImageNet-normalized CLS and mean-patch embeddings for a five-class linear head. EfficientNet-B1 starts from TorchVision ImageNet weights at 240 pixels, trains its classifier for five epochs, then tunes the final three feature blocks and classifier for up to 25 more. All models use EXIF orientation, RGB conversion and aspect-ratio padding. CNN and EfficientNet-B1 flip images during training. DINOv2 uses deterministic feature extraction. Loss weights use inverse square roots of training class counts. The validation QWK selects checkpoints. The score threshold is fixed at 0.50.

The comparison reports per-cohort argmax metrics, score-threshold coverage and accuracy, per-grade results, and batched GPU forward time. DINOv2 timings include the backbone. CNN and EfficientNet-B1 attribution use Grad-CAM. DINOv2 uses gradients of the predicted class logit with respect to the input, multiplied by the input. The attribution cell verifies that the attribution forward scores match ordinary predictions.

Results are written to `results/<manifest-hash-prefix>`, curves and comparison figures to `figures/<manifest-hash-prefix>`, and training history to `logs/<manifest-hash-prefix>`. The original checkpoints previously trained on the original dataset serve as historical baselines. Exact historical cohort comparability depends on having the same original archive and split membership. Report improved minority-grade recall only when supported by measured results on the same cohort.

The existing web app accepts compatible checkpoints through its configured model paths. Review the actual reports before changing those paths or activating the combined checkpoints. Record the published source commit, manifest SHA-256, actual cohort counts, chosen checkpoint epochs and measured trade-offs in the FYP report after execution.
