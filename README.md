# RetinaCare

**Explainable AI-Based Multi-Disease Retinal Screening and Severity Assessment Using Fundus Images**

RetinaCare is a local university prototype by Ifrah Waheed and Mahnoor Wasif. It checks basic image quality on uploaded fundus photographs, stores each user's screening records, and generates PDF summaries. A separate deterministic sample illustrates five-class diabetic retinopathy (DR) grading.

## Windows PowerShell setup

Use Python 3.12–3.14 and Node.js 22.12 or newer. The application was checked with Python 3.14 and Node.js 24 on Windows. Run the following from the project root. The commands call the virtual environment's Python directly and use npm.cmd so they work with standard PowerShell execution policies.

~~~powershell
Set-Location -LiteralPath 'C:\Users\IFRAH WAHEED\Desktop\FYP'
python --version
node --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd ci
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
.\.venv\Scripts\python.exe -m backend.setup
~~~

To use the technical admin area, create an administrator before starting the app. Pick your own email and a strong password when prompted. Public registration always creates a user account.

~~~powershell
.\.venv\Scripts\python.exe -m backend.setup --admin admin@example.test
~~~

## Run locally

After completing setup, run `npm.cmd start` from the project root to launch both servers in one terminal. Open the `Local` URL printed by Vite. The frontend prefers port 5188, and the launcher selects available ports when needed. Use Ctrl+C to stop both servers.

To run the servers in separate terminals, use the commands below.

PowerShell window 1, from the project root:

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
~~~

PowerShell window 2, from the same folder:

~~~powershell
npm.cmd run dev
~~~

PowerShell window 3, or paste the address into your browser:

~~~powershell
Start-Process 'http://127.0.0.1:5173/'
~~~

Vite proxies /api to FastAPI. Use the frontend address for both user and admin sign-in. Stop the two servers with Ctrl+C in their respective windows.

## Try the workflow

1. Start screening, register a user, and open **Upload Fundus Image** from the dashboard.
2. Use a de-identified JPEG or PNG fundus photograph with its retinal field visible. The bundled illustration can be viewed through the demo case. Select the eye and grant processing permission.
3. Open the quality feedback and screening overview. Accepted uploads show **Model unavailable** until a trained CNN is configured. A blank or very dark image should show **Unsuitable** with no disease grade.
4. Open **Detailed analysis**, **Preview report**, and **Download PDF**. Saved records appear in **Reports & history**. Submit feedback from **Profile & settings**.
5. Use **Open demo case** from the dashboard or upload page to see a fixed grade, illustrative scores, and a prominently labelled demo PDF.
6. Sign in with the technical admin account to review users, processing records, model comparison, feedback, or upload availability.

## Configuration and storage

| Variable | Default | Purpose |
| --- | --- | --- |
| RETINACARE_DEMO | true | Enables the fixed sample case and site-wide demo banner. Uploaded images still show actual quality checks and model availability. Previously generated sample reports keep their demo labels. |
| RETINACARE_DEV_RESET | false | For local testing, set to true in .env and restart FastAPI. **Forgot password** displays a one-time, 15-minute development link without sending email. Anyone who can reach a server with this switch on could request a reset for a known user email. Enable it only on your private loopback development instance and turn it off after testing. |
| RETINACARE_SECURE_COOKIE | false | Allows the session cookie over local HTTP. Set to true when running behind HTTPS. |
| RETINACARE_FRONTEND_ORIGIN | http://127.0.0.1:5173 | Trusted browser origin for writes. Use this exact address in the browser. |
| RETINACARE_MAX_BYTES | 10485760 | 10 MiB maximum image size. |
| RETINACARE_MIN_IMAGE_SIDE_PX | 160 | Minimum native pixels on each image edge. |
| RETINACARE_LOW_RESOLUTION_WARN_SIDE_PX | 224 | Show a low-resolution warning when a valid image has a shorter edge below this value. |
| RETINACARE_MAX_PIXELS | 16000000 | Maximum decoded width times height. |
| RETINACARE_DATA_DIR | data/ | SQLite database and private originals. Use the project's data directory or an external directory that is outside the frontend server's workspace. |

The initialization command creates the SQLite schema. FastAPI also initializes it on startup. This initial release uses SQLAlchemy create-all and has no versioned migrations. Stop the backend and back up the database and its images directory together before schema or storage changes. User uploads use generated filenames. Member endpoints check ownership, and separate admin endpoints check technical admin access.

Sign in at http://127.0.0.1:5173/admin with the single account created by the initialization command. The technical admin can search user accounts, edit display names, and activate or suspend user access. Status changes invalidate existing sessions. Public signup creates a screening user account. The admin dashboard counts submitted screenings across accounts, excluding demos. The technical admin can review screening details, originals, available explanations and PDFs, review feedback, and pause uploads. Members access their own records. Passwords use salted PBKDF2-HMAC-SHA256. Session and password reset token digests are stored in SQLite.

## Upload quality preview

Selecting a file on **Upload & quality check** runs a separate preview and shows its status before disease screening. The preview saves no screening or original. The server repeats the quality gate when a screening is submitted.

The preview and final submission return separate file validation, preliminary circular fundus-field, and quality-metrics decisions. A failed prerequisite skips subsequent decisions. New uploads accept JPEG/PNG. Previously saved WebP originals remain available.

JFIF files are accepted when the decoder verifies JPEG bytes. Native image dimensions are checked before fundus assessment. The 160 px minimum and 224 px warning threshold are engineering defaults based on the model input sizes. All native short edges in the current training and validation splits were at least 960 px. In a 40-image validation sample balanced across the five grades, simulated downsampling to 224 px preserved the observed argmax accuracies of CNN (37.5%) and DINOv2 (60.0%). At 160 px, CNN remained at 37.5% and DINOv2 fell to 55.0%. This simulation does not establish performance on native low-resolution images. Resizing during model preprocessing adds no captured retinal detail.

Measurement settings and provisional limits are in `backend/config.py`. Metrics use the visible field at a standardized resolution. Exposure uses intensity and histogram tails, blur uses Laplacian variance, and contrast uses intensity standard deviation. Illumination and noise measurements are proxies. Field geometry cannot verify the optic disc, macula, or image identity. The validation split contains DR grades, so a labelled image-quality and non-fundus challenge set is still needed to validate these provisional limits. The disease models still receive the original image through their training preprocessors.


## What is implemented

| Area | Current behavior |
| --- | --- |
| Quality checks | Validates decoded image type and size. Heuristics check illumination, contrast, and edge detail. Retinal field completeness, artifacts, and whether the image is a fundus photograph require additional validation. |
| DR demo | A fixed illustrative Grade 2 sample and five-class distribution. No inference is run for the demo. Sample records are flagged and excluded from personal upload metrics. |
| DR on uploads | A configured CNN returns experimental five-class DR scores. With no checkpoint, the API returns model unavailable. Rejected images bypass inference. Low scores produce an uncertain result. |
| Glaucoma and AMD | Not assessed. |
| Grad-CAM and lesions | New eligible CNN results can include a private Grad-CAM heatmap and overlay. Older, demo, and uncertain records can show artifact unavailability. Lesion segmentation remains unavailable. |
| Reports | Downloadable PDFs and an in-app preview use the stored assessment. Demo PDFs carry a prominent demo label. Rejected images report that no disease assessment was performed. |
| Model comparison | Shows saved held-out CNN, DINOv2, and EfficientNet-B1 metrics from the training evaluation files. A model without an evaluation file is marked “Not evaluated”. |
| Operational review | Flags are derived from image-quality warnings, uncertain results, and processing failures. The technical audit log shows up to 200 recent account, feedback, and upload-setting changes recorded after this feature was added. |

DR class order is 0 No DR detected, 1 Mild non-proliferative DR, 2 Moderate non-proliferative DR, 3 Severe non-proliferative DR, and 4 Proliferative DR. Grade 0 applies only to diabetic retinopathy. Scores describe the model output for a case. Evaluation metrics describe performance on an evaluation dataset.

## Train the diabetic retinopathy CNN

Run from the project root after completing setup. The CPU build is sufficient. For another hardware configuration, see [PyTorch installation](https://docs.pytorch.org/get-started/).

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
$archive = 'C:\Users\IFRAH WAHEED\Downloads\archive.zip'
.\.venv\Scripts\python.exe -m backend.train_cnn --archive $archive --inspect
.\.venv\Scripts\python.exe -m backend.train_cnn --archive $archive --epochs 12
~~~

The trainer reads images and the DR grade column directly from the ZIP. It uses the archive's predefined splits. Four redundant copies were removed from training after checking image contents, leaving 1,573 training, 339 validation, and 338 test images. The archive provides no patient identifier for verifying patient-level separation. The training pipeline uses a four-block CNN, aspect-preserving 160 × 160 RGB inputs, training-only horizontal flips, and class-weighted loss. Validation quadratic weighted kappa selects the checkpoint, and the test split is evaluated once after selection.

The checkpoint is saved to data/dr-cnn.pt and the evaluation metrics to data/dr-cnn.json. To load the checkpoint, uncomment RETINACARE_CNN_CHECKPOINT in .env and restart FastAPI. The optional minimum score defaults to 0.50. This is an experimental abstention rule on uncalibrated scores. Review held-out performance before using the checkpoint in a demonstration. Keep training weights and dataset images private. The CNN grades DR only. Glaucoma, AMD, and lesion segmentation remain unavailable. Use de-identified sample data for this university prototype.

The 12-epoch CPU run selected epoch 9 with validation quadratic weighted kappa of 0.442. On the 338-image held-out split, argmax accuracy was 50.3%, balanced accuracy was 34.8%, and quadratic weighted kappa was 0.496. None of the 15 grade-4 images were classified as grade 4. Loading this checkpoint is opt-in for local experimentation.

### Enhance and recheck

The upload preview runs a single metric-directed repair attempt for recoverable cases. It shows the selected corrections, before/after measurements, and side-by-side comparison. A severe failure bypasses repair. A repaired image must reach **Good** on recheck to be accepted. Black-border removal requires an isolated field with adequate native pixels and almost entirely dark excluded margins. The repair settings and severity bounds in `backend/config.py` are experimental.

The original is the default inference input, including for an accepted repair. `RETINACARE_USE_ENHANCED_FOR_INFERENCE=true` opts in to using the full enhanced image only when the recheck passes. Both models retain their own training resize and normalization. Use the same labelled validation pairs to compare the input variants before considering a change:

```powershell
.\.venv\Scripts\python.exe -m backend.evaluate_enhancement --archive "$env:USERPROFILE\Desktop\archive.zip"
```

The script reports paired argmax accuracy, macro F1, per-grade recall, quadratic weighted kappa, and the quality gate's rejection rate. Gradability accuracy and incorrect acceptance require separate suitability labels. The 339-image validation run produced four accepted illumination repairs. Their predictions were unchanged in both models. These four images provide limited evidence about other repair techniques or score-threshold behavior.

## DINOv2 model

RetinaCare can show **CNN Result** and **DINOv2 Result** as separate views for the same upload. Each view has its own grades, scores, detailed analysis, and PDF. Earlier records keep their saved CNN grades and PDFs. The DINOv2 view says when a record has no DINOv2 output. Grad-CAM remains associated with the CNN result.

From the project root in PowerShell, after installing the CPU PyTorch build:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy
git clone https://github.com/facebookresearch/dinov2.git data/dinov2-source
git -C data/dinov2-source checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl.exe -fL -o data/dinov2-vits14-backbone.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
$archive = 'C:\Users\IFRAH WAHEED\Downloads\archive.zip'
.\.venv\Scripts\python.exe -m backend.train_dinov2 --archive $archive
```

The trainer freezes the pretrained ViT-S/14, combines its final class token and mean patch token, and fits one linear classifier to the five DR grades. It reuses the deduplicated CNN train, validation, and test splits. It saves the head as `data/dr-dinov2.pt` and held-out metrics as `data/dr-dinov2.json`. Set `RETINACARE_DINO_CHECKPOINT=./data/dr-dinov2.pt` in `.env` alongside the CNN checkpoint and restart FastAPI. Each model has its own score threshold. The DINOv2 default is 0.50.

### APTOS 2019 on Colab

Keep the official labelled `train.zip` and `train.csv` in `D:\Datasets\APTOS2019`. Leave the images in the ZIP. Open `APTOS-CNN-DINOv2-Colab.ipynb` in Colab with a GPU runtime and follow its instructions for private Drive storage. Save any downloaded checkpoints and extracted features to `E:\RetinaCare_Training`.

Both trainers use the same seed-42, approximately 70/15/15 stratified split after exact-file deduplication. The holdout comes from the labelled release. The notebook finishes CNN training before starting DINOv2 feature extraction and writes new checkpoints separately from the app's active checkpoints.

On the 338-image held-out split, DINOv2 achieved 63.3% argmax accuracy, 43.5% balanced accuracy, and 0.706 quadratic weighted kappa. The CNN achieved 50.3%, 34.8%, and 0.496 on the same split. These are dataset results before score-threshold abstention. DINOv2 correctly classified 4 of 15 grade-4 images. Both models remain experimental.

## EfficientNet-B1

EfficientNet-B1 uses TorchVision ImageNet-1K V2 weights and a new five-grade head. Install a TorchVision build compatible with your PyTorch installation. The trainer uses the same ZIP loader and requires the original 1,573/339/338 split counts and four exact duplicate exclusions. It trains the head for five epochs, then unfreezes the last three feature blocks for up to 25 more epochs. Validation QWK selects the checkpoint across both stages. The score cutoff is reported separately from raw argmax test metrics.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data\torch-cache'
.\.venv\Scripts\python.exe -m backend.train_efficientnet --archive "$env:USERPROFILE\Desktop\archive.zip" --inspect
.\.venv\Scripts\python.exe -m backend.train_efficientnet --archive "$env:USERPROFILE\Desktop\archive.zip" --batch-size 16
```

CUDA is selected when available. The [Colab notebook](EfficientNet-B1-Colab.ipynb) runs the same code on a GPU and saves the training curves and test confusion matrix. It needs a ZIP of the updated `backend/` source folder and the original data ZIP, both in the notebook's private Drive folder.

After training, place `dr-efficientnet-b1.pt` and `dr-efficientnet-b1.json` in `data/`. Set `RETINACARE_EFFICIENTNET_CHECKPOINT=./data/dr-efficientnet-b1.pt` in the local `.env` and restart the backend. The default `RETINACARE_EFFICIENTNET_MIN_SCORE` is `0.50`. Past screenings retain their saved results, and the EfficientNet-B1 tab shows an unavailable state until a new screening produces a result. Grad-CAM is model attribution.

## Verification

~~~powershell
npm.cmd run build
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd exec -- playwright test
~~~

The build runs TypeScript checking and bundles the Vite frontend. API tests use an isolated SQLite database and synthetic inputs. Playwright uses installed Microsoft Edge, ports 5174 and 8001, and isolated test accounts and storage. The browser tests exercise registration, upload, report download, responsive navigation, account search, suspension, and upload settings.

Verified on Windows: all nine backend tests passed, including independent model results and PDF reports. The Edge screening flow passed with model switching. Member Grad-CAM endpoints require ownership.
