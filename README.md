# RetinaCare

**Explainable AI-Based Multi-Disease Retinal Screening and Severity Assessment Using Fundus Images**

RetinaCare is a local university prototype. It checks basic image quality on uploaded fundus photographs, stores each user's screening records, and generates PDF summaries. A separate deterministic sample illustrates five-class diabetic retinopathy (DR) grading.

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
2. Use a de-identified JPEG, PNG, or WebP fundus photograph. You can use public/fundus.png to exercise the upload flow with an illustration. Select the eye and grant processing permission.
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
| RETINACARE_MIN_EDGE | 256 | Minimum pixels on each image edge. |
| RETINACARE_MAX_PIXELS | 16000000 | Maximum decoded width times height. |
| RETINACARE_DATA_DIR | data/ | SQLite database and private originals. Use the project's data directory or an external directory that is outside the frontend server's workspace. |

The initialization command creates the SQLite schema. FastAPI also initializes it on startup. This initial release uses SQLAlchemy create-all and has no versioned migrations. Stop the backend and back up the database and its images directory together before schema or storage changes. User uploads use generated filenames. The browser only retrieves originals and PDFs through authenticated, owner-checked endpoints.

Sign in at http://127.0.0.1:5173/admin with the account created by the initialization command. Technical admins can search accounts, edit their display names, assign User or Technical Admin access, and activate or suspend other accounts. Role and status changes invalidate existing sessions. Screening detail pages show operational metadata, and admins can review feedback and pause uploads. Image, explanation, and report retrieval remains restricted to the owning user. Passwords use salted PBKDF2-HMAC-SHA256. Session and password reset token digests are stored in SQLite.

## What is implemented

| Area | Current behavior |
| --- | --- |
| Quality checks | Validates decoded image type and size. Heuristics check illumination, contrast, and edge detail. Retinal field completeness, artifacts, and whether the image is a fundus photograph require additional validation. |
| DR demo | A fixed illustrative Grade 2 sample and five-class distribution. No inference is run for the demo. Sample records are flagged and excluded from personal upload metrics. |
| DR on uploads | A configured CNN returns experimental five-class DR scores. With no checkpoint, the API returns model unavailable. Rejected images bypass inference. Low scores produce an uncertain result. |
| Glaucoma and AMD | Not assessed. |
| Grad-CAM and lesions | New eligible CNN results can include a private Grad-CAM heatmap and overlay. Older, demo, and uncertain records can show artifact unavailability. Lesion segmentation remains unavailable. |
| Reports | Downloadable PDFs and an in-app preview use the stored assessment. Demo PDFs carry a prominent demo label. Rejected images report that no disease assessment was performed. |
| Model comparison | ResNet and EfficientNet are listed as candidates with “Not evaluated” fields until evaluation data is available. |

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

The proposal lists additional enhancement methods such as CLAHE and denoising. The current checkpoint uses the same RGB resizing and padding at training and inference. Applying other enhancements would require retraining or evaluating the checkpoint with that pipeline. Image-quality labels in the app are **Suitable**, **Needs attention**, and **Unsuitable**.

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

On the 338-image held-out split, DINOv2 achieved 63.3% argmax accuracy, 43.5% balanced accuracy, and 0.706 quadratic weighted kappa. The CNN achieved 50.3%, 34.8%, and 0.496 on the same split. These are dataset results before score-threshold abstention. DINOv2 correctly classified 4 of 15 grade-4 images. Both models remain experimental.

## Verification

~~~powershell
npm.cmd run build
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd exec -- playwright test
~~~

The build runs TypeScript checking and bundles the Vite frontend. API tests use an isolated SQLite database and synthetic inputs. Playwright uses installed Microsoft Edge, ports 5174 and 8001, and isolated test accounts and storage. The browser tests exercise registration, upload, report download, responsive navigation, account search, role editing, and upload settings.

Verified on Windows: all nine backend tests passed, including independent model results and PDF reports. The Edge screening flow passed with model switching, and a prior live CNN check verified owner-only access to Grad-CAM.
