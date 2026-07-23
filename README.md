# Visual Commonsense Reasoning with Answer and Rationale Selection

This repository contains a complete Machine Learning project for **Visual Commonsense Reasoning (VCR)** using a multimodal image-text model. The project trains and evaluates models for two related tasks:

1. **Answer Selection**: Given an image, a question, and four answer choices, predict the correct answer.
2. **Rationale Selection**: Given an image, a question, the correct answer, and four rationale choices, predict the correct explanation.

The final implementation notebook is:

```text
notebooks/01_VCR_Bigger_Subset_Experiment_Nb.ipynb
```

This is the final **bigger-subset experiment version**. It uses a larger streamed subset than the initial experiment and saves all final outputs into separate `*_bigger_subset` folders/files so that earlier smaller-subset results are not overwritten.

---

## Project Overview

Visual Commonsense Reasoning is a multimodal reasoning task. A model must understand both the visual scene and the language context, then select the most reasonable answer and explanation.

This project follows an applied ML workflow:

```text
Dataset loading
→ manual dataset inspection
→ reproducible subset creation
→ local image caching
→ exploratory data analysis
→ preprocessing
→ baseline models
→ CLIP-based multimodal model
→ training
→ validation-based model selection
→ final results and saved outputs
→ demo predictions
```

The project uses a frozen CLIP image-text encoder and trains a small multiple-choice scoring head on top of CLIP embeddings.

---

## Dataset

The dataset used in this project is:

```text
Rowan/vcr
```

from Hugging Face Datasets.

The dataset contains movie-scene images, questions, answer choices, rationale choices, labels, object references, and image metadata.

The main fields used in this project are:

| Field | Description |
|---|---|
| `image` | Movie-scene image |
| `question` | Question about the image |
| `answer_choices` | Four possible answers |
| `answer_label` | Correct answer index, from 0 to 3 |
| `rationale_choices` | Four possible rationales/explanations |
| `rationale_label` | Correct rationale index, from 0 to 3 |
| `objects` | Objects/person references in the image |
| `img_fn` | Original image filename |

---

## Subset Used

The full VCR dataset is large, so this project uses a reproducible streamed subset.

The final bigger-subset configuration is:

```text
Train image samples:      2500
Validation image samples: 500
Test image samples:       500
```

After flattening image-level samples into question-level examples, the final counts in the notebook output were:

```text
Train examples:      6846
Validation examples: 1459
Test examples:       1439
```

The final example count is larger than the image-sample count because one image can contain multiple question-answer-rationale annotations.

---

## Important Note About the Test Split

The official VCR test split does not provide public labels for final metric calculation. Therefore, the project reports final accuracy, precision, recall, and F1 on the labelled validation split.

In this project:

```text
Training split   → used for model training
Validation split → used for validation and final labelled evaluation
Test split       → kept for structure/demo/inference, not final scoring
```

This means the final results are **validation results**, not official leaderboard test results.

---

## Model Methodology

### Baselines

The project includes several baseline models:

| Baseline | Description |
|---|---|
| Random baseline | Randomly selects one of four choices |
| Majority baseline | Always predicts the most frequent training label |
| Text-only TF-IDF + Logistic Regression | Uses only text features, without image input |

### Final Model

The final model is a **Multiple-Choice CLIP Scoring Model**.

It uses:

```text
CLIP model: openai/clip-vit-base-patch32
Number of choices: 4
Frozen CLIP encoder: Yes
Trainable component: MLP scoring head
```

For each answer/rationale choice, the model creates image-text features using:

```text
image_features
text_features
image_features * text_features
abs(image_features - text_features)
```

These features are passed to a small neural network scoring head. The choice with the highest score is selected as the prediction.

---

## Final Results

The final results from the bigger-subset notebook are:

| Task | Accuracy | Precision | Recall | F1 | Best Epoch |
|---|---:|---:|---:|---:|---:|
| Answer Selection | 0.4359 | 0.4361 | 0.4359 | 0.4359 | 10 |
| Rationale Selection | 0.3941 | 0.3982 | 0.3941 | 0.3933 | 10 |

Baseline results from the notebook:

| Model | Task | Accuracy | F1 |
|---|---|---:|---:|
| Random baseline | Answer Selection | 0.2653 | 0.2653 |
| Majority baseline | Answer Selection | 0.2515 | 0.1011 |
| Text-only TF-IDF baseline | Answer Selection | 0.2515 | 0.2515 |
| Random baseline | Rationale Selection | 0.2563 | 0.2563 |
| Majority baseline | Rationale Selection | 0.2605 | 0.1076 |
| Text-only TF-IDF baseline | Rationale Selection | 0.2365 | 0.2363 |

The CLIP-based multimodal model performs better than the simple baselines, showing that combining image and text information improves performance on this task.

---

## Final Project Folder Structure

The final bigger-subset project structure is expected to be:

```text
VCR_Project/
│
├── notebooks/
│   └── 01_VCR_Bigger_Subset_Experiment_Nb.ipynb
│
├── data/
│   ├── local_vcr_image_cache_bigger_subset/
│   │   ├── train/
│   │   │   ├── metadata.jsonl
│   │   │   └── images/
│   │   ├── validation/
│   │   │   ├── metadata.jsonl
│   │   │   └── images/
│   │   └── test/
│   │       ├── metadata.jsonl
│   │       └── images/
│   │
│   ├── vcr_train_subset_bigger_subset.csv
│   ├── vcr_val_subset_bigger_subset.csv
│   └── vcr_test_subset_bigger_subset.csv
│
├── models/
│   ├── vcr_clip_answer_selection_model_bigger_subset.pt
│   └── vcr_clip_rationale_selection_model_bigger_subset.pt
│
├── outputs_bigger_subset/
│   ├── final_results_summary_bigger_subset.csv
│   ├── final_model_comparison_bigger_subset.csv
│   ├── final_implementation_summary_bigger_subset.txt
│   ├── answer_selection_classification_report_bigger_subset.txt
│   ├── rationale_selection_classification_report_bigger_subset.txt
│   │
│   ├── tables/
│   │   ├── dataset_summary.csv
│   │   ├── answer_selection_training_history_bigger_subset.csv
│   │   ├── rationale_selection_training_history_bigger_subset.csv
│   │   ├── answer_selection_best_predictions_bigger_subset.csv
│   │   ├── rationale_selection_best_predictions_bigger_subset.csv
│   │   ├── answer_selection_confusion_matrix_bigger_subset.csv
│   │   ├── rationale_selection_confusion_matrix_bigger_subset.csv
│   │   ├── final_results_summary_bigger_subset.csv
│   │   └── final_model_comparison_bigger_subset.csv
│   │
│   └── figures/
│       ├── answer_label_distribution.png
│       ├── rationale_label_distribution.png
│       ├── question_length_distribution.png
│       ├── number_of_objects_distribution.png
│       ├── answer_selection_accuracy_curve_bigger_subset.png
│       ├── answer_selection_loss_curve_bigger_subset.png
│       ├── rationale_selection_accuracy_curve_bigger_subset.png
│       ├── rationale_selection_loss_curve_bigger_subset.png
│       ├── answer_selection_confusion_matrix_bigger_subset.png
│       ├── rationale_selection_confusion_matrix_bigger_subset.png
│       └── final_validation_accuracy_comparison_bigger_subset.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd VCR_Project
```

### 2. Create and activate an environment

Recommended clean setup:

```bash
conda create -n vcr python=3.10 -y
conda activate vcr
```

On the original MacBook setup, the project was run inside an existing environment named:

```text
thesis
```

If that environment already works, it can be used instead:

```bash
conda activate thesis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Register the Jupyter kernel

```bash
python -m ipykernel install --user --name vcr --display-name "Python (vcr)"
```

If using the existing Mac `thesis` environment, the display name may be different.

### 5. Start Jupyter Notebook

```bash
jupyter notebook
```

Then open:

```text
notebooks/01_VCR_Bigger_Subset_Experiment_Nb.ipynb
```

---

## Requirements

The recommended `requirements.txt` is:

```text
torch
torchvision
torchaudio
transformers==4.49.0
datasets
huggingface_hub
safetensors
tokenizers
pandas
numpy
pyarrow
Pillow
scikit-learn
matplotlib
seaborn
jupyter
notebook
ipykernel
ipywidgets
tqdm
```

The `transformers` version is pinned because different versions can change CLIP output behavior.

---

## Reproducing the Results

There are two ways to reproduce the project.

---

### Option 1: Full Reproduction From Scratch

Use this option if the local dataset cache and trained model files are not already available.

Steps:

1. Install all dependencies.
2. Open the notebook.
3. Run all notebook cells from top to bottom.

The notebook will:

```text
1. Load the VCR dataset through Hugging Face streaming.
2. Build the bigger subset:
   - 2500 train image samples
   - 500 validation image samples
   - 500 test image samples
3. Save the streamed images and metadata into:
   data/local_vcr_image_cache_bigger_subset/
4. Create EDA tables and figures.
5. Train answer selection model for 10 epochs.
6. Save the best answer model immediately when validation accuracy improves.
7. Train rationale selection model for 10 epochs.
8. Save the best rationale model immediately when validation accuracy improves.
9. Save final metrics, tables, figures, and summary files.
```

Expected final model files:

```text
models/vcr_clip_answer_selection_model_bigger_subset.pt
models/vcr_clip_rationale_selection_model_bigger_subset.pt
```

Expected final output folder:

```text
outputs_bigger_subset/
```

Training may take several hours on CPU.

---

### Option 2: Reproduce Outputs Using Existing Local Cache and Saved Models

Use this option if the local cache and trained models are already available.

Required files/folders:

```text
data/local_vcr_image_cache_bigger_subset/
models/vcr_clip_answer_selection_model_bigger_subset.pt
models/vcr_clip_rationale_selection_model_bigger_subset.pt
```

Then run the notebook setup/data/EDA/model-definition cells and the final save/demo cells as needed.

The local cache avoids repeated streaming from Hugging Face. On later runs, the notebook should print messages similar to:

```text
Local cache found for train. Loading from disk...
Local cache found for validation. Loading from disk...
Local cache found for test. Loading from disk...
```

---

## Why Models Are Saved During Training

The notebook saves the best model immediately during Cell 77 and Cell 78.

This is done because long CPU training can take several hours. If the kernel dies after training but before the final save cell, the best trained model would otherwise be lost.

The training cells save:

```text
models/vcr_clip_answer_selection_model_bigger_subset.pt
models/vcr_clip_rationale_selection_model_bigger_subset.pt
```

They also save best validation predictions and training history after every epoch.

---

## Generated Output Files

Important generated files include:

```text
outputs_bigger_subset/final_results_summary_bigger_subset.csv
outputs_bigger_subset/final_model_comparison_bigger_subset.csv
outputs_bigger_subset/final_implementation_summary_bigger_subset.txt

outputs_bigger_subset/tables/answer_selection_training_history_bigger_subset.csv
outputs_bigger_subset/tables/rationale_selection_training_history_bigger_subset.csv
outputs_bigger_subset/tables/answer_selection_best_predictions_bigger_subset.csv
outputs_bigger_subset/tables/rationale_selection_best_predictions_bigger_subset.csv

outputs_bigger_subset/figures/answer_selection_accuracy_curve_bigger_subset.png
outputs_bigger_subset/figures/rationale_selection_accuracy_curve_bigger_subset.png
outputs_bigger_subset/figures/answer_selection_confusion_matrix_bigger_subset.png
outputs_bigger_subset/figures/rationale_selection_confusion_matrix_bigger_subset.png
```

---

## Git LFS Note for Model Files

The trained `.pt` model files are large. If model files are committed to GitHub, Git LFS should be used.

Install and activate Git LFS:

```bash
git lfs install
git lfs track "*.pt"
git add .gitattributes
```

Then add and commit model files normally.

If model files are not included in the repository, run the training cells to regenerate them.

---

## Recommended `.gitignore`

The dataset image cache and generated outputs can be large. A practical `.gitignore` may include:

```text
__pycache__/
.ipynb_checkpoints/

data/local_vcr_image_cache/
data/local_vcr_image_cache_bigger_subset/

outputs/
outputs_bigger_subset/

vcr_project_outputs.zip
vcr_project_outputs_bigger_subset.zip
```

If trained models are not intended to be uploaded, also add:

```text
models/*.pt
```

If trained models are uploaded through Git LFS, do not ignore the `models/*.pt` files.

---

## Troubleshooting

### Hugging Face streaming is slow

The first run may take time because images are streamed from Hugging Face. After the first successful run, the notebook loads from:

```text
data/local_vcr_image_cache_bigger_subset/
```

### Kernel dies after long training

The notebook saves the best model immediately after validation accuracy improves. Even if the kernel dies later, the best checkpoint should already exist in:

```text
models/
```

### CLIP / Transformers output error

Use the pinned version:

```text
transformers==4.49.0
```

The notebook model class is written to use `outputs.image_embeds` and `outputs.text_embeds` for better compatibility.

### Windows Hugging Face symlink warning

The warning about symlinks on Windows does not usually break the project. It only means Hugging Face caching may use more disk space.

---

## Limitations

1. The project uses a subset of the full VCR dataset.
2. The official test labels are not publicly available, so final metrics are reported on the validation split.
3. The validation split is also used for best-epoch selection, so the result is a validation result, not an official hidden-test leaderboard score.
4. CLIP is frozen; only the MLP scoring head is trained.
5. The model does not fully use object bounding boxes, segmentation masks, or advanced region-level reasoning.
6. VCR requires deeper commonsense reasoning than simple image-text matching.

---

## Summary

This project demonstrates a reproducible applied ML workflow for Visual Commonsense Reasoning. It uses a larger streamed and locally cached VCR subset, compares simple baselines with a CLIP-based multimodal model, trains answer and rationale selection models, saves best checkpoints immediately during training, and produces final evaluation tables and figures for university presentation.
