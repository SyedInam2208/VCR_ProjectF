# Visual Commonsense Reasoning with Answer and Rationale Selection

## Project Overview

This project implements Visual Commonsense Reasoning using the VCR dataset. The goal is to select the correct answer and the correct rationale from four choices using image and text information.

## Dataset

Dataset source: Rowan/vcr from Hugging Face.

The full VCR dataset was not downloaded. Instead, the dataset was accessed using Hugging Face streaming mode. A manageable subset was used because the complete image dataset is large.

Used subset:

- Train: 4161 flattened examples
- Validation: 907 flattened examples
- Test metadata: 890 examples

The official test split does not provide public labels, so final evaluation was performed on the validation split.

## Final Results

| Task | Model | Validation Accuracy | Validation F1 |
|---|---|---:|---:|
| Answer Selection | Multiple-Choice CLIP Scoring Model | 0.4013 | 0.4016 |
| Rationale Selection | Multiple-Choice CLIP Scoring Model | 0.3705 | 0.3702 |

## Models

The final trained models are saved in:

- models/vcr_clip_answer_selection_model.pt
- models/vcr_clip_rationale_selection_model.pt

These model files are tracked using Git LFS.

## Outputs

Generated tables and figures are saved in:

- outputs/tables/
- outputs/figures/

## How to Run on Windows or Mac

Create a conda environment:

1. conda create -n vcr python=3.10 -y
2. conda activate vcr
3. pip install -r requirements.txt
4. python -m ipykernel install --user --name vcr --display-name "Python (vcr)"
5. jupyter notebook

Open this notebook:

- notebooks/01_VCR_Final_Presentation_Notebook.ipynb

## Important Notes

- Internet is required if rerunning dataset streaming cells.
- Full model training can take several hours.
- Saved outputs are already included for presentation and verification.
- The model uses frozen CLIP encoders and trains only an MLP scoring head.
