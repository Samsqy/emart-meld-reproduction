# EMART MELD reproduction

This repository contains the reproducibility materials for a deep learning course project on EMART multimodal emotion recognition in conversation.

The project uses the public EMART code and MELD-7 released weights to run a controlled inference comparison. The analysis isolates a mismatch between the special-token numbering in the public preprocessing script and the current-utterance lookup in the model code.

## Main findings

- The MELD-7 test split contains 280 dialogues and 2,610 utterances.
- The original preprocessing configuration reaches 49.85% accuracy and 47.47% weighted F1.
- Correcting only the current-utterance lookup reaches 65.75% accuracy and 63.49% weighted F1.
- Aligning the special-token numbering as well reaches 65.79% accuracy and 63.52% weighted F1.
- The author's released predictions reach 66.70% accuracy and 64.71% weighted F1.

These results come from fixed released weights. They do not represent an independent retraining result.

## Repository layout

- `scripts/audit_c.py` recomputes metrics, confusion matrices and pairwise prediction changes.
- `scripts/span_audit.py` reconstructs the pooled utterance ranges from the saved inputs.
- `results/` contains the saved summary and sample-level analysis files.
- `data/` is intentionally empty. Put the original input archives and label files there locally. Do not commit MELD audio, private model weights or large raw archives.

## Reproduce the audit

Use Python 3.10 or newer and install NumPy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/audit_c.py data results/meld_labels.csv results/author_labels.csv results/recomputed
```

On Windows PowerShell, activate the environment with `.venv\\Scripts\\Activate.ps1`.

The three prediction archives must keep the following names inside `data/`. The derived MELD labels and the author reference predictions are already included under `results/`.

- `EMART-MELD7-Results.zip`
- `EMART-spans-20261218-172425-115080.zip`
- `EMART-C-full-20261218-174822-627733.zip`

Optional source checking accepts the author's source archive as a fifth argument.

```bash
python scripts/audit_c.py data results/meld_labels.csv results/author_labels.csv results/recomputed data/EMART-main.zip
```

## Sources

- Upstream repository: https://github.com/DILAB-HYU/EMART
- MELD dataset: https://github.com/declare-lab/MELD
- Paper: *Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation*, ACL 2026.

## Reproducibility boundary

The archive records fixed inference outputs, input hashes and comparison scripts. It does not claim to reproduce the author's training run. The remaining gap may involve audio preprocessing, checkpoint versions, training randomness or other unreleased details.


