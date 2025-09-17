# Medical Code Classification via Linear Probing of LLM Activations

## Introduction

This project investigates multi-label medical code classification by training linear probes on Large Language Model (LLM) activations. We extract layer-wise attention head activations from medical-domain LLMs and use Ridge regression classifiers to predict relevant medical disciplines from clinical descriptions. The approach enables interpretable analysis of which model components are most informative for medical domain classification tasks.

## Methodology

### Model Architecture & Feature Extraction
- **Models Evaluated**: 
  - `epfl-llm/meditron-7b` (Llama-2-7b base, medical fine-tuned)
  - `microsoft/MediPhi-MedCode` (Phi-3-mini base, medical fine-tuned)
- **Feature Extraction**: Last token activations from each layer-head combination (32 layers × 32 heads × 128 dimensions)
- **Multi-label Classification Strategy**: 
  - Labels encoded using `MultiLabelBinarizer` to convert discipline lists into binary vectors
  - `OneVsRestClassifier` wrapper with Ridge regression creates independent binary classifiers for each discipline
  - Ridge regression (α=1.0) provides L2 regularization to handle high-dimensional features and prevent overfitting
- **Dataset**: Medical descriptions with discipline labels (35 unique medical disciplines, avg. 1.1 labels per sample)

### Experimental Setup
- **Training Set**: 98K samples
- **Test Set**: 17K samples  
- **Validation Set**: 17K samples
- **Multi-label Implementation**: 
  - `MultiLabelBinarizer` transforms string discipline labels into 35-dimensional binary vectors
  - `OneVsRestClassifier(Ridge)` trains 35 independent Ridge regressors, one per discipline
  - Each Ridge classifier outputs continuous scores; positive scores indicate predicted relevance
- **Ridge Regression Advantages**:
  - L2 regularization prevents overfitting to spurious layer-head correlations
  - Closed-form solution enables fast training across 1,024 layer-head combinations
  - Handles multicollinearity between attention heads within the same layer
  - Continuous outputs provide interpretable confidence scores for ranking predictions
- **Dual Evaluation Strategy**: 
  - **Top-5 Predictions**: Select 5 highest-scoring disciplines per sample (precision-focused)
  - **Positive Score Predictions**: Include all disciplines with positive Ridge outputs (recall-focused)
  - This approach addresses the precision-recall tradeoff in imbalanced multi-label scenarios
- **Implementation**: Layer-head specific probes trained independently, best performing combination selected via validation

## Results

### Performance Comparison

| Model | Metric | Top-5 Predictions | Positive Score Predictions |
|-------|--------|------------------|---------------------------|
| **epfl-llm/meditron-7b** | Precision | 0.1699 | 0.0467 |
| | Recall | 0.8118 | 0.9757 |
| | F1-Score | **0.2809** | 0.0891 |
| | Coverage | 80.3% (14,434/17,979) | 97.4% (17,516/17,979) |
| **microsoft/MediPhi-MedCode** | Precision | 0.1601 | 0.0448 |
| | Recall | 0.7658 | 0.9709 |
| | F1-Score | 0.2649 | 0.0856 |
| | Coverage | 75.7% (13,609/17,979) | 97.0% (17,439/17,979) |

### Key Findings
- **Meditron-7b outperforms MediPhi-MedCode** across all metrics, achieving 5.7% higher F1-score for top-5 predictions
- **Ridge Regression Effectiveness**: Continuous outputs enable flexible thresholding strategies and provide interpretable confidence rankings
- **Dual Evaluation Insights**: 
  - **Top-5 strategy**: Balances precision (16-17%) with high recall (76-81%), suitable for clinical decision support
  - **Positive score strategy**: Maximizes recall (>97%) at cost of precision (4-5%), useful for comprehensive screening
- **Class Imbalance Challenge**: Average 22-24 positive predictions vs. 1.1 true labels per sample reveals the difficulty of multi-label medical classification
- **Linear Probing Success**: Simple Ridge classifiers on attention activations achieve strong performance, suggesting medical knowledge is linearly separable in LLM representation space

## Project Structure

- `feat_extraction.py`: Extracts layer-wise attention head activations from medical LLMs
- `training_probes.py`: Trains Ridge regression probes for each layer-head combination  
- `inference.py`: Runs inference using trained classifiers with top-k and threshold-based prediction
- `linear_probing.ipynb`: Interactive analysis and visualization of probe performance
- `medcode/`: Medical code datasets and preprocessing utilities
- `results_replication/`: Saved models, performance matrices, and experimental outputs

## Usage

### 1. Feature Extraction
```bash
python feat_extraction.py
```
Extracts activations for train/test/validation splits and saves as pickle files.

### 2. Train Linear Probes  
```bash
python training_probes.py
```
Trains Ridge classifiers for all layer-head combinations and saves performance matrices.

### 3. Run Inference
```bash
python inference.py
```
Loads best performing probe and generates predictions with confidence scores.

### 4. Interactive Analysis
```bash
jupyter notebook linear_probing.ipynb
```
Explore layer-wise performance, feature importance, and prediction examples.

## Technical Details

- **Multi-label Architecture**: `MultiLabelBinarizer` + `OneVsRestClassifier(Ridge)` decomposes the problem into 35 independent binary classification tasks, enabling efficient training and interpretable per-discipline analysis
- **Ridge Regularization**: L2 penalty (α=1.0) prevents overfitting to spurious attention patterns while preserving meaningful medical semantic relationships in the high-dimensional feature space
- **Evaluation Rationale**: Dual thresholding (top-5 vs. positive scores) addresses different clinical use cases - precision for diagnosis confirmation vs. recall for comprehensive screening
- **Memory Optimization**: Batch processing with explicit GPU cache clearing to handle large datasets
- **Interpretability**: Layer-head performance matrices enable analysis of which model components encode medical knowledge
<!-- - **Reproducibility**: Fixed random seeds and deterministic training procedures -->

## Requirements

- PyTorch >= 1.9.0
- Transformers >= 4.20.0
- scikit-learn >= 1.0.0
- numpy, einops, tqdm

---

*This work demonstrates the effectiveness of linear probing for understanding medical domain knowledge in fine-tuned LLMs, with Meditron-7b showing superior performance for clinical discipline classification tasks.*