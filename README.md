# Credit Card Fraud Detection - End-to-End ML Project

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-red.svg)](https://xgboost.readthedocs.io/)

An **industry-grade, production-oriented ML project** demonstrating best practices for handling **extreme class imbalance** in fraud detection. This project showcases real-world ML decision-making, proper evaluation metrics, class-weighted models, threshold tuning, and both supervised and unsupervised approaches.

---

## 📊 Project Overview

### Business Context
Credit card fraud detection is a critical application of machine learning where:
- **Fraud is rare** (~0.17% of transactions) but **costly when missed**
- **False alarms** (flagging legitimate transactions) frustrate customers
- Models must balance **catching fraud** (Recall) vs **minimizing false alarms** (Precision)

### Dataset
- **Source**: [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions
- **Fraud cases**: 492 (0.172%)
- **Features**: 
  - `Time`: Seconds elapsed between this transaction and first transaction
  - `V1-V28`: PCA-transformed features (anonymized for privacy)
  - `Amount`: Transaction amount
  - `Class`: 0 = legitimate, 1 = fraud

---

## 🎯 Key Technical Decisions

### ❌ Why We Don't Use SMOTE as Primary Approach

**SMOTE (Synthetic Minority Over-sampling Technique)** is often taught in ML courses, but we deliberately avoid it as the primary solution because:

1. **Synthetic patterns don't reflect real fraud**: Generated samples may not represent actual fraud behavior
2. **Risk of overfitting**: Models learn synthetic patterns that don't generalize to production
3. **Data leakage risk**: Synthetic samples can leak information across train/test splits
4. **Computational overhead**: Creating synthetic data for large datasets is expensive

**Instead, we use:**
- ✅ **Class weighting**: Makes models inherently more sensitive to minority class
- ✅ **Threshold tuning**: Optimizes decision boundary for business objectives
- ✅ **Proper evaluation metrics**: PR-AUC, Recall, Precision instead of Accuracy

### ✅ Why Class Weighting is Superior

**Class weighting** (`class_weight='balanced'` in scikit-learn, `scale_pos_weight` in XGBoost) works by:
- Assigning higher penalties to misclassifying fraud cases
- Preserving the real data distribution
- Being computationally efficient
- Avoiding synthetic data artifacts

**Mathematical intuition**:
```
class_weight = n_samples / (n_classes * np.bincount(y))
```
For fraud: weight ≈ 578 (rare class gets much higher weight)  
For non-fraud: weight ≈ 1.00

### 🎚️ Threshold Tuning: Why 0.5 is Wrong

Most classifiers use a default threshold of **0.5** for binary classification. This is **wrong for imbalanced data** because:

- The optimal threshold depends on the **class distribution** and **business costs**
- For fraud detection, we typically want **high Recall** (catch most fraud) even if it means more false alarms
- We tune thresholds in the **0.05-0.3 range** to find the optimal Precision-Recall tradeoff

### 📈 Evaluation Metrics: Why Not Accuracy?

**Accuracy is misleading** for imbalanced datasets:
```
Accuracy = 99.83% by predicting ALL transactions as non-fraud
(but we catch 0% of fraud!)
```

**We use instead**:
- **Recall** (Sensitivity): % of actual fraud cases caught
- **Precision**: % of fraud predictions that are correct
- **F1-Score**: Harmonic mean of Precision and Recall
- **PR-AUC** (Precision-Recall AUC): Better than ROC-AUC for imbalanced data

---

## 📓 Notebook Structure

### 1️⃣ `01_eda_and_preprocessing.ipynb`
**Exploratory Data Analysis and Data Preparation**

- Load and explore the dataset (284,807 transactions)
- Analyze extreme class imbalance (0.17% fraud rate)
- Visualize `Amount` and `Time` distributions
- Compare fraud vs non-fraud transaction patterns
- Explain why accuracy is misleading
- **Stratified train-test split** (maintains fraud ratio)
- **Feature scaling** for `Amount` and `Time` (avoid data leakage)

**Key takeaways**: Understanding class imbalance, proper preprocessing without data leakage

---

### 2️⃣ `02_model_training.ipynb`
**Supervised Learning with Class Weighting**

**Models trained**:
1. **Logistic Regression** with `class_weight='balanced'`
2. **Random Forest** with `class_weight='balanced'`
3. **XGBoost** with `scale_pos_weight`

**Key explanations**:
- How class weighting works mathematically
- Why we prefer class weighting over SMOTE
- When each model type is most appropriate
- Generating probability predictions for threshold tuning

**Expected performance**: XGBoost typically performs best (highest PR-AUC)

---

### 3️⃣ `03_evaluation_and_threshold_tuning.ipynb`
**Proper Evaluation and Optimization**

- Evaluate models with **Recall, Precision, F1, PR-AUC** (not Accuracy)
- Demonstrate the **accuracy paradox** (99.83% by doing nothing)
- **Threshold tuning** (0.05-0.3 range) for each model
- Visualize **Precision-Recall tradeoff curves**
- Display **confusion matrices** at optimal thresholds
- Explain **business impact** of False Negatives vs False Positives
- **Compare all models** in a comprehensive results table
- **Select and justify** the best model

**Key takeaways**: Proper metrics for imbalanced data, threshold optimization, business-driven decision-making

---

### 4️⃣ `04_anomaly_detection_isolation_forest.ipynb`
**Unsupervised Anomaly Detection**

- Implement **Isolation Forest** for fraud detection
- Set `contamination=0.0017` (approximate fraud rate)
- Explain **anomaly detection intuition**
- Evaluate performance and compare with supervised models
- Discuss **when unsupervised methods are useful**:
  - Novel fraud patterns not in training data
  - When labels are unreliable or delayed
  - As a complementary detection layer

**Key takeaways**: Alternative approaches, hybrid supervised + unsupervised systems

---

## 🚀 Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd "Credit Card Fraud Detection"
```

### 2. Download the Dataset
- Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Download `creditcard.csv`
- Place it in the project root directory: `Credit Card Fraud Detection/creditcard.csv`

> ⚠️ **Note**: The dataset is NOT included in the repository (excluded via `.gitignore`)

### 3. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter
```bash
jupyter notebook
```

### 6. Run Notebooks in Order
1. `01_eda_and_preprocessing.ipynb`
2. `02_model_training.ipynb`
3. `03_evaluation_and_threshold_tuning.ipynb`
4. `04_anomaly_detection_isolation_forest.ipynb`

---

## 📊 Expected Results

| Model | Recall | Precision | F1-Score | PR-AUC | Optimal Threshold |
|-------|--------|-----------|----------|--------|-------------------|
| Logistic Regression | ~0.85 | ~0.12 | ~0.21 | ~0.75 | ~0.15 |
| Random Forest | ~0.88 | ~0.18 | ~0.30 | ~0.82 | ~0.10 |
| **XGBoost** | **~0.92** | **~0.22** | **~0.35** | **~0.87** | **~0.12** |
| Isolation Forest | ~0.70 | ~0.08 | ~0.14 | ~0.62 | N/A (anomaly score) |

> **Best Model**: XGBoost (highest Recall and PR-AUC, best overall fraud detection)

### Business Interpretation
- **Recall ~0.92**: We catch ~92% of fraud cases
- **Precision ~0.22**: ~22% of fraud alerts are true fraud (78% false alarms)
- **Tradeoff**: In fraud detection, missing fraud is typically more costly than investigating false alarms

---

## 🎓 Important Questions related to this project

### Q: Why not use accuracy?
**A**: Accuracy is misleading for imbalanced datasets. We can achieve 99.83% accuracy by predicting all transactions as non-fraud, but catch 0% of fraud. We use Recall, Precision, F1, and PR-AUC instead.

### Q: Why not use SMOTE?
**A**: SMOTE creates synthetic fraud samples that may not reflect real fraud patterns, risks overfitting, and doesn't generalize well to production. Class weighting achieves similar sensitivity to the minority class while preserving real data distribution.

### Q: How do you choose the optimal threshold?
**A**: We tune thresholds based on business objectives. For fraud detection, we typically optimize for high Recall (catch most fraud) while managing Precision (false alarm rate). We iterate through thresholds (0.05-0.3) and plot Precision-Recall curves to visualize tradeoffs.

### Q: What's the difference between ROC-AUC and PR-AUC?
**A**: PR-AUC (Precision-Recall AUC) is better for imbalanced datasets because it focuses on the minority class performance. ROC-AUC can be misleadingly optimistic when the negative class dominates.

### Q: When would you use unsupervised methods?
**A**: Unsupervised methods like Isolation Forest are useful when: (1) detecting novel fraud patterns not in training data, (2) labels are unreliable or delayed, (3) as a complementary layer to supervised models for added robustness.

---

## 🔧 Production Considerations

### Model Deployment
- **Threshold**: Use tuned threshold (~0.12 for XGBoost), not 0.5
- **Monitoring**: Track model performance over time (concept drift in fraud patterns)
- **Feedback loop**: Retrain with newly confirmed fraud cases
- **Latency**: Ensure predictions are real-time (<100ms for transaction approval)

### Feature Engineering (Future Work)
Current dataset uses PCA-transformed features. In production, you'd have access to raw features and could engineer:
- Transaction velocity (# transactions per hour)
- Geographic patterns (unusual locations)
- Merchant category codes
- Time-of-day patterns
- Historical user behavior

### Challenges
- **Concept drift**: Fraud patterns evolve; models need regular retraining
- **Adversarial adaptation**: Fraudsters adapt to detection strategies
- **Interpretability**: Explaining why a transaction was flagged (for compliance)
- **Real-time constraints**: Must process millions of transactions with low latency

---

## 📚 Limitations and Future Improvements

### Current Limitations
- PCA features limit interpretability (we don't know what V1-V28 represent)
- No temporal modeling (time-series patterns, sequences)
- No ensemble or stacking approaches
- No deep learning models (e.g., autoencoders, neural networks)

### Potential Improvements
1. **Ensemble methods**: Combine multiple models (voting, stacking)
2. **Deep learning**: Autoencoders for anomaly detection, LSTM for sequential patterns
3. **Feature engineering**: Create domain-specific features (if raw data available)
4. **Cost-sensitive learning**: Assign specific costs to False Negatives vs False Positives
5. **Online learning**: Update model incrementally with new fraud cases
6. **Explainability**: Add SHAP or LIME for model interpretability

---

## 📄 License

This is an educational/portfolio project. The dataset is publicly available from Kaggle. Use responsibly.

---

## 👤 Author

Created as an industry-grade ML portfolio project demonstrating production-oriented practices for handling extreme class imbalance in fraud detection.

**Key skills demonstrated**:
- Handling imbalanced datasets without SMOTE
- Class-weighted supervised learning
- Threshold optimization for business objectives
- Proper evaluation metrics (PR-AUC, Recall, Precision)
- Unsupervised anomaly detection
- Production ML considerations
- Clear technical communication

---

## 🙏 Acknowledgments

- **Dataset**: Kaggle Credit Card Fraud Dataset (ULB Machine Learning Group)
- **Inspiration**: Real-world fraud detection challenges in fintech

---

**Questions or feedback?** Feel free to open an issue or reach out!
