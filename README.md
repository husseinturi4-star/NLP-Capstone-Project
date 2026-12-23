# Local-Language Social Media Sentiment Analysis: TF-IDF vs. BERT

**Language:** Afaan Oromo  
**Task:** Three-class sentiment classification  
**Dataset:** Researcher-supplied CSV containing 500 social-media text records  
**Models:** TF-IDF + Logistic Regression and multilingual BERT

---

## 1. Project overview

This project implements and compares two approaches for classifying Afaan Oromo social-media text into three sentiment categories:

- **Positive**
- **Negative**
- **Neutral**

The first approach uses TF-IDF text features with a Logistic Regression classifier. The second fine-tunes the pretrained `bert-base-multilingual-cased` transformer model for the same classification task.

The goal is to conduct a reproducible practical NLP experiment and compare the models using accuracy, macro precision, macro recall, macro-F1, per-class performance, and confusion matrices.

> **Important scope qualification:** Initial inspection of the supplied CSV indicates that the content includes general social, political, and news-related posts, not exclusively posts about Ethiopian local products. Unless every record is screened and verified as product-related, describe the corpus as an **Afaan Oromo social-media sentiment dataset**. Do not claim that all 500 records are local-product posts without evidence.

## 2. Dataset

The project uses the CSV supplied by the researcher:

`data/oromo_product_sentiment_500.csv`

### Required columns

| Column | Description |
|---|---|
| `text` | Social-media text to classify |
| `label` | Sentiment label: `positive`, `negative`, or `neutral` |

### Initial dataset profile

The initial inspection reported:

| Item | Count |
|---|---:|
| Total records | 500 |
| Positive | 135 |
| Negative | 176 |
| Neutral | 189 |
| Missing text/label values | 0 |
| Exact duplicate text rows | 0 |
| Rows containing the literal `URL` marker | 227 |


## 3. Models

### Model A: TF-IDF + Logistic Regression

- Converts text into weighted word n-gram features.
- Uses Logistic Regression for three-class classification.
- Provides a computationally efficient baseline.
- Does not fully capture context, sarcasm, or long-range word relationships.

The notebook also includes an optional character n-gram TF-IDF experiment to explore spelling variation.

### Model B: Multilingual BERT

- Uses `bert-base-multilingual-cased`.
- Tokenizes Afaan Oromo text using the pretrained multilingual tokenizer.
- Fine-tunes the model for positive, negative, and neutral classification.
- Requires more computing resources than the TF-IDF baseline.

**Model limitation:** Multilingual BERT is not specifically developed for Afaan Oromo. Its performance must be measured on this dataset and should not be assumed in advance.

## 4. Project structure

```text
Afaan_Oromo_Sentiment_Project/
│
├── data/
│   └── oromo_product_sentiment_500.csv
│
├── notebooks/
│   └── afaan_oromo_sentiment_tfidf_vs_bert.ipynb
│
├── reports/
│   └── (generated evaluation results and audit outputs)
│
├── requirements.txt
└── README.md
```

## 5. Requirements

Recommended environment:

- Windows 10 or Windows 11
- Python 3.10 or 3.11
- Jupyter Notebook
- Internet connection for the initial BERT model download
- At least 8 GB RAM recommended
- NVIDIA GPU recommended for faster BERT training; CPU execution is possible but may be slow

## 6. Installation on Windows

### Step 1: Open Command Prompt in the project folder

Open the project folder in File Explorer, click the address bar, type `cmd`, and press Enter.

### Step 2: Create a virtual environment

```bat
python -m venv venv
```

### Step 3: Activate the environment

```bat
venv\Scripts\activate
```

You should see `(venv)` at the beginning of the Command Prompt line.

### Step 4: Install the required packages

```bat
python -m pip install --upgrade pip
python -m pip install notebook ipykernel
pip install -r requirements.txt
```

If installation of PyTorch fails, follow the official PyTorch installation instructions for your Windows and CPU/GPU configuration.

## 7. Run the Jupyter Notebook

From the project root, run:

```bat
python -m notebook
```

In the browser:

1. Open the `notebooks` folder.
2. Open `afaan_oromo_sentiment_tfidf_vs_bert.ipynb`.
3. Select **Kernel → Restart & Run All**.
4. Wait for each cell to finish.
5. Review the generated metrics, charts, and ethical audit outputs.

The notebook checks common relative locations for the CSV. Keep the dataset in the project's `data` folder for the recommended structure.

### First BERT run

The first BERT run downloads the model and tokenizer from Hugging Face. An internet connection is required for this download. Training may take a long time on a CPU. If the model cannot be downloaded, the TF-IDF sections can still be run, but the complete TF-IDF-versus-BERT comparison will not be available.

## 8. Notebook workflow

The notebook is documented and organized into these stages:

1. Research protocol and reproducibility settings
2. Dependency installation
3. Imports and file-path configuration
4. Dataset loading and validation
5. Sentiment class distribution
6. Text preprocessing
7. Stratified train/validation/test split
8. TF-IDF + Logistic Regression training
9. Optional character n-gram TF-IDF experiment
10. Multilingual BERT fine-tuning
11. Held-out test evaluation
12. Confusion matrices and comparison chart
13. Ethical audit
14. Experiment metadata and reporting checklist

## 9. Experimental design

The notebook uses a stratified split:

| Subset | Proportion | Purpose |
|---|---:|---|
| Training | 70% | Fit model parameters |
| Validation | 15% | Monitor and select model settings |
| Test | 15% | Final evaluation on unseen data |

A fixed random seed (`42`) is used for reproducibility.

The same data partitions are used for both primary models. The test set should not be used for tuning hyperparameters.

Because the dataset contains only 500 records, results should be treated as exploratory. Consider repeated stratified evaluation or confidence intervals if time and resources permit.

## 10. Evaluation metrics

The notebook reports:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** How many predictions for a class are correct.
- **Recall:** How many actual examples of a class are identified.
- **Macro-F1:** Unweighted average of F1 scores across the three classes.
- **Confusion matrix:** Shows which sentiment classes are confused.

Macro-F1 is the primary comparison metric because it gives equal weight to each sentiment class.

No model scores are pre-filled. Report only the values generated by successfully running the notebook.

## 11. Ethical audit

The notebook provides initial automated checks and creates a manual review checklist.

### Privacy

The notebook scans for patterns resembling:

- Phone numbers
- Email addresses
- URLs
- Social-media handles

A detected pattern is only a **flag for manual review**. Automated scanning cannot guarantee that all personal information has been found or removed.

### Bias and representation

Review the dataset and model errors for:

- Afaan Oromo dialect and regional language variation
- Spelling variation and informal writing
- Code-switching with other languages
- Unequal sentiment class representation
- Topic differences that may affect sentiment predictions

The supplied CSV does not provide verified demographic or regional metadata. Therefore, demographic fairness cannot be quantified from this dataset alone.

### Label quality

Document the annotation instructions and how labels were assigned. If possible, ask a second qualified Afaan Oromo annotator to label a subset independently and report inter-annotator agreement, such as Cohen's kappa.

### Societal impact

Sentiment models can misunderstand sarcasm, context, dialect, political language, and mixed opinions. Predictions should not be used as the sole basis for high-stakes decisions about individuals.

Do not claim that SMOTE, differential privacy, or complete anonymization has been implemented unless those techniques have actually been implemented and evaluated.

## 12. Generated outputs

After successful execution, the notebook saves files in `reports/`, including:

| File | Description |
|---|---|
| `class_distribution.png` | Sentiment label distribution |
| `model_comparison_results.csv` | Test metrics for TF-IDF and BERT |
| `confusion_matrices.png` | Confusion matrices for both models |
| `model_comparison.png` | Accuracy and macro-F1 comparison |
| `error_analysis_review.csv` | Test examples with model errors |
| `privacy_audit.csv` | Automated privacy-pattern flags |
| `ethical_audit_manual_checklist.csv` | Manual ethical-review checklist |
| `experiment_metadata.json` | Software versions, split sizes, seed, and model details |

Treat `error_analysis_review.csv` as potentially sensitive because it contains text. Do not share it without checking the data permissions and removing identifying information.

## 13. Troubleshooting

### `FileNotFoundError` for the CSV

Confirm that this file exists:

```text
data\oromo_product_sentiment_500.csv
```

Run Jupyter from the project root or open the notebook from the `notebooks` folder.

### `ModuleNotFoundError`

Activate the virtual environment and run:

```bat
pip install -r requirements.txt
```

### BERT download or connection error

Check the internet connection and retry the BERT cells. The first run requires downloading the pretrained checkpoint.

### Training is too slow

Use a GPU-enabled PyTorch installation if compatible hardware is available. Otherwise, CPU training may take a long time. Do not silently reduce the experiment settings in the final report; document any changes.

### Out-of-memory error

Close other applications, reduce the BERT batch size in the notebook, and document the changed setting in the report.

## 14. Research reporting checklist

Before submitting the project:

- [ ] Dataset source and permission are documented.
- [ ] Local-product relevance is verified if claimed in the research title.
- [ ] Language and label quality are reviewed.
- [ ] Data cleaning and exclusions are reported.
- [ ] Train, validation, and test sizes are reported.
- [ ] Model names, versions, and hyperparameters are documented.
- [ ] Actual test metrics are reported.
- [ ] Confusion matrices and error analysis are discussed.
- [ ] Privacy flags are manually reviewed.
- [ ] Bias and representation limitations are discussed.
- [ ] No fabricated scores or unsupported ethical claims are included.
- [ ] The limitations of the 500-record dataset and multilingual BERT are acknowledged.

---

## 15. References and software documentation

Use the exact sources and versions accessed during your experiment. Useful foundational references include:

1. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” in *Proceedings of NAACL-HLT*, 2019.
2. F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. T. Wolf et al., “Transformers: State-of-the-Art Natural Language Processing,” in *Proceedings of EMNLP: System Demonstrations*, 2020.
4. Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
5. Scikit-learn documentation: https://scikit-learn.org/stable/

**Dataset citation:** Add the original source, collection method, and any dataset citation required by the data provider or your institution. The researcher-supplied CSV filename alone is not a complete dataset citation.
