[README.md](https://github.com/user-attachments/files/31425146/README.md)
# Pediatric Chest X-Ray Pneumonia Classification and Explainability

An end-to-end medical-imaging classification project built with **Python and PyTorch**. The project uses transfer learning with a pretrained ResNet18 to distinguish pediatric chest X-rays labelled **Normal** or **Pneumonia**, followed by patient-level validation, threshold analysis, independent test evaluation, systematic error analysis, and Grad-CAM explainability.

> **Important:** This is an educational research prototype. It is not a medical device and must not be used for diagnosis or clinical decision-making.

## Project objectives

This project was designed to answer two questions:

1. Can a transfer-learning model distinguish pneumonia-labelled chest X-rays from normal chest X-rays?
2. Does the model appear to use meaningful thoracic regions, or could it be learning dataset-specific shortcuts?

The emphasis is not only on model performance, but also on robust evaluation and honest analysis of failure modes.

## Key results

### Independent test set

The final model and decision threshold were selected using validation data before the test set was evaluated.

| Metric | Test result |
|---|---:|
| ROC-AUC | **0.9541** |
| Accuracy | **84.62%** |
| Sensitivity | **99.49%** |
| Specificity | **59.83%** |
| Precision | **80.50%** |
| F1 score | **88.99%** |

At the locked pneumonia threshold of `0.40`, the test confusion matrix contained:

| | Predicted normal | Predicted pneumonia |
|---|---:|---:|
| Actual normal | 140 | 94 |
| Actual pneumonia | 2 | 388 |

The model detected 388 of 390 pneumonia-labelled images, but incorrectly flagged 94 of 234 normal images. Its high ROC-AUC indicates strong ranking performance, while the low test specificity shows that the validation-selected operating threshold did not transfer reliably to the independent test split.

### Validation performance after fine-tuning

| Metric | Validation result |
|---|---:|
| ROC-AUC | **0.9968** |
| Accuracy | **97.0%** |
| Sensitivity | **96.9%** |
| Specificity | **97.4%** |
| F1 score | **98.0%** |

The difference between validation and test performance is a central finding of the project. It suggests distribution shift, probability miscalibration, dataset-specific shortcuts, or a combination of these factors.

## Dataset

The project uses the [Chest X-Ray Images (Pneumonia) dataset on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), derived from the dataset published with Kermany et al. and also available through [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2).

The images are anterior-posterior chest radiographs from pediatric patients and are organised into two classes:

- `NORMAL`
- `PNEUMONIA`

### Original folder distribution

| Split | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

The supplied validation set contains only 16 images, making it unsuitable for stable model selection. A new patient-grouped validation set was therefore created from the original training data, while the original test set remained untouched until final evaluation.

The training data are also imbalanced: approximately 74% of the original training images belong to the pneumonia class.

## Methodology

### 1. Exploratory data analysis

The notebook examines:

- Class distribution
- Representative images from both classes
- Image width and height
- Aspect-ratio distributions
- Differences between normal and pneumonia image formats

Normal and pneumonia images showed noticeably different average dimensions and aspect ratios. This is a potential source of dataset bias because the model may partially learn acquisition or preprocessing characteristics rather than pathology.

### 2. Patient-level validation split

Patient identifiers were extracted from image filenames and used as groups during splitting. `StratifiedGroupKFold` was used to preserve class proportions while preventing images from the same inferred patient from appearing in both training and validation sets.

This reduces the risk of patient leakage, where a model appears to generalise because it has already seen a highly similar image from the same patient.

### 3. Preprocessing

All images were processed using TorchVision transforms:

- Conversion from one grayscale channel to three identical channels
- Resize to `224 × 224`
- Conversion to PyTorch tensors
- ImageNet mean and standard-deviation normalization
- Small random rotations of up to 5° for training images only

Three channels and ImageNet normalization were used because the model started from ImageNet-pretrained weights. Validation and test images received deterministic preprocessing without random augmentation.

### 4. Transfer learning

The model uses an ImageNet-pretrained **ResNet18**.

The original 1,000-class ImageNet classifier was replaced with:

```text
Dropout(p=0.30)
Linear(512 → 2)
```

The two outputs represent Normal and Pneumonia.

Training was performed in two stages:

1. **Frozen-backbone stage:** only the new classification head was trained for five epochs.
2. **Fine-tuning stage:** the final ResNet block (`layer4`) and classification head were trained for three additional epochs using smaller learning rates.

Batch-normalization statistics were kept fixed during fine-tuning to reduce instability.

### 5. Class-imbalance handling

Balanced class weights were applied through weighted cross-entropy loss. Errors on the less frequent normal class therefore contributed more strongly than they would with an unweighted loss.

The model was optimized using AdamW. The fine-tuning learning rates were smaller for pretrained features than for the classification head, allowing the network to adapt gradually without destroying useful pretrained representations.

### 6. Evaluation

Performance was evaluated using:

- Accuracy
- Sensitivity (recall for pneumonia)
- Specificity
- Precision
- F1 score
- ROC-AUC
- Confusion matrices
- ROC curves

A majority-class baseline was included to demonstrate why accuracy alone is misleading on an imbalanced dataset.

### 7. Threshold selection

The model outputs a pneumonia score for each image. Several validation thresholds were compared to examine the sensitivity-specificity trade-off.

A threshold of `0.40` was selected before test evaluation because the project treated the system as a screening-support prototype and required validation sensitivity of at least 98% while retaining the strongest available specificity among the representative qualifying thresholds.

The independent test results demonstrated that this operating threshold did not transfer reliably: sensitivity remained extremely high, but specificity fell substantially.

### 8. Error analysis

The test probability distributions and individual errors were inspected. The main finding was that many false-positive normal images received pneumonia scores close to `1.0` rather than scores close to the decision boundary.

This indicates model overconfidence and suggests that the problem cannot be resolved simply by making a small threshold adjustment.

### 9. Grad-CAM explainability

Grad-CAM was applied to the final convolutional layer of ResNet18 for representative:

- True positives
- True negatives
- False positives
- False negatives

The heatmaps often concentrated within the thoracic region, but attention was not consistently restricted to clinically relevant bilateral lung areas. Some maps were diffuse or emphasized the upper thorax, mediastinum, spine, diaphragm, image boundaries, or a single lung.

These findings suggest that the model may partially rely on anatomical, positional, or acquisition-related features rather than exclusively on pneumonia-specific abnormalities. Grad-CAM is a coarse qualitative tool and should not be interpreted as clinical lesion localization.

## Main conclusions

1. Transfer learning produced strong discrimination on both validation and test data.
2. Fine-tuning the final ResNet block improved internal validation performance.
3. The independent test ROC-AUC of 0.9541 shows that the model retained strong ranking ability.
4. The validation-selected threshold produced very high test sensitivity but poor specificity.
5. The model was highly confident on many false positives, indicating overconfidence or distribution shift.
6. Grad-CAM did not show consistently pathology-specific attention.
7. Strong internal validation metrics alone are insufficient evidence of clinical generalization.

## Limitations

- The dataset represents a limited pediatric population and cannot be assumed to generalize to adults.
- Training and validation images originate from the same source distribution.
- The independent test split differs substantially from the development data.
- Normal and pneumonia images have different size and aspect-ratio distributions.
- Patient groups were inferred from filename patterns rather than verified clinical identifiers.
- The model was not externally validated on images from another institution.
- Predicted scores were not calibrated as clinical probabilities.
- Grad-CAM provides coarse qualitative explanations, not lesion annotations.
- No radiologist reviewed the model explanations or error cases.

## Repository contents

```text
Pneumonia-ML-Project/
├── pneumonia_classification.ipynb   # Complete analysis and modelling workflow
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── LICENSE                          # Project licence, if included
```

The dataset and trained model weights are not included in the repository.

## Running the project

### Recommended: Kaggle Notebook

1. Create or open a Kaggle Notebook.
2. Attach the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
3. Upload or import `pneumonia_classification.ipynb`.
4. Enable a GPU accelerator.
5. Run the notebook cells in order.

The attached dataset is normally available at:

```text
/kaggle/input/chest-xray-pneumonia/chest_xray
```

### Local environment

```bash
git clone https://github.com/GonDragon33/Pneumonia-ML-Project.git
cd Pneumonia-ML-Project
python -m venv .venv
```

Activate the environment and install the dependencies:

```bash
pip install -r requirements.txt
jupyter notebook
```

The dataset path must be updated when running outside Kaggle.

## Dependencies

Core packages include:

```text
torch
torchvision
numpy
pandas
matplotlib
scikit-learn
Pillow
kagglehub
```

## Reproducibility

- Random seed: `42`
- Input resolution: `224 × 224`
- Architecture: ImageNet-pretrained ResNet18
- Optimizer: AdamW
- Loss: weighted cross-entropy
- Frozen-head training: 5 epochs
- Final-block fine-tuning: 3 epochs
- Selected pneumonia threshold: `0.40`

Exact results may vary slightly across hardware and library versions.

## Potential future work

- External validation on an independent hospital dataset
- Probability calibration and calibration-error analysis
- Lung segmentation or masking to reduce non-lung shortcuts
- Preservation of native aspect ratio during preprocessing
- Comparison with DenseNet121 or medically pretrained encoders
- DICOM ingestion and metadata-aware quality checks
- Confidence intervals obtained through stratified bootstrapping

## Author

**Gonzalo Prieto**  
[GitHub profile](https://github.com/GonDragon33)

## Acknowledgements

- Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*.
- [Chest X-Ray Images (Pneumonia), Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [Original dataset record, Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2)

## Disclaimer

This repository is intended solely for education and research. The model has not been clinically validated or approved for medical use and must not be used to diagnose, screen, or guide treatment for any patient.
