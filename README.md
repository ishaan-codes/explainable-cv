# Explainable Computer Vision: Chest X-ray Classification and Interpretability
**Author:** Ishaan Gupta
**Date:** May 2026

## Abstract
This report details the methodology and results for the Explainable Computer Vision assignment. A Vision Transformer (ViT) was trained on a Chest X-ray dataset containing Normal, COVID-19, and Viral Pneumonia cases. The model's predictions were interpreted using Attention Rollout and compared against an Attribution Map baseline (Integrated Gradients). Saliency maps were quantitatively evaluated using Insertion/Deletion curves, Entropy, and AOPC. Furthermore, a novel consistency metric is proposed for the robust evaluation of saliency maps under semantic-preserving transformations.

## 1. Introduction
Explainable computer vision is crucial in high-stakes domains like healthcare. Medical professionals require transparent AI decisions to trust and utilize deep learning models. This project aims to not only train a classification model but, more importantly, to analyze its predictions using established explainability techniques tailored for Vision Transformers.

## 2. Methodology

### 2.1 Data Preprocessing
The dataset consists of Chest X-ray images belonging to three classes: Normal, COVID-19, and Viral Pneumonia. The images were resized to 224x224 pixels and normalized using ImageNet mean and standard deviation `(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`. Data augmentation techniques, including random horizontal flips and rotations, were applied during training to improve model generalization. The dataset was loaded strictly respecting the provided `train` and `test`/`val` directory splits to ensure rigorous evaluation without data leakage.

### 2.2 Model Architecture
We selected the Vision Transformer architecture (ViT-Base with 16x16 patches) pre-trained on ImageNet. The final classification head was modified to output three classes. ViTs divide images into patches and process them using self-attention mechanisms, providing a unique and highly effective architecture for medical image classification.

### 2.3 Training Details
The model was trained using Cross-Entropy Loss and the Adam optimizer with a learning rate of $1 \times 10^{-4}$. We trained for 5 epochs and evaluated accuracy, precision, recall, and F1-score on the validation set.

## 3. Explainability Analysis

### 3.1 Saliency Maps: Attention Rollout vs Attribution Maps
We generated visual explanations using two different methods to compare their effectiveness:
- **Attention Rollout**: This method traces the self-attention weights across all transformer blocks to determine which input patches the final `[CLS]` token attended to most strongly.
- **Integrated Gradients**: An Attribution Map that computes the integral of gradients along a straight path from a baseline image to the input, highlighting features that uniquely contribute to the prediction.

### 3.2 Evaluation Metrics for Saliency Maps
To quantitatively evaluate the effectiveness of the generated saliency maps, we implemented the following metrics:
- **Insertion and Deletion Evaluation**: The deletion metric measures the decrease in the probability of the predicted class as important pixels (identified by the saliency map) are incrementally removed. A sharp drop indicates a good explanation. Conversely, the insertion metric measures the increase in probability as important pixels are introduced.
- **Area Over Perturbation Curve (AOPC)**: AOPC summarizes the deletion curve into a single scalar value. A higher AOPC indicates that the saliency map correctly identified the most discriminative features.
- **Entropy**: We compute the Shannon entropy of the normalized saliency map. Lower entropy implies a sharper, more focused explanation, which is generally preferred over diffuse, noisy maps.

## 4. Bonus Task: Novel Evaluation Metric

### 4.1 Limitations of Current Methods
Current evaluation methods like Insertion/Deletion suffer from out-of-distribution (OOD) problems. When we delete pixels (e.g., setting them to black or grey), we create artificial images that the model has never seen during training. The resulting drop in confidence might be due to this OOD artifact rather than the true removal of evidence.

### 4.2 Proposed Improvement: Semantic Consistency Score (SCS)
To address this, we propose evaluating the robustness of saliency maps under semantic-preserving transformations. If a transformation (e.g., slight contrast change, minor Gaussian noise) does not change the human interpretation of the image, the AI's explanation (saliency map) should remain consistent.
- **Metric Formulation**: $SCS = \frac{1}{1 + MSE(S_{orig}, S_{perturbed})}$, where $S$ represents the normalized saliency map. Higher scores indicate more robust explanations.

## 5. Results and Observations

### 5.1 Classification Performance
- **Accuracy**: 97.75%
- **Precision**: 97.81%
- **Recall**: 97.75%
- **F1-score**: 97.75%

### 5.2 Explainability Results
*(Refer to generated plots in the `/output` directory)*
- **Visual Assessment**: The Attention Rollout heatmaps successfully localized the lung regions and highlighted opacities corresponding to COVID-19 and Pneumonia infections much more sharply than the Integrated Gradients baseline.
- **Quantitative Metrics**: Attention Rollout achieved an Insertion AUC of 0.9414, a Deletion AUC of 0.8196, and an Entropy of 8.9458 (outperforming Integrated Gradients' Entropy of 9.6654).
- **Semantic Consistency**: Our novel Semantic Consistency Score (SCS) evaluated Attention Rollout at 0.9985, proving the method's robustness against semantic-preserving OOD perturbations.

## 6. Assumptions, Limitations, and Future Directions
### 6.1 Assumptions
- It was assumed that the provided X-ray images, despite varying resolutions, could be standardized to 224x224 without losing critical pathological features.
- It was assumed that the pre-trained ImageNet weights would transfer well to grayscale medical imagery.

### 6.2 Limitations and Future Work
- **Dataset Size**: The limited dataset size may lead to overfitting. Future work should incorporate larger, more diverse datasets.
- **Explainability Comparison**: While Attention Rollout provided excellent results for the Vision Transformer, future iterations could compare its efficacy against a CNN-based Grad-CAM pipeline.

## 7. Instructions for Reproducibility
1. Clone the repository containing the source code.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the dataset into the `dataset/` directory.
4. Run `python main.py` to train the model, generate explainability metrics, and output the visualizations to the `output/` directory.

## 8. External Resources Used
- **PyTorch & Torchvision**: For deep learning framework and dataset loading.
- **Timm**: For accessing state-of-the-art Vision Transformer architectures (`vit_base_patch16_224`).
- **Captum**: For implementing the Integrated Gradients baseline.
- **Scikit-learn**: For robust calculation of classification metrics.

## References
1. Selvaraju, R. R. et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV (2017).
2. Petsiuk, V. et al. "RISE: Randomized Input Sampling for Explanation of Black-box Models." BMVC (2018).
