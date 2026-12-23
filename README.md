# Plant Disease Detection with Deep Learning

Group project (5 members) for the Deep Learning module (CS826), MSc Advanced Computer Science, University of Strathclyde.

This project compares four deep learning models for classifying plant leaf images into 15 classes of diseased and healthy pepper, potato and tomato leaves. A CNN trained from scratch is compared with three ImageNet-pretrained models (VGG16, ResNet50 and EfficientNetB0) under the same training setup. **EfficientNetB0 performed best, with 97.7% validation accuracy, while also being the smallest and fastest model to train.**

**Tech:** Python · TensorFlow / Keras · scikit-learn · Matplotlib / Seaborn · Google Colab (GPU)

## Results

| Model | Validation accuracy | Train accuracy | Validation loss | Training time | Parameters |
| --- | --- | --- | --- | --- | --- |
| **EfficientNetB0** | **97.72%** | 97.28% | **0.071** | **389 s** | **4.7M** |
| ResNet50 | 97.38% | 99.77% | 0.086 | 730 s | 24.6M |
| VGG16 | 82.95% | 63.33% | 0.626 | 1,144 s | 21.1M |
| CNN (from scratch) | 64.70% | 87.21% | 1.370 | 427 s | 22.2M |

Raw numbers: [`results/model_results.csv`](results/model_results.csv).

**Key findings**

- **Transfer learning made the biggest difference.** Both fine-tuned pretrained models passed 97%, compared with under 65% for the CNN trained from scratch.
- **EfficientNetB0 gave the best accuracy-to-cost trade-off:** the highest validation accuracy with about a fifth of ResNet50's parameters and about half its training time.
- **The CNN overfitted:** 87% on training data but 65% on validation, with validation loss staying high (1.37).
- **ResNet50 also memorised the training set** (99.8% train vs 97.4% validation), while EfficientNetB0's train and validation accuracy stayed close.

![EfficientNetB0 training curves](images/efficientnetb0_training_curves.png)

The dip at epoch 6 is where the second, fine-tuning stage begins, with a lower learning rate and some backbone layers unfrozen; the model recovers and keeps improving.

![EfficientNetB0 confusion matrix](images/efficientnetb0_confusion_matrix.png)

EfficientNetB0 reached a macro-average F1 of 0.98. The hardest classes were Tomato Early Blight and Tomato Target Spot (F1 0.92 each), which have visually similar leaf lesions.

## Dataset

- [PlantVillage plant disease dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) (`emmarex/plantdisease`).
- **20,638 images in 15 classes:** pepper (bacterial spot, healthy), potato (early blight, late blight, healthy) and tomato (bacterial spot, early blight, late blight, leaf mould, Septoria leaf spot, spider mites, target spot, yellow leaf curl virus, mosaic virus, healthy).
- Leaves are photographed on plain backgrounds under controlled lighting.
- Not included in this repository; the notebook downloads it with the Kaggle API.

## Method

1. **Data loading:** `ImageDataGenerator.flow_from_directory`, images resized to 224×224, 80/20 train/validation split with a fixed seed. No data augmentation, so every model sees the same data.
2. **Models:**
   - **CNN:** 3 convolution + max-pooling blocks (32, 64, 128 filters), a 256-unit dense layer and dropout 0.5.
   - **VGG16:** frozen ImageNet base, with a new dense head.
   - **EfficientNetB0 and ResNet50:** ImageNet base with global average pooling, a 512-unit dense layer and dropout 0.5.
3. **Training:** Adam optimiser, categorical cross-entropy, batch size 32.
   - CNN and VGG16: 10 epochs.
   - EfficientNetB0 and ResNet50: two stages. 5 epochs with the backbone frozen, then 10 epochs of fine-tuning (the last 30 layers for EfficientNetB0, the last 20 for ResNet50) at a learning rate of 1e-5.
4. **Evaluation:** accuracy and loss curves per epoch, training time, then a confusion matrix and per-class classification report for the best model.

## Limitations

- **No separate test set.** Models were compared and the best one was chosen on the same validation set, so the reported accuracy is slightly optimistic. A held-out test split would give a fairer final number.
- **One preprocessing function for every model.** All models used EfficientNet's preprocessing, but VGG16 and ResNet50 expect their own. This likely held VGG16 back in particular.
- **Lab images only.** PlantVillage photos have plain backgrounds and even lighting; accuracy on real field photos is known to be much lower.
- **No data augmentation**, which would probably reduce the CNN's overfitting.

## Running the notebook

The notebook was written for Google Colab with a GPU runtime.

1. Create a Kaggle API token (Kaggle → Settings → API → Create new token) to get `kaggle.json`.
2. Open `plant_disease_detection.ipynb` in Colab and upload `kaggle.json` when the first cell asks for it. **Never commit this file**; it contains your secret key.
3. Run the cells in order. They download and unzip the dataset, then train and evaluate each model.

## Team and my role

Five MSc students worked on this project, splitting the work between the code, methodology, results, comparison and discussion.

**My role (Surya Subramanian):** results analysis. I interpreted the training and validation curves, the confusion matrix and the model outputs, and wrote the results section explaining how each model learned and where it struggled.

[GitHub](https://github.com/SURYA28052003) · [LinkedIn](https://www.linkedin.com/in/surya--subramanian/) · subrasurya2805@gmail.com
