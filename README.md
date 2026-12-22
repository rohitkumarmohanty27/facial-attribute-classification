# Age, gender and eyeglasses classification from facial images

A multi-task **PyTorch** project comparing a custom CNN, VGG16 and ResNet50. One shared backbone feeds separate heads for age group, gender and eyeglasses.

## Results

Test accuracy, best run per model (1,080 test images per dataset):

| Task | Custom CNN | ResNet50 | **VGG16** |
|---|---|---|---|
| Eyeglasses (CelebA) | 89.7% | 97.4% | **98.5%** |
| Gender (CelebA) | 82.2% | 93.5% | **94.6%** |
| Gender (UTKFace) | 83.9% | 90.4% | **93.9%** |
| Age, 5 groups (UTKFace) | 38.7% | 47.6% | **55.8%** |
| **Average accuracy** | 73.6% | 82.2% | **85.7%** |
| **Average F1** | 0.730 | 0.823 | **0.856** |

Transfer learning gives a clear gain on every task. Age is much the hardest: 55.8% against 20% by chance.

![F1 by task and model](images/f1_by_task.png)
![VGG16 age confusion matrix](images/vgg16_confusion_age.png)

## Method

1. **Data:** 14,400 images, sampled from about 220,000 across the two datasets. The subsets are balanced: 7,200 from UTKFace by age group and gender, and 7,200 from CelebA by eyeglasses and gender.
2. **Split:** 70/15/15, stratified.
3. **Models:** a custom CNN tuned over three runs, plus VGG16 and ResNet50 pre-trained on ImageNet with the last block or stage unfrozen.
4. **Training:** AdamW, warm-up with cosine decay, focal loss for age, label smoothing, weighted task losses.
5. **Explainability:** Grad-CAM and SHAP on sample test images.

## Known issues

- **Best-epoch weights.** In the original run, the restore step did not copy the weights on CPU, so the reported scores come from the last epoch trained. For VGG16 that is epoch 15 (validation F1 0.859) instead of epoch 10 (0.864). The code is fixed; the scores have not been regenerated.
- **SHAP.** The original run produced blank maps because newer SHAP versions return an extra class dimension. The fix was tested on the trained VGG16 age model and gives non-blank attributions.
- **Grad-CAM.** In the five VGG16 age examples, attention falls mostly on the forehead, hairline and upper edge of the image. A few examples are not enough to show that the model relies on the right features.

## Responsible use

Labels are binary, dataset-defined and not balanced by ethnicity, and performance across groups was not measured. This is a study project and should not be used to make decisions about people.

## Run it

```bash
pip install -r requirements.txt
```

1. Put the datasets in `notebooks/data/UTKFace` and `notebooks/data/celeba` (`img_align_celeba/` and `Anno/list_attr_celeba.txt`).
2. Run `notebooks/01_balance_datasets.ipynb`.
3. Run `notebooks/02_multitask_classification.ipynb`. Each pre-trained model took hours on a CPU, so a GPU is recommended.

## Data

[UTKFace](https://susanqq.github.io/UTKFace/) and [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), both for non-commercial research only. No face images are included here, and image outputs showing faces were removed from the notebooks.
