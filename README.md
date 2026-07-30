# MNIST Digit Recognition

A beginner-to-intermediate multiclass-classification project. It recognizes
handwritten digits (0-9) from 28x28 pixel images using a random forest - a
classical alternative to the CNNs usually used for MNIST.

This project is educational only.

## Dataset

Download Kaggle's [MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
and place both files at:

```text
data/raw/mnist_train.csv
data/raw/mnist_test.csv
```

With the Kaggle CLI:

```bash
kaggle datasets download -d oddrationale/mnist-in-csv -p data/raw --unzip
```

The dataset ships an official 60,000-image train set and 10,000-image test set,
so no train/test split is made here - the provided split is used directly. Each
row is a `label` plus 784 pixel values (0-255).

## Workflow

1. Load the pre-split train and test CSVs.
2. Separate the 784 pixel features from the digit label.
3. Train a random forest (pixel values need no scaling for a tree model).
4. Compare against a majority-class dummy model.
5. Evaluate on the official test set with accuracy and macro precision/recall/F1
   and a 10x10 confusion matrix.

## Results

| Measurement | Result |
|---|---:|
| Dummy test accuracy | 11.4% |
| Random forest test accuracy | 97.0% |
| Macro F1 | 0.97 |

97% from a plain random forest is a strong classical baseline. Most remaining
confusion is between visually similar digits such as 4/9 and 3/5. A CNN would
push higher, which is the obvious next step.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Training on 60,000 images takes roughly a minute. The confusion matrix is written
to `reports/figures/confusion_matrix.png`.

## Layout

```text
data/raw/         downloaded train/test CSVs (git-ignored - see Dataset above)
src/preprocess.py loading the pre-split train and test sets
src/train.py      model, training, evaluation, figure
src/evaluate.py   classification metric helpers
main.py           entry point
```

## Why this project

Inspired by the many classmate MNIST/CNN projects (e.g. aadvikmazumdar's
`MNIST_Classification`, Adish7Pandya's `ai-mnist-classifier`, adityaxdubey's
`cifar-cnn-classifier`). This version stays at the scikit-learn level of the
sibling `ml-*` folders instead of pulling in a deep-learning dependency.
