# Handwritten Digit Recognition

A junior machine-learning learning project with an original CNN notebook and a reproducible classical ML baseline.

## Reproducible baseline

The new AI-assisted baseline uses scikit-learn's built-in 1,797 grayscale 8×8 handwritten digit samples, with a stratified 80/20 train/test split, feature scaling fitted only on training data, and a support vector classifier. No external dataset download or network API is required.

### Run

```bash
pip install -r requirements.txt
python digit_baseline.py
python -m unittest test_digit_baseline.py -v
```

### Evaluation

- Train samples: 1437
- Held-out test samples: 360
- Test accuracy: **98.06%** (seed 42, scikit-learn 1.8.0)
- Macro F1: **0.9805**
- Full per-class metrics and confusion matrix: [digit_metrics.json](digit_metrics.json)

These results describe the 8×8 scikit-learn benchmark, not the CNN or MNIST. They are not proof of performance on arbitrary handwritten images.

## Original CNN experiment

[Digit_Recognizer.ipynb](Digit_Recognizer.ipynb) explores a TensorFlow/Keras convolutional neural network. It is preserved as an earlier learning exercise. The original notebook relies on a local image directory, and its final evaluation uses the validation split rather than an independent test set. It is not the reproducible benchmark reported above.

## Next improvements

- Replace local paths with a configurable dataset loader.
- Use a genuinely independent test set for the CNN, and report its performance separately.
- Add confusion-matrix visualization and a model comparison.
- Publish a small inference demo after validating preprocessing on unseen images.

The updated baseline includes three automated checks. The older CNN notebook has not been rerun as part of this update.
