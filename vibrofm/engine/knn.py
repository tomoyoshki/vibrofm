import numpy as np
from sklearn.neighbors import KNeighborsClassifier


def class_indices(labels):
    """Class index per row, from one-hot rows or from class indices of any shape."""
    labels = np.asarray(labels)
    if labels.ndim > 1 and labels.shape[1] > 1:
        return labels.argmax(axis=1)
    return labels.reshape(-1).astype(int)


def knn_label_map(cfg):
    """{label of a window: class of the task} for the KNN probe; labels missing from it are left out.

    The pretraining pool labels its windows with the indices of the task's `class_names` (MOD: 0-6 for
    Polaris ... walk), plus vehicles the task does not have (MOD: bicycle 7, forester 8, pickup 9, scooter 10).
    The probe is scored on the validation and test windows, which hold only the task's classes, so it learns
    those classes only. Otherwise it would predict, say, a bicycle for a window that can only be one of 7 classes.
    """
    return {label: label for label in range(len(cfg.dataset_config[cfg.task]["class_names"]))}


def map_labels(labels, label_map):
    """(kept rows, their classes): the rows whose label is in `label_map`, mapped to the task's classes."""
    labels = class_indices(labels)
    keep = np.isin(labels, list(label_map))
    return keep, np.array([label_map[label] for label in labels[keep]], dtype=int)


def compute_knn(cfg, backbone, augmenter, train_loader):
    """Fit a scikit-learn KNN classifier on the backbone features of a loader.

    The KNN inputs are `BackboneOutput.features`, and its targets the task's classes: labels are mapped with
    `knn_label_map`, and windows of other vehicles are left out. Used as the pretraining probe
    (see `evaluation.eval_pretrained_model`).
    """
    backbone.eval()
    label_map = knn_label_map(cfg)

    features = []
    labels = []
    for time_inputs, batch_labels, _ in train_loader:
        # FFT and move to the device
        freq_inputs, _ = augmenter.forward("no", time_inputs, batch_labels)

        keep, classes = map_labels(batch_labels.detach().cpu().numpy(), label_map)
        features.append(backbone(freq_inputs).features.detach().cpu().numpy()[keep])
        labels.append(classes)

    features = np.concatenate(features)
    labels = np.concatenate(labels)

    estimator = KNeighborsClassifier()
    estimator.fit(features, labels)

    return estimator
