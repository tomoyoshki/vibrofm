import torch
import numpy as np
from tqdm import tqdm

# utils
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from vibrofm.engine.knn import knn_label_map, map_labels
from vibrofm.engine.metrics import Metrics
from vibrofm.objectives import pretrain_loss


def eval_task_metrics(labels, predictions, num_classes=None):
    """Accuracy, macro F1 and confusion matrix. `labels` are class indices or one-hot vectors.

    With `num_classes`, the confusion matrix is always num_classes x num_classes, rows and columns in class order,
    even when a class is never seen or never predicted.
    """
    if labels.ndim > 1 and labels.shape[1] > 1:
        labels = labels.argmax(axis=1)
    else:
        labels = labels.reshape(-1)
    mean_acc = accuracy_score(labels, predictions)
    mean_f1 = f1_score(labels, predictions, average="macro", zero_division=1)
    try:
        conf_matrix = confusion_matrix(labels, predictions, labels=None if num_classes is None else list(range(num_classes)))
    except Exception:
        conf_matrix = []

    return mean_acc, mean_f1, conf_matrix


def evaluate(cfg, model, augmenter, dataloader, loss_fn):
    """Evaluate a classifier on a dataloader. Returns `Metrics` (`.acc`, `.f1`, `.confusion`, ...).

    Inputs get the FFT only (no augmentation).
    """
    model.eval()

    losses = []
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for time_inputs, labels, _ in tqdm(dataloader, total=len(dataloader), leave=False, disable=not getattr(cfg, "progress", True)):
            freq_inputs, labels = augmenter.forward("no", time_inputs, labels)
            logits = model(freq_inputs).logits

            losses.append(loss_fn(logits, labels).item())

            predictions = logits.argmax(dim=1, keepdim=False)
            labels = labels.argmax(dim=1, keepdim=False) if labels.dim() > 1 else labels

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    mean_loss = np.mean(losses)
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = eval_task_metrics(all_labels, all_predictions, num_classes=logits.shape[1])
    return Metrics.from_task_metrics(mean_loss, metrics)


def eval_pretrained_model(cfg, framework, estimator, augmenter, dataloader, loss_fn):
    """Evaluate a pretrained model: mean pretraining loss, and a KNN classifier on its embeddings.

    `estimator` is a KNN fitted on training-set embeddings (see `knn.compute_knn`).
    Returns `Metrics` with the mean pretraining loss and the KNN accuracy, F1 and confusion matrix.
    """
    framework.eval()

    label_map = knn_label_map(cfg)  # the classes the KNN was fitted on (see knn.compute_knn)
    embeddings = []
    labels = []
    losses = []
    with torch.no_grad():
        for time_inputs, batch_labels, _ in tqdm(dataloader, total=len(dataloader), leave=False, disable=not getattr(cfg, "progress", True)):
            keep, classes = map_labels(batch_labels.cpu().numpy(), label_map)
            labels.append(classes)

            # pretraining loss, on every window
            losses.append(pretrain_loss(cfg, framework, augmenter, loss_fn, time_inputs).item())

            # features for the KNN classifier, of the windows that belong to one of its classes
            freq_inputs = augmenter.forward("no", time_inputs)
            embeddings.append(framework.backbone(freq_inputs).features.detach().cpu().numpy()[keep])

    # KNN predictions
    embeddings = np.concatenate(embeddings)
    labels = np.concatenate(labels)
    predictions = estimator.predict(embeddings)

    mean_loss = np.mean(losses)
    metrics = eval_task_metrics(labels, predictions, num_classes=len(label_map))
    return Metrics.from_task_metrics(mean_loss, metrics)


def val_and_logging(cfg, epoch, writer, model, augmenter, val_loader, test_loader, loss_fn, train_loss, estimator=None):
    """Evaluate on the validation (and test) loader, log the results, and return them.

    Pretraining evaluates the pretraining loss and a KNN classifier (`estimator`); finetuning and
    supervised training evaluate the classifier itself. `test_loader` and `writer` (TensorBoard) may be None.

    Returns a record: {"epoch", "train_loss", "val_loss", "val_acc", "val_f1", "val_confusion",
    "test_..." (if test_loader), "val_metric"} where val_metric is val accuracy.
    """

    def run_eval(loader):
        if loader is None:
            return None
        if cfg.train_mode == "supervised" or cfg.stage == "finetune":
            return evaluate(cfg, model, augmenter, loader, loss_fn)
        return eval_pretrained_model(cfg, model, estimator, augmenter, loader, loss_fn)

    val, test = run_eval(val_loader), run_eval(test_loader)

    record = {"epoch": epoch, "train_loss": float(train_loss), **val.to_record("val")}
    if test is not None:
        record.update(test.to_record("test"))
    record["val_metric"] = val.main

    val.log("Val", writer, epoch)
    if test is not None:
        test.log("Test", writer, epoch)
    return record
