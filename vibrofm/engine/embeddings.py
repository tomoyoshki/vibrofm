"""Embeddings of a dataset split, and t-SNE plots of them.

    embeddings, labels = extract_embeddings(cfg, model, augmenter, test_loader)
    plot_tsne(embeddings, labels, class_names, title="test set")
"""

import numpy as np
import torch
from sklearn.manifold import TSNE

from vibrofm.utils.plot_style import COLORS


def extract_embeddings(cfg, model, augmenter, loader, field="features"):
    """One embedding and one class index per window of `loader`.

    Args:
        cfg: the config from `load_config`.
        model: a backbone, i.e. any model that returns a `BackboneOutput`.
        augmenter: an `Augmenter`. Windows only get the FFT (option "no").
        loader: a dataloader, e.g. `build_dataloader(cfg, "test")`.
        field: the output to collect. `"features"` is all modality features concatenated
            (the class head's input). A modality name such as `"seismic"` gives that
            modality's feature.

    Returns:
        (embeddings, labels): numpy arrays of shape [n, dim] and [n]. One-hot labels become
        class indices.
    """
    modalities = cfg.dataset_config["modality_names"]
    if field not in {"features", *modalities}:
        raise ValueError(f"field must be 'features' or one of {modalities}, got {field!r}")

    model.eval()
    embeddings, labels = [], []
    with torch.no_grad():
        for time_inputs, batch_labels, _ in loader:
            freq_inputs, _ = augmenter.forward("no", time_inputs, batch_labels)
            out = model(freq_inputs)
            if field == "features":
                emb = out.features
            else:
                emb = out.modality_features[field]
            embeddings.append(emb.cpu().numpy())
            labels.append((batch_labels.argmax(dim=1) if batch_labels.dim() > 1 else batch_labels).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


def plot_tsne(embeddings, labels, class_names=None, *, ax=None, title=None, legend=True, every=2, perplexity=20, seed=123):
    """Draw a 2-D t-SNE of `embeddings`, with one color per class.

    The defaults follow the original FOCAL evaluation: every 2nd window, perplexity 20, seed 123.

    Args:
        embeddings: array of shape [n, dim], e.g. from `extract_embeddings`.
        labels: class index of each row, shape [n].
        class_names: legend names, indexed by class. Without them the legend shows the indices.
        ax: matplotlib axes to draw on. By default a new 5 x 5 inch figure.
        title: axes title.
        legend: draw the legend of the classes in the axes.
        every: keep every `every`-th window. t-SNE time grows quickly with the number of points.
        perplexity: passed to scikit-learn's `TSNE`.
        seed: passed to `TSNE` as `random_state`.

    Returns:
        The matplotlib axes. Save the plot with `ax.figure.savefig(path)`.
    """
    import matplotlib.pyplot as plt

    embeddings, labels = np.asarray(embeddings)[::every], np.asarray(labels)[::every]
    points = TSNE(n_components=2, perplexity=perplexity, random_state=seed).fit_transform(embeddings)

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    size = 2.4 * (ax.get_position().width * ax.figure.get_figwidth()) ** 2  # points grow with the axes
    for label in np.unique(labels):
        mask = labels == label
        name = class_names[label] if class_names is not None else str(label)
        ax.scatter(
            points[mask, 0], points[mask, 1], s=size, color=COLORS[int(label) % len(COLORS)],
            edgecolors="white", linewidths=0.4, label=name,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(True)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(fontsize=7, frameon=False)
    return ax
