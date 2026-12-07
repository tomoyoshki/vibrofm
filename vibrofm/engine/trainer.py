"""Training loops.

All stages share one epoch loop (`BaseTrainer.fit`):

    for epoch in range(epochs):            # epochs come from the config (load_config(epochs=...))
        train_one_epoch()                  # train_step() on every batch (or the first max_batches), with a progress bar
        if epoch % val_every == 0 or last epoch:
            record = validate()            # metrics dict, also logged and sent to TensorBoard
            save "latest" checkpoint; save "best" if the record improved
        lr_scheduler.step(epoch)

The stages differ only in what they train and how a batch becomes a loss:

| Trainer           | stage    | trains                              | batch -> loss                           | validation              |
|-------------------|----------|-------------------------------------|-----------------------------------------|-------------------------|
| PretrainTrainer   | pretrain | backbone (patch embedding frozen)   | 2 random views -> FOCAL loss            | KNN on embeddings       |
| FinetuneTrainer   | finetune | classifier head only                | FFT -> logits -> cross-entropy          | accuracy / F1           |
| SupervisedTrainer | train    | whole model                         | fixed augmentation -> logits -> loss    | accuracy / F1           |
"""

import itertools
import logging
import time

import numpy as np
import torch
from tqdm import tqdm

from vibrofm.config import get_epochs
from vibrofm.engine import runs
from vibrofm.engine.checkpoint import class_layer_state, freeze_patch_embedding, load_weights, set_learnable_params_finetune
from vibrofm.engine.embeddings import extract_embeddings
from vibrofm.engine.evaluation import val_and_logging
from vibrofm.engine.knn import compute_knn
from vibrofm.engine.lr_scheduler import define_lr_scheduler
from vibrofm.engine.optimizer import define_optimizer
from vibrofm.objectives import build_framework, pretrain_loss


class BaseTrainer:
    """Shared epoch loop, checkpointing, and history. Subclasses define what one step does.

    Args:
        cfg: config from `load_config`.
        augmenter: `Augmenter(cfg)`; turns raw batches into FFT inputs.
        loss_fn: from `build_loss(cfg)`.
        run_dir: folder for checkpoints (see `engine.runs`); None = do not save.
        writer: optional TensorBoard SummaryWriter.
    """

    default_val_every = 1

    def __init__(self, cfg, augmenter, loss_fn, *, run_dir=None, writer=None):
        self.cfg = cfg
        self.augmenter = augmenter
        self.loss_fn = loss_fn
        self.run_dir = run_dir
        self.writer = writer
        self.history = []  # one metrics record per validation

    # ---- implemented by each stage
    def train_step(self, batch):
        """Run forward/backward/update on one batch; return the loss as a float."""
        raise NotImplementedError

    def validate(self, epoch, train_loss, train_loader, val_loader, test_loader):
        """Return a metrics record (see `evaluation.val_and_logging`)."""
        raise NotImplementedError

    def is_improvement(self, record):
        """Whether `record` is the best so far (decides the "best" checkpoint)."""
        raise NotImplementedError

    def module_to_save(self):
        return self.model

    # ---- shared
    def checkpoint_path(self, which):
        return None if self.run_dir is None else runs.checkpoint_path(self.cfg, self.run_dir, which)

    def save(self, which):
        path = self.checkpoint_path(which)
        if path is not None:
            torch.save(self.module_to_save().state_dict(), path)

    def train_one_epoch(self, epoch, train_loader, epochs=1):
        """`train_step` on every batch of `train_loader`, with a progress bar (`cfg.progress`). Returns the mean loss."""
        self.model.train()
        losses = []
        num_batches = len(train_loader)
        bar = tqdm(train_loader, total=num_batches, desc=f"epoch {epoch + 1}/{epochs}",
                   disable=not getattr(self.cfg, "progress", True))
        for i, batch in enumerate(bar):
            loss = self.train_step(batch)
            losses.append(loss)
            bar.set_postfix(loss=f"{np.mean(losses):.2f}", refresh=False)
            if self.writer is not None and i % 200 == 0:
                self.writer.add_scalar("Train/Train loss", loss, epoch * num_batches + i)
        return float(np.mean(losses))

    def fit(self, train_loader, val_loader, test_loader=None, *, val_every=None, max_batches=None):
        """Train for the configured number of epochs. Returns the list of validation records.

        The epoch count comes from the config so the LR schedule matches it; set it with
        `load_config(..., epochs=N)`.

        `max_batches`: use at most this many batches of each loader per epoch, for a quick run (for example 10).
        It applies to training and to the evaluation inside `fit` (validation, test and, when pretraining, the
        KNN probe), so the validation numbers of such a run are rough. None uses every batch.

        A progress bar shows each epoch's training batches and the running mean loss; `load_config(...,
        progress=False)` hides it.
        """
        if max_batches is not None:
            train_loader, val_loader = LimitedLoader(train_loader, max_batches), LimitedLoader(val_loader, max_batches)
            test_loader = None if test_loader is None else LimitedLoader(test_loader, max_batches)
        epochs = get_epochs(self.cfg)
        val_every = self.default_val_every if val_every is None else val_every
        logging.info(f"Training {type(self).__name__} for {epochs} epoch(s), validating every {val_every}")

        start = time.time()
        for epoch in range(epochs):
            if epoch > 0:
                logging.info("-" * 40 + f"Epoch {epoch}" + "-" * 40)

            epoch_start = time.time()
            train_loss = self.train_one_epoch(epoch, train_loader, epochs)
            logging.info(f"Epoch {epoch} train loss: {train_loss: .5f} ({time.time() - epoch_start: .1f} s)")

            if epoch % val_every == 0 or epoch == epochs - 1:
                record = self.validate(epoch, train_loss, train_loader, val_loader, test_loader)
                self.history.append(record)
                self.save("latest")
                if self.is_improvement(record):
                    self.save("best")

            self.lr_scheduler.step(epoch)

        if self.writer is not None:
            self.writer.flush()
        logging.info("-" * 72)
        logging.info(f"Total processing time: {(time.time() - start): .3f} s")
        return self.history


class LimitedLoader:
    """The first `max_batches` batches of a dataloader (new ones every pass when it shuffles). Used by `fit(max_batches=...)`."""

    def __init__(self, loader, max_batches):
        self.loader, self.max_batches = loader, max_batches

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.max_batches)

    def __len__(self):
        return min(len(self.loader), self.max_batches)

    def __getattr__(self, name):  # dataset, batch_size, ... of the wrapped loader
        return getattr(self.loader, name)


class PretrainTrainer(BaseTrainer):
    """Self-supervised FOCAL pretraining of a backbone.

    Each step draws two random augmentations of the batch, encodes both with the framework (the backbone,
    then the framework's projection heads), and minimizes the framework's loss (FOCAL's by default). Validation fits a KNN classifier on the
    training-set embeddings and reports its accuracy on val/test. Checkpoints hold the backbone only.
    The "best" checkpoint has the lowest validation pretraining loss.
    """

    default_val_every = 10

    def __init__(self, cfg, backbone, augmenter, loss_fn, *, run_dir=None, writer=None):
        super().__init__(cfg, augmenter, loss_fn, run_dir=run_dir, writer=writer)
        self.framework = build_framework(cfg, backbone)
        self.model = self.framework
        self.optimizer = define_optimizer(cfg, self.framework.parameters())
        self.lr_scheduler = define_lr_scheduler(cfg, self.optimizer)
        freeze_patch_embedding(cfg, self.framework)
        self.best_val_loss = np.inf

    @property
    def backbone(self):
        return self.framework.backbone

    def module_to_save(self):
        return self.framework.backbone

    def train_step(self, batch):
        time_inputs, _, _ = batch
        self.optimizer.zero_grad()
        loss = pretrain_loss(self.cfg, self.framework, self.augmenter, self.loss_fn, time_inputs)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def validate(self, epoch, train_loss, train_loader, val_loader, test_loader):
        if self.writer is not None:  # TensorBoard's embedding projector
            features, labels = extract_embeddings(self.cfg, self.backbone, self.augmenter, val_loader)
            classes = self.cfg.dataset_config[self.cfg.task]["class_names"]
            metadata = [classes[i] for i in labels]
            self.writer.add_embedding(torch.as_tensor(features), metadata=metadata, global_step=epoch, tag="embedding")

        knn_estimator = compute_knn(self.cfg, self.backbone, self.augmenter, train_loader)
        return val_and_logging(
            self.cfg,
            epoch,
            self.writer,
            self.framework,
            self.augmenter,
            val_loader,
            test_loader,
            self.loss_fn,
            train_loss,
            estimator=knn_estimator,
        )

    def is_improvement(self, record):
        if record["val_loss"] < self.best_val_loss:
            self.best_val_loss = record["val_loss"]
            return True
        return False


class FinetuneTrainer(BaseTrainer):
    """Train the classifier head on top of a frozen, pretrained backbone.

    Pass `pretrained=<backbone checkpoint>` to load pretrained weights first (the classifier
    head is not loaded). Only parameters named *class_layer* train.
    The "best" checkpoint has the highest validation accuracy.
    Every checkpoint is saved as two files: the full model, and the class layer only
    (`..._class_layer.pt`), to be loaded on top of the same pretrained backbone.
    """

    augment_option = "no"  # FFT only
    save_class_layer = True  # also save the class layer on its own

    def __init__(self, cfg, model, augmenter, loss_fn, *, pretrained=None, run_dir=None, writer=None):
        super().__init__(cfg, augmenter, loss_fn, run_dir=run_dir, writer=writer)
        self.model = model
        if pretrained is not None:
            logging.info(f"=\tLoading pretrained weights from: {pretrained}")
            load_weights(model, pretrained, include_class_layer=False, device=cfg.device)
        self.optimizer = define_optimizer(cfg, self.trainable_parameters())
        self.lr_scheduler = define_lr_scheduler(cfg, self.optimizer)
        self.best_metric = 0

    @property
    def default_val_every(self):
        return 5 if self.cfg.dataset == "MOD" else 3

    def trainable_parameters(self):
        return set_learnable_params_finetune(self.cfg, self.model)

    def save(self, which):
        super().save(which)
        if self.run_dir is not None and self.save_class_layer:
            path = runs.checkpoint_path(self.cfg, self.run_dir, which, class_layer_only=True)
            torch.save(class_layer_state(self.model), path)

    def prepare_labels(self, labels):
        """Classification trains on class indices (datasets return one-hot vectors)."""
        if labels.dim() > 1 and self.cfg.task in {"vehicle_classification"}:
            labels = labels.argmax(dim=1)
        return labels

    def train_step(self, batch):
        time_inputs, labels, _ = batch
        freq_inputs, labels = self.augmenter.forward(self.augment_option, time_inputs, labels)

        logits = self.model(freq_inputs).logits
        labels = self.prepare_labels(labels)

        loss = self.loss_fn(logits, labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def validate(self, epoch, train_loss, train_loader, val_loader, test_loader):
        return val_and_logging(
            self.cfg,
            epoch,
            self.writer,
            self.model,
            self.augmenter,
            val_loader,
            test_loader,
            self.loss_fn,
            train_loss,
        )

    def is_improvement(self, record):
        metric = record["val_metric"]
        better = metric > self.best_metric
        if better:
            self.best_metric = metric
        return better


class SupervisedTrainer(FinetuneTrainer):
    """Train the whole model from scratch with labels (learn_framework="no", stage="train").

    Uses the fixed augmentations in `<model>.fixed_augmenters` and trains every parameter.
    """

    augment_option = "fixed"
    save_class_layer = False  # the whole model trains, so the class layer alone would be of no use

    def __init__(self, cfg, model, augmenter, loss_fn, *, run_dir=None, writer=None):
        super().__init__(cfg, model, augmenter, loss_fn, run_dir=run_dir, writer=writer)

    def trainable_parameters(self):
        return self.model.parameters()

    def prepare_labels(self, labels):
        return labels


def build_trainer(cfg, model, augmenter, loss_fn, *, pretrained=None, run_dir=None, writer=None):
    """Pick the trainer for `cfg.stage` / `cfg.train_mode`."""
    if cfg.train_mode == "supervised" and cfg.stage == "train":
        return SupervisedTrainer(cfg, model, augmenter, loss_fn, run_dir=run_dir, writer=writer)
    if cfg.stage == "pretrain":
        return PretrainTrainer(cfg, model, augmenter, loss_fn, run_dir=run_dir, writer=writer)
    if cfg.stage == "finetune":
        return FinetuneTrainer(cfg, model, augmenter, loss_fn, pretrained=pretrained, run_dir=run_dir, writer=writer)
    raise ValueError(f"No trainer for stage={cfg.stage}, train_mode={cfg.train_mode}")
