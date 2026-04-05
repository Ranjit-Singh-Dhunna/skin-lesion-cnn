"""Training and validation loop with checkpointing and early stopping."""

from pathlib import Path

import torch
import torch.nn as nn

from comp472_cnn.eval.metrics import compute_confusion_matrix, compute_metrics
from comp472_cnn.eval.plots import plot_confusion_matrix, plot_training_curves
from comp472_cnn.utils.io import ensure_dir, save_json, save_yaml


class Trainer:
    """Train model with validation, checkpointing, and optional early stopping."""

    def __init__(self, model, train_loader, val_loader, cfg, class_weights=None, class_names=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.class_names = class_names or ["melanoma", "seborrheic_keratosis", "nevus"]
        #self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.mps.is_available() else torch.device("cpu") # prefer MPS over CPU
        self.model.to(self.device)

        training = cfg.get("training", {})
        self.epochs = training.get("epochs", 25)
        self.lr = training.get("lr", 0.001)
        self.weight_decay = training.get("weight_decay", 0.0001)
        self.scheduler_patience = training.get("scheduler_patience", 5)
        self.early_stopping_patience = training.get("early_stopping_patience", 10)
        self.val_metric = training.get("val_metric", "accuracy")
        use_weighted_loss = training.get("use_weighted_loss", True)

        if use_weighted_loss and class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=self.scheduler_patience
        )

        self.use_amp = bool(training.get("use_amp", False)) and self.device.type == "mps"
        self.scaler = torch.amp.GradScaler("mps") if self.use_amp else None

        self.output_dir = Path(cfg.get("output_dir", "outputs")) / cfg.get("run_name", "run")
        ensure_dir(self.output_dir)
        self.training_log = []
        self.best_metric = -1.0
        self.best_epoch = -1

    def train_one_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            if self.use_amp and self.scaler is not None:
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
        return total_loss / len(self.train_loader), correct / total if total else 0.0

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            if self.use_amp:
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            total_loss += loss.item()
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())
        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_labels).numpy()
        acc = (y_pred == y_true).mean()
        return total_loss / len(self.val_loader), acc, y_true, y_pred

    def fit(self):
        """Run training loop; save best checkpoint, training_log, then run final evaluation."""
        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_one_epoch(epoch)
            val_loss, val_acc, y_true, y_pred = self.validate()
            self.scheduler.step(val_loss)

            if self.val_metric == "f1_macro":
                from sklearn.metrics import f1_score
                val_metric_val = f1_score(y_true, y_pred, average="macro", zero_division=0)
            else:
                val_metric_val = val_acc

            self.training_log.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })

            if val_metric_val > self.best_metric:
                self.best_metric = val_metric_val
                self.best_epoch = epoch
                # Only state_dict + scalars so loading is safe; config is saved as config_snapshot.yaml
                torch.save({
                    "model_state_dict": self.model.state_dict(),
                    "epoch": int(epoch),
                    "val_metric": str(self.val_metric),
                    "metric_value": float(val_metric_val),
                }, self.output_dir / "best_model.pt")

            no_improve = epoch - self.best_epoch
            if no_improve >= self.early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {self.early_stopping_patience} epochs).")
                break

            print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} best={self.best_metric:.4f}")

        save_json(self.training_log, str(self.output_dir / "training_log.json"))
        save_yaml(self.cfg, str(self.output_dir / "config_snapshot.yaml"))
        plot_training_curves(self.training_log, str(self.output_dir / "training_curves.png"))

        # Load best model and run evaluation (weights_only=False for our checkpoint format)
        try:
            ckpt = torch.load(
                self.output_dir / "best_model.pt",
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:
            ckpt = torch.load(self.output_dir / "best_model.pt", map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        _, _, y_true, y_pred = self.validate()
        metrics = compute_metrics(y_true, y_pred, self.class_names)
        metrics_serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
        save_json(metrics_serializable, str(self.output_dir / "metrics.json"))
        cm, _ = compute_confusion_matrix(y_true, y_pred, self.class_names)
        plot_confusion_matrix(cm, self.class_names, str(self.output_dir / "confusion_matrix.png"))
        print(f"Best model (epoch {self.best_epoch}) metrics saved to {self.output_dir}")
