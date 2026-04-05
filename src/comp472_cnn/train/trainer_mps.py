"""Training and validation loop optimized for Apple Silicon (MPS) with Mixed Precision."""

from pathlib import Path
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from comp472_cnn.eval.metrics import compute_confusion_matrix, compute_metrics
from comp472_cnn.eval.plots import plot_confusion_matrix, plot_training_curves
from comp472_cnn.utils.io import ensure_dir, save_json, save_yaml

class TrainerMPS:
    """Train model optimized for MPS with Mixed Precision and hardware-aware scaling."""

    def __init__(self, model, train_loader, val_loader, cfg, class_weights=None, class_names=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.class_names = class_names or ["melanoma", "seborrheic_keratosis", "nevus"]
        
        force_cpu = cfg.get("force_cpu", False)
        if force_cpu:
            self.device = torch.device("cpu")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            
        print(f"Using device: {self.device}")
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

        # Mixed Precision support (Avoid AMP on CPU as it can be slower/unsupported for certain ops)
        self.use_amp = training.get("use_amp", True) and self.device.type == "mps"
        self.scaler = torch.amp.GradScaler("mps") if self.use_amp else None

        self.output_dir = Path(cfg.get("output_dir", "outputs")) / cfg.get("run_name", "run_mps")
        ensure_dir(self.output_dir)
        self.training_log = []
        self.best_metric = -1.0
        self.best_epoch = -1

    def train_one_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        max_batches = self.cfg.get("training", {}).get("max_batches_per_epoch")
        
        for i, (images, labels) in enumerate(pbar):
            if max_batches and i >= max_batches:
                break
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()

            if self.use_amp:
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
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})
        return total_loss / len(self.train_loader), correct / total if total else 0.0

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        pbar = tqdm(self.val_loader, desc="Validating")
        max_val_batches = self.cfg.get("training", {}).get("max_val_batches_per_epoch")
        
        for i, (images, labels) in enumerate(pbar):
            if max_val_batches and i >= max_val_batches:
                break
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Validation can also use autocast for consistent performance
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
        """Standard training loop with MPS optimizations."""
        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_one_epoch(epoch)
            val_loss, val_acc, y_true, y_pred = self.validate()
            self.scheduler.step(val_loss)

            if self.val_metric == "f1_macro":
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
                torch.save({
                    "model_state_dict": self.model.state_dict(),
                    "epoch": int(epoch),
                    "val_metric": str(self.val_metric),
                    "metric_value": float(val_metric_val),
                }, self.output_dir / "best_model.pt")

            no_improve = epoch - self.best_epoch
            if no_improve >= self.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}.")
                break

            print(f"Epoch {epoch}: loss={train_loss:.4f} acc={train_acc:.4f} val_acc={val_acc:.4f} best={self.best_metric:.4f}")

        # Finalizing
        save_json(self.training_log, str(self.output_dir / "training_log.json"))
        save_yaml(self.cfg, str(self.output_dir / "config_snapshot.yaml"))
        plot_training_curves(self.training_log, str(self.output_dir / "training_curves.png"))

        # Evaluation
        ckpt = torch.load(self.output_dir / "best_model.pt", map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        _, _, y_true, y_pred = self.validate()
        metrics = compute_metrics(y_true, y_pred, self.class_names)
        save_json({k: v for k, v in metrics.items() if k != "classification_report"}, str(self.output_dir / "metrics.json"))
        cm, _ = compute_confusion_matrix(y_true, y_pred, self.class_names)
        plot_confusion_matrix(cm, self.class_names, str(self.output_dir / "confusion_matrix.png"))
