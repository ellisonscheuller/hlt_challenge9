# monitoring.py
import math
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from embedding.dataloader import PFCandsDataset, PUPPIDataset
from embedding.utils.data_utils import delta_r_from_normalized

class EarlyStopping:
    """
    Simple early stopping on a monitored value (default: minimize 'loss').
    mode='min' or 'max'
    """
    def __init__(self, patience=20, mode="min", min_delta=0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.num_bad = 0

    def step(self, value):
        if self.best is None:
            self.best = value
            return False  # do not stop

        improved = (value < self.best - self.min_delta) if self.mode == "min" else (value > self.best + self.min_delta)
        if improved:
            self.best = value
            self.num_bad = 0
        else:
            self.num_bad += 1
        return self.num_bad > self.patience

def make_train_val_split(features, y, val_size=0.10, random_state=42, y_are_labels=True):
    """
    Stratified split of event tensors into train/val.
    features: [E, N, F] (normalized)
    y (labels):   [E]
    """
    idx = torch.arange(features.shape[0])
    idx_tr, idx_val = train_test_split(
        idx.cpu().numpy(),
        test_size=val_size,
        random_state=random_state,
        stratify=y.cpu().numpy() if y_are_labels else None
    )
    idx_tr = torch.tensor(idx_tr, dtype=torch.long, device=features.device)
    idx_val = torch.tensor(idx_val, dtype=torch.long, device=features.device)

    X_tr = features.index_select(0, idx_tr)
    y_tr = y.index_select(0, idx_tr)
    X_val = features.index_select(0, idx_val)
    y_val = y.index_select(0, idx_val)
    return X_tr, y_tr, X_val, y_val, idx_tr, idx_val

def build_train_val_loaders(
    X_tr, y_tr, X_val, y_val, norm_constants, device, batch_size=2048, augment=False, pfcands=True
):
    """
    Builds DataLoaders. IMPORTANT: pass TRAIN norm_constants to BOTH loaders.
    """
    if pfcands:
        ds_tr  = PFCandsDataset(X_tr,  y_tr,  norm_constants, device=device, augment=augment)
        ds_val = PFCandsDataset(X_val, y_val, norm_constants, device=device, augment=False)
    else:
        ds_tr  = PUPPIDataset(X_tr,  y_tr,  norm_constants, device=device, augment=augment)
        ds_val = PUPPIDataset(X_val, y_val, norm_constants, device=device, augment=False)

    train_loader = DataLoader(ds_tr,  batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader

def train_epoch(
    encoder, projector, classifier,
    ce_loss_fn, contrastive_loss,  # contrastive_loss =  InfoNCE (supervised) or SSL loss
    train_loader, norm_constants, device,
    optimizer, scheduler=None, contrastive_weight=0.05,
    pairwise=False
):
    """
    One training epoch. Mirrors current logic, returns averaged metrics.
    """
    encoder.train(); projector.train(); classifier.train()

    total_loss = total_nce = total_ce = 0.0
    correct = count = 0

    for x, mask, labels in train_loader:
        x = x.to(device)
        mask = mask.to(device)
        labels = labels.to(device)

        # prepend CLS bit
        mask = torch.cat(
            [
                torch.zeros(mask.size(0), 1, device=mask.device, dtype=torch.bool),
                mask.bool()
            ], dim=1
        )

        delta_r = delta_r_from_normalized(x, norm_constants) if pairwise else None

        latent = encoder(x, delta_r, mask)
        embeddings = F.normalize(projector(latent), dim=1)

        loss_nce = contrastive_loss(embeddings, labels)
        logits   = classifier(embeddings)
        loss_ce  = ce_loss_fn(logits, labels)

        loss = contrastive_weight * loss_nce + loss_ce

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_nce  += loss_nce.item() * bs
        total_ce   += loss_ce.item() * bs
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        count      += bs

    return {
        "loss": total_loss / count,
        "nce":  total_nce  / count,
        "ce":   total_ce   / count,
        "acc":  correct / count
    }

@torch.no_grad()
def validate_epoch(
    encoder, projector, classifier,
    ce_loss_fn, contrastive_loss,
    val_loader, norm_constants, device,
    contrastive_weight=0.05,
    pairwise=False
):
    """
    Validation pass (no grads). Returns averaged metrics.
    """
    encoder.eval(); projector.eval(); classifier.eval()

    total_loss = total_nce = total_ce = 0.0
    correct = count = 0

    for x, mask, labels in val_loader:
        x = x.to(device); mask = mask.to(device); labels = labels.to(device)

        mask = torch.cat([
            torch.zeros(mask.size(0), 1, device=mask.device, dtype=torch.bool),
            mask.bool()
        ], dim=1)

        delta_r = delta_r_from_normalized(x, norm_constants) if pairwise else None

        latent = encoder(x, delta_r, mask)
        embeddings = F.normalize(projector(latent), dim=1)

        loss_nce = contrastive_loss(embeddings, labels)
        logits   = classifier(embeddings)
        loss_ce  = ce_loss_fn(logits, labels)

        loss = contrastive_weight * loss_nce + loss_ce

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_nce  += loss_nce.item() * bs
        total_ce   += loss_ce.item() * bs
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        count      += bs

    return {
        "loss": total_loss / count,
        "nce":  total_nce  / count,
        "ce":   total_ce   / count,
        "acc":  correct / count
    }

def cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)