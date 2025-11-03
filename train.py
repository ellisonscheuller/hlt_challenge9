import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import datetime
import os
import logging
import argparse
import math
import time
import copy
from sklearn.model_selection import train_test_split
from dataloader import *
from loss import *
from models import *
from monitoring import make_train_val_split, build_train_val_loaders, delta_r_from_normalized, train_epoch, validate_epoch, EarlyStopping
import random, numpy as np

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

def cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("JEPA") 

def ensure_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} has NaNs/Infs")


def main(data_path):
    os.makedirs("checkpoints", exist_ok=True)
    logger.info("Loading raw data tensor...")
    # Hyperparameters
    num_features = 7
    embed_size = 128
    latent_dim = 6
    proj_dim = 12
    num_particles = 100
    lr = 1e-3
    num_epochs = 400


    encoder = TransformerEncoder(num_features, embed_size, latent_dim, num_particles).to(device).train()
    projector = Projector(latent_dim, proj_dim, hidden_dim=(proj_dim*4)).to(device).train()

    data = torch.load(data_path, map_location = device)
    data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0) # added this line to handle NaNs/Infs
    if not torch.isfinite(data).all():
        raise ValueError("Loaded tensor contains NaNs or Infs") #just for debugging!
    feature_block = data[:, :num_particles, :7]
    label_block = data[:, 0, -1].long()

    finite_feat = feature_block[torch.isfinite(feature_block)]
    if finite_feat.numel() == 0:
        raise ValueError("feature_block has no finite values")

    ce_loss_fn = nn.CrossEntropyLoss()


    num_classes = int(label_block.max().item()) + 1
    criterion = InfoNCELoss(temperature=0.05)

    classifier = nn.Linear(proj_dim, num_classes).to(device).train()
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + 
        list(projector.parameters()) + 
        list(classifier.parameters()),
        lr=lr
    )

    # Split (e.g., 90/10)
    X_tr, y_tr, X_val, y_val, _, _ = make_train_val_split(feature_block, label_block, val_size=0.10, random_state=42)

    # Compute normalization on TRAIN ONLY
    norm_constants = compute_normalization_constants(X_tr)

    # Build loaders (use train stats for both)
    train_loader, val_loader = build_train_val_loaders(
        X_tr, y_tr, X_val, y_val, norm_constants, device=device, batch_size=2048, augment=False
    )

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(os.getcwd(), f"training_log_{timestamp}.txt")
    model_path = os.path.join(os.getcwd(), "checkpoints", f"encoder_{timestamp}.pth")

    # Scheduler based on TRAIN steps
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val = float("inf")
    es = EarlyStopping(patience=100, mode="min", min_delta=0.0)

    for epoch in range(num_epochs):
        tr = train_epoch(
            encoder, projector, classifier,
            ce_loss_fn, criterion,
            train_loader, norm_constants, device,
            optimizer, scheduler, contrastive_weight=0.05
        )
        va = validate_epoch(
            encoder, projector, classifier,
            ce_loss_fn, criterion,
            val_loader, norm_constants, device,
            contrastive_weight=0.05
        )

        log_str = (f"Epoch {epoch+1}/{num_epochs} | "
                f"Train: loss {tr['loss']:.6f}, InfoNCE {tr['nce']:.6f}, CrossEntropy {tr['ce']:.6f}, acc {tr['acc']:.4f} | "
                f"Val:   loss {va['loss']:.6f}, InfoNCE {va['nce']:.6f}, CrossEntropy {va['ce']:.6f}, acc {va['acc']:.4f}")
        print(log_str)
        with open(log_path, "a") as f:
            f.write(log_str + "\n")

        # save best on validation loss 
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "projector": projector.state_dict(),
                    "classifier": classifier.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "norm_constants": {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                    for k, v in norm_constants.items()},
                },
                model_path.replace("encoder_", "ckpt_")
            )
            torch.save(encoder.state_dict(), model_path)
            print(f"Saved best encoder to: {model_path}")

        if es.step(va["loss"]):
            print("Early stopping triggered.")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the input .pt file")
    args = parser.parse_args()
    main(args.data)
