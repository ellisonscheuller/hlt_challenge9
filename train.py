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
from dataloader import *
from loss import *
from models import *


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
    feature_block = data[:, :, :7]
    label_block = data[:, 0, -1].long()

    finite_feat = feature_block[torch.isfinite(feature_block)]
    if finite_feat.numel() == 0:
        raise ValueError("feature_block has no finite values")


    #add weighting to the cross-entropy loss 
    # num_classes = int(label_block.max().item()) + 1
    # class_counts = torch.bincount(label_block, minlength=num_classes).float()

    # base_weights = class_counts.sum() / class_counts.clamp(min=1)

    # hadronic_boost = 2.0  # scales labels 1, 2, 3 up
    # dy_scale = 0.5       # scales label 0 down
    # base_weights[0] *= dy_scale
    # base_weights[1:] *= hadronic_boost

    # class_weights = base_weights / base_weights.mean()
    # ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))

    class_weights = torch.tensor([1.0, 1.0, 2.0, 1.0, 2.0], device=device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)


    num_classes = int(label_block.max().item()) + 1
    criterion = InfoNCELoss(temperature=0.05)

    classifier = nn.Linear(proj_dim, num_classes).to(device).train()
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + 
        list(projector.parameters()) + 
        list(classifier.parameters()),
        lr=lr
    )

    # feature_block = data[:, :, :7]
    # for idx in range(feature_block.size(-1)):
    #     feat_slice = feature_block[:, :, idx]
    #     finite_vals = feat_slice[torch.isfinite(feat_slice)]
    #     if finite_vals.numel() == 0:
    #         logger.info("feature %d has no finite entries", idx)
    #         continue
    #     logger.info(
    #         "feature %d | min %.4f | max %.4f | abs-max %.4f",
    #         idx,
    #         finite_vals.min().item(),
    #         finite_vals.max().item(),
    #         finite_vals.abs().max().item()
    #     )

    # input_tensor = data[:, :, :7]
    # input_labels = data[:, 0, -1].long()


    norm_constants = compute_normalization_constants(feature_block)
    dataset = PUPPIDataset(feature_block, label_block, norm_constants, device=device, augment=False)
    dataloader = DataLoader(dataset, batch_size=2048, shuffle=True, num_workers=0)

    steps_per_epoch = len(dataloader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    log_path = os.path.join(os.getcwd(), f"training_log_{timestamp}.txt")
    model_path = os.path.join(os.getcwd(), "checkpoints", f"encoder_{timestamp}.pth")

    steps_per_epoch = len(dataloader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    for epoch in range(num_epochs):
        total_loss = total_samples = 0
        total_nce = total_ce_all = 0

        for x, mask, labels in dataloader:
            x = x.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            mask = torch.cat([
                torch.zeros(mask.size(0), 1, device=mask.device, dtype=torch.bool),
                mask.bool()
            ], dim=1)

            delta_r = compute_delta_r(x)
            latent = encoder(x, delta_r, mask)
            embeddings = F.normalize(projector(latent), dim=1)

            loss_nce = criterion(embeddings, labels)
            logits = classifier(embeddings)  
            loss_ce = ce_loss_fn(logits, labels)

            loss = (0.05 * loss_nce) + loss_ce  #put them on the ~same scale

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_nce += loss_nce.item() * batch_size
            total_ce_all += loss_ce.item() * batch_size
            total_samples += batch_size

            del x, mask, labels, latent, embeddings
            torch.cuda.empty_cache()
            gc.collect()

        avg_loss = total_loss / total_samples
        avg_nce = total_nce / total_samples
        avg_ce_all = total_ce_all / total_samples

        log_str = (f"Epoch {epoch+1}/{num_epochs}, "
                f"Total Loss: {avg_loss:.6f} | "
                f"infoNCE: {avg_nce:.6f} | "
                f"CrossEntropy: {avg_ce_all:.6f}")

        with open(log_path, "a") as f:
            f.write(log_str + "\n")

        print(log_str)
        torch.save(encoder.state_dict(), model_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the input .pt file")
    args = parser.parse_args()
    main(args.data)
