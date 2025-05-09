import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import argparse
import time
import copy
import faiss
import os

from transformer_encoder.utils import PositionalEncoding
from models import Classifier, Predictor, TransformerEncoder
from masks import MaskingStrategy
from dataloader import PUPPIDataset as PUPPIDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("JEPA")

def cluster_tokenize(kmeans, batch):
    B, P, F = batch.shape
    flat = batch.view(-1, F).cpu().numpy().astype("float32")
    _, I = kmeans.index.search(flat, 1)
    return torch.tensor(I.reshape(B, P), dtype=torch.long)

def momentum_update(encoder, target_encoder, m=0.995):
    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
        param_k.data = param_k.data * m + param_q.data * (1. - m)

def main(data_path):
    os.makedirs("checkpoints", exist_ok=True)
    logger.info("Loading raw data tensor...")
    data = torch.load(data_path)[:, 0:100, :]
    features = data[:, :, 0:4]
    labels = data[:, 0, 4].long()
    logger.info(f"Raw data shape: {data.shape}")

    logger.info("Constructing dataset and dataloader...")
    dataset = PUPPIDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=512, shuffle=True, num_workers=4)

    logger.info("Streaming transformed features for clustering...")
    sample_limit = 4_000_000
    features_list = []
    total = 0

    for batch in dataloader:
        feats = batch["features"]
        feats = feats.view(-1, feats.shape[-1])
        valid = feats.abs().sum(dim=1) > 0
        feats = feats[valid]
        features_list.append(feats)
        total += feats.shape[0]
        if total >= sample_limit:
            break

    features = torch.cat(features_list, dim=0)
    logger.info(f"Collected {features.shape[0]} feature vectors for clustering")

    logger.info("Running FAISS KMeans clustering...")
    features_np = features.cpu().numpy().astype("float32")
    n_clusters = 500
    kmeans = faiss.Kmeans(d=features_np.shape[1], k=n_clusters, gpu=True, seed=42)
    kmeans.train(features_np)
    logger.info("Clustering complete")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_size = 64
    seq_length = 50
    num_epochs=20

    logger.info("Instantiating models...")
    encoder = TransformerEncoder(dataset[0]["features"].shape[-1], embed_size, seq_length).to(device)
    classifier = Classifier(embed_size, n_clusters).to(device)
    predictor = Predictor(embed_size=embed_size, num_heads=2, num_layers=4, seq_length=seq_length).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()) + list(predictor.parameters()), lr=1e-3
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=400)
    loss_fn = nn.CrossEntropyLoss()

    target_encoder = copy.deepcopy(encoder).to(device)
    for param in target_encoder.parameters():
        param.requires_grad = False

    masker = MaskingStrategy(min_context=15, num_target=5)

    logger.info("Training...")
    for epoch in range(1, 20):
        start_time = time.time()
        encoder.train(); classifier.train(); predictor.train()

        if epoch <= 50:
            masker.set_strategy("low_pt")
        elif epoch <= 100:
            masker.set_strategy("high_pt")
        else:
            masker.set_strategy("random")


        total_loss = total_jepa_loss = total_context_reco_loss = total_target_reco_loss = num_batches = 0

        for batch in dataloader:
            event = batch["features"].to(device)
            targets = cluster_tokenize(kmeans, event).to(device)

            masks_context, masks_target = masker(event, device)

            with torch.no_grad():
                all_latents, _ = target_encoder(event, None)
                target_masked = all_latents * masks_target.unsqueeze(-1)

            latents_reco, _ = encoder(event, mask=masks_context)
            logits_context = classifier(latents_reco)

            context_mask_flat = masks_context.bool().view(-1)
            logits_masked_context = logits_context.view(-1, n_clusters)[context_mask_flat]
            targets_masked_context = targets.view(-1)[context_mask_flat]
            context_reco_loss = loss_fn(logits_masked_context, targets_masked_context)

            logits_target = classifier(all_latents)
            target_mask_flat = masks_target.bool().view(-1)
            logits_masked_target = logits_target.view(-1, n_clusters)[target_mask_flat]
            targets_masked_target = targets.view(-1)[target_mask_flat]
            target_reco_loss = loss_fn(logits_masked_target, targets_masked_target)

            transformer_mask = (masks_context == 0).bool()
            context, _ = encoder(event, mask=transformer_mask)
            preds, _ = predictor(context, transformer_mask, masks_target)
            preds = preds * masks_target.unsqueeze(-1)
            jepa_loss = F.mse_loss(preds, target_masked)
            embedding_loss = (jepa_loss) + (context_reco_loss) + (target_reco_loss)
            
            optimizer.zero_grad()
            embedding_loss.backward()
            optimizer.step()

            momentum_update(encoder, target_encoder, m=0.9995)

            # Accumulate losses
            total_loss += embedding_loss.item()
            total_jepa_loss += jepa_loss.item()
            total_context_reco_loss += context_reco_loss.item()
            total_target_reco_loss += target_reco_loss.item()
            num_batches += 1

        scheduler.step()

        avg_loss = total_loss / num_batches
        avg_jepa_loss = total_jepa_loss / num_batches
        avg_context_reco_loss = total_context_reco_loss / num_batches
        avg_target_reco_loss = total_target_reco_loss / num_batches

        print(f"Epoch {epoch+1}/{num_epochs} | Total Loss: {avg_loss:.4f}")
        print(f"  - JEPA Loss: {avg_jepa_loss:.4f}")
        print(f"  - Context Reco Loss: {avg_context_reco_loss:.4f}")
        print(f"  - Target Reco Loss:  {avg_target_reco_loss:.4f}")

        save_path = f"./checkpoints/encoder_epoch_{epoch}.pt"
        torch.save(encoder.state_dict(), save_path)
        logger.info(f"Saved encoder checkpoint to: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the input .pt file")
    args = parser.parse_args()
    main(args.data)
