import torch
import torch.nn as nn
import datetime
import os
import logging
import argparse
import wandb
from embedding.loss import InfoNCELoss
from embedding.models import TransformerEncoder, Projector
from embedding.utils.data_utils import compute_normalization_constants, compute_pfcands_norm_consts
from embedding.training import make_train_val_split, build_train_val_loaders, train_epoch, validate_epoch, EarlyStopping, cosine_schedule_with_warmup
from embedding.utils.cfg_handler import train_config, data_config
from embedding.utils.data_utils import compute_class_weights, PDGIDs

device = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("JEPA") 
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"logs/training_{timestamp}.log"
file_handler = logging.FileHandler(log_filename)
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

def main(data_path: str, cfg: train_config, cfg_data: data_config):
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    pfcands = cfg_data.get("pfcands", True)
    embed_size = cfg.get_hyperparam("embed_size", 128)
    latent_dim = cfg.get_hyperparam("latent_dim", 6)
    proj_dim = cfg.get_hyperparam("proj_dim", 12)
    lr = cfg.get_hyperparam("lr", 1e-3)
    num_epochs = cfg.get_hyperparam("num_epochs", 400)
    batch_size = cfg.get_hyperparam("batch_size", 256)
    patience = cfg.get_hyperparam("early_stopping_patience", 100)
    contrastive_weight = cfg.get_hyperparam("contrastive_weight", 0.05)
    linear_dim = cfg.get_hyperparam("linear_dim", None)
    infonce_temp = cfg.get_hyperparam("InfoNCE_temp", 0.05)
    class_weights_setting = cfg.get_hyperparam("class_weights", None)
    num_heads = cfg.get_hyperparam("num_heads", 8)
    num_layers = cfg.get_hyperparam("num_layers", 4)
    val_split = cfg.get_trdata_cfg("val_split", 0.1)
    pairwise = cfg.get_trdata_cfg("pairwise", False)


    # Load and clean data
    data = torch.load(data_path, map_location = device)
    data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0) # added this line to handle NaNs/Infs
    if not torch.isfinite(data).all():
        raise ValueError("Loaded tensor contains NaNs or Infs") #just for debugging!
    feature_block = data[..., :-1]
    label_block = data[:, 0, -1].long()
    num_classes = int(label_block.max().item()) + 1

    finite_feat = feature_block[torch.isfinite(feature_block)]
    if finite_feat.numel() == 0:
        raise ValueError("feature_block has no finite values")

    # Split data and build loaders
    X_tr, y_tr, X_val, y_val, _, _ = make_train_val_split(feature_block, label_block, val_size=val_split)

    # Log number of events of each class in train and val
    class_count_val = torch.bincount(y_val, minlength=num_classes)
    class_count_tr = torch.bincount(y_tr, minlength=num_classes)
    logger.info("Class counts in training set:")
    for i in range(num_classes):
        logger.info(f"  Class {i}: {class_count_tr[i].item()} events")
    logger.info("Class counts in validation set:")
    for i in range(num_classes):
        logger.info(f"  Class {i}: {class_count_val[i].item()} events")

    # Build loaders (use train stats for both)
    norm_constants = compute_pfcands_norm_consts(X_tr) if pfcands else compute_normalization_constants(X_tr)
    train_loader, val_loader = build_train_val_loaders(
        X_tr, y_tr, X_val, y_val, norm_constants, device=device, batch_size=batch_size, augment=False, pfcands=pfcands
    )

    encoder = TransformerEncoder(
        feature_block.size(-1) + (len(PDGIDs) - 1 if pfcands else 0),
        embed_size, 
        latent_dim, 
        num_heads=num_heads,
        num_layers=num_layers,
        linear_dim=linear_dim, 
        num_tokens=feature_block.size(1) if linear_dim is not None else None,
        pairwise=pairwise
    ).to(device).train()
    projector = Projector(latent_dim, proj_dim, hidden_dim=(proj_dim*4)).to(device).train()

    class_weights = compute_class_weights(label_block, setting=class_weights_setting).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    criterion = InfoNCELoss(temperature=infonce_temp)

    classifier = nn.Linear(proj_dim, num_classes).to(device).train()
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + 
        list(projector.parameters()) + 
        list(classifier.parameters()),
        lr=lr
    )

    # Scheduler based on TRAIN steps
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)
    scheduler = cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val = float("inf")
    es = EarlyStopping(patience=patience, mode="min", min_delta=0.0)

    model_path = os.path.join(os.getcwd(), "checkpoints", f"{cfg.get_model_name()}_encoder_{timestamp}.pth")

    wandb.init(
        project="embedding_hlt", 
        config = {
            **cfg.get_entire_cfg(),
            **cfg_data.get_entire_cfg()
        },
        name=f"training_{timestamp}"
    )

    for epoch in range(num_epochs):
        tr = train_epoch(
            encoder, projector, classifier,
            ce_loss_fn, criterion,
            train_loader, norm_constants, device,
            optimizer, scheduler, contrastive_weight=contrastive_weight,
            pairwise=pairwise
        )
        va = validate_epoch(
            encoder, projector, classifier,
            ce_loss_fn, criterion,
            val_loader, norm_constants, device,
            contrastive_weight=contrastive_weight,
            pairwise=pairwise
        )

        log_str = (
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train: loss {tr['loss']:.6f}, InfoNCE {tr['nce']:.6f}, CrossEntropy {tr['ce']:.6f}, acc {tr['acc']:.4f} | "
            f"Val:   loss {va['loss']:.6f}, InfoNCE {va['nce']:.6f}, CrossEntropy {va['ce']:.6f}, acc {va['acc']:.4f}"
        )
        logger.info(log_str)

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
                    "norm_constants": {k: (v.detach().cpu() if torch.is_tensor(v) else v)for k, v in norm_constants.items()},
                }, model_path
            )
            logger.info(f"Saved best encoder to: {model_path}")
        
        wandb.log(
            {
                "Train Loss": tr["loss"],
                "Train InfoNCE": tr["nce"],
                "Train CrossEntropy": tr["ce"],
                "Train Accuracy": tr["acc"],
                "Val Loss": va["loss"],
                "Val InfoNCE": va["nce"],
                "Val CrossEntropy": va["ce"],
                "Val Accuracy": va["acc"],
            }, step=epoch
        )

        if es.step(va["loss"]):
            logger.info("Early stopping triggered.")
            break
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_cfg", required=True, help="Path to the data config .yaml file") 
    parser.add_argument("--train_cfg", required=True, help="Path to the training config .yaml file")
    parser.add_argument("--data", required=True, help="Path to the input .pt file")
    args = parser.parse_args()

    tr_cfg = train_config(args.train_cfg)
    data_cfg = data_config(args.data_cfg)
    
    logger.info(f"Using train config file: {args.train_cfg}")
    logger.info(f"Entire train config: {tr_cfg.get_entire_cfg()}")
    
    logger.info(f"Using data processing config file: {args.data_cfg}")
    logger.info(f"Entire data processing config: {data_cfg.get_entire_cfg()}")

    main(args.data, tr_cfg, data_cfg)