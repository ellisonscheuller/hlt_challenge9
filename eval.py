import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.covariance import EmpiricalCovariance
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse
import os

from models import TransformerEncoder, EvalMLP
from dataloader import PUPPIDatasetOrg as PUPPIDataset

LABEL_MAP = {
    0: "MinBias",
    1: "HH → 4B",
    2: "HH → ττ",
    3: "VBF(H → inv)",
    4: "VBF(H → bb)",
    5: "VBF(H → cc)",
    6: "ttBar",
    7: "Z’(500) → ττ",
    8: "X → HH"
}


def plot_latents(X, y, method, save_dir):
    reducer = PCA(n_components=2) if method == "pca" else TSNE(n_components=2, perplexity=30, random_state=42)
    X_2d = reducer.fit_transform(X)
    labels_named = np.vectorize(LABEL_MAP.get)(y)
    plt.figure(figsize=(8, 7))
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=labels_named, palette="tab10", s=8, alpha=0.7)
    plt.title(f"{method.upper()} Projection of Latent Space")
    plt.xlabel(f"{method.upper()} Component 1")
    plt.ylabel(f"{method.upper()} Component 2")
    plt.legend(title="Class", loc="best")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{method}_latent_plot.png")
    plt.show()


def main(data_path, encoder_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = "eval_plots"
    os.makedirs(os.path.join(os.getcwd(), save_dir), exist_ok=True)

    data = torch.load(data_path)[:, 0:100, :]
    features = data[:, :, 0:4]
    labels = data[:, 0, 4].long()
    dataset = PUPPIDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=4)

    encoder = TransformerEncoder(dataset[0]["features"].shape[-1], 64, 50).to(device)
    encoder.load_state_dict(torch.load(encoder_path))
    encoder.eval()

    all_latents, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            x = batch['features'].to(device)
            y = batch['label'].to(device)
            z, _ = encoder(x)
            z = z.mean(dim=1)
            all_latents.append(z.cpu())
            all_labels.append(y.cpu())

    X = torch.cat(all_latents).numpy()
    y = torch.cat(all_labels).numpy()

    plot_latents(X, y, "pca", save_dir)
    plot_latents(X, y, "tsne", save_dir)

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.long).to(device)
    y_test = torch.tensor(y_test, dtype=torch.long).to(device)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=512)

    model = EvalMLP(input_dim=X.shape[1], num_classes=len(np.unique(y))).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(20):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

    # Evaluate classifier
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            all_logits.append(model(xb).cpu())
            all_targets.append(yb.cpu())

    logits = torch.cat(all_logits)
    probs = torch.softmax(logits, dim=1).numpy()
    y_pred = np.argmax(probs, axis=1)
    y_true = torch.cat(all_targets).numpy()

    target_names = [LABEL_MAP[i] for i in sorted(np.unique(y_true))]
    print("Classification Report:\n", classification_report(y_true, y_pred, target_names=target_names))

    plt.figure(figsize=(10, 7))
    for class_id in np.unique(y_true):
        if class_id == 0:
            continue
        bin_true = (y_true == class_id).astype(int)
        bin_score = probs[:, class_id]
        fpr, tpr, _ = roc_curve(bin_true, bin_score)
        fpr_khz = fpr * (40 * 1e3) * (2760 / 3564)
        plt.plot(fpr_khz, tpr, label=f"{LABEL_MAP[class_id]} (AUC={auc(fpr, tpr):.2f})")

    plt.xscale("log")
    plt.xlabel("L1 Rate [kHz]")
    plt.ylabel("Signal Efficiency")
    plt.title("Supervised ROC Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.savefig(f"{save_dir}/supervised_rocs.png")

    # Mahalanobis anomaly scoring
    bkg_latents = X[y == 0]
    cov = EmpiricalCovariance().fit(bkg_latents)
    mahalanobis_scores = cov.mahalanobis(X)
    anomaly_labels = (y != 0).astype(int)

    fpr, tpr, _ = roc_curve(anomaly_labels, mahalanobis_scores)
    fpr_khz = fpr * (40 * 1e3) * (2760 / 3564)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_khz, tpr, label=f"Unsupervised Anomaly Score (AUC={auc(fpr, tpr):.2f})", color="black")
    plt.xscale("log")
    plt.xlabel("L1 Rate [kHz]")
    plt.ylabel("Signal Efficiency")
    plt.title("Anomaly Detection ROC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.savefig(f"{save_dir}/anomaly_rocs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to .pt test data")
    parser.add_argument("--encoder", required=True, help="Path to saved encoder .pt file")
    args = parser.parse_args()
    main(args.data, args.encoder)
