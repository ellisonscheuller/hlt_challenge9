import torch
import torch.nn as nn
import gc
from torch.utils.data import DataLoader
import sys 
import os
import h5py
import datetime
import numpy as np
import matplotlib.pyplot as plt
import argparse
from sklearn.decomposition import PCA
from models import *
from dataloader import *
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde

outdir = os.path.join(os.getcwd(), "evalPlot")
os.makedirs(outdir, exist_ok=True)


def main(data_path, encoder_path):

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    # device = "cpu"
    num_features = 7 #I changed it!
    embed_size = 128
    latent_dim = 6
    proj_dim = 12
    num_particles = 100
    lr = 1e-3

    encoder = TransformerEncoder(num_features, embed_size, latent_dim, num_particles).to(device).eval()
    encoder.load_state_dict(torch.load(encoder_path, map_location=device))

    encoder.eval()


    data = torch.load(data_path)[:, 0:100, :]
    data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    input_tensor = data[:, :, 0:7]
    input_labels = data[:, 0, -1].long()


    norm_constants = compute_normalization_constants(input_tensor)
    dataset = PUPPIDataset(input_tensor, input_labels, norm_constants, device=device, augment=False)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)


    batch_size = 128 #I change this from 1024
    datasets = {
        "label_{}".format(label): input_tensor[input_labels == label]
        for label in range(3)
    } #I commented this just for testing, bring it back later
    # datasets = {
    # "label_0": input_tensor[input_labels == 0]
    # }
    # classes_to_plot = {
    #     "label_0": {"label": "DY", "color": "blue", "alpha": 0.1}
    # }


    latents_all = {}
    norm_constants = compute_normalization_constants(input_tensor)

    for name, data in datasets.items():
        dataset = PUPPIDataset(data, labels=None, norm_constants=norm_constants, device=device, augment=False)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        torch.cuda.empty_cache()
        latents_list = []

        with torch.no_grad():
            for x, mask in dataloader:
                x = x.to(device)
                mask = mask.to(device)
                mask = torch.cat([
                torch.zeros(mask.size(0), 1, device=mask.device, dtype=mask.dtype), 
                    mask
                ], dim=1)

                delta_r = compute_delta_r(x)
                latent = encoder(x, delta_r, mask)
                latents_list.append(latent)
                

        latents_all[name] = torch.cat(latents_list, dim=0)
        del dataset, dataloader, latents_list
        gc.collect()
        torch.cuda.empty_cache()

    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA


    classes_to_plot = {
        'label_0': {'label': 'DY', 'color': 'blue', 'alpha': 0.1},
        'label_1': {'label': 'QCD', 'color': 'red', 'alpha': 0.1},
        'label_2': {'label': 'HH4B', 'color': 'green', 'alpha': 0.1},
        # 'label_3': {'label': 'VBF', 'color': 'orange', 'alpha': 0.1},
        # 'label_4': {'label': 'Z′', 'color': 'purple', 'alpha': 0.1},
        # 'label_5': {'label': 'SMJ', 'color': 'black', 'alpha': 0.1},
        # 'label_6': {'label': 'SUEP', 'color': 'pink', 'alpha': 0.1},
    }


    embeddings_list = []
    slice_map = {}

    start_idx = 0
    for key, config in classes_to_plot.items():
        emb = latents_all[key].detach().cpu().numpy()
        embeddings_list.append(emb)
        N = emb.shape[0]
        slice_map[key] = (start_idx, start_idx + N)
        start_idx += N


    combined = np.vstack(embeddings_list)
    pca = PCA(n_components=2)
    combined_2d = pca.fit_transform(combined)

    plt.figure(figsize=(8, 6))
    for key, config in classes_to_plot.items():
        start, end = slice_map[key]
        emb_2d = combined_2d[start:end]
        plt.scatter(emb_2d[:, 0], emb_2d[:, 1], 
                    s=5, alpha=config['alpha'], 
                    label=config['label'], 
                    color=config['color'])

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pca_latents.png"), dpi=300)
    plt.close()

    # === t-SNE ===
    tsne = TSNE(n_components=2, init="random", random_state=42, perplexity=50)
    combined_tsne = tsne.fit_transform(combined)

    plt.figure(figsize=(8, 6))
    for key, config in classes_to_plot.items():
        start, end = slice_map[key]
        emb_2d = combined_tsne[start:end]
        plt.scatter(emb_2d[:, 0], emb_2d[:, 1],
                    s=5, alpha=config['alpha'],
                    label=config['label'],
                    color=config['color'])
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "tsne_latents.png"), dpi=300)
    plt.close()

    # === KDE plots per class (using first 2 PCA components for density) ===
    plt.figure(figsize=(12, 8))
    for i, (key, config) in enumerate(classes_to_plot.items()):
        start, end = slice_map[key]
        emb_2d = combined_2d[start:end]

        # KDE in 2D
        x, y = emb_2d[:, 0], emb_2d[:, 1]
        xy = np.vstack([x, y])
        kde = gaussian_kde(xy)
        xi, yi = np.mgrid[x.min():x.max():200j, y.min():y.max():200j]
        zi = kde(np.vstack([xi.flatten(), yi.flatten()]))

        plt.contour(xi, yi, zi.reshape(xi.shape),
                    colors=config['color'],
                    alpha=0.7,
                    linewidths=1.0,
                    label=config['label'])

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("KDE Contours of Latents (PCA-reduced)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "kde_latents.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to .pt test data")
    parser.add_argument("--encoder", required=True, help="Path to saved encoder .pt file")
    args = parser.parse_args()
    main(args.data, args.encoder)