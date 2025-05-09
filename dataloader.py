import torch
import torch.nn.functional as F
from torch.utils.data import Dataset




class PUPPIDataset(Dataset):
    def __init__(self, raw_data, labels):
        self.data = self._filter_data(raw_data)
        self.pid_mapping = self._build_pid_mapping(self.data["pid"])
        self.num_pid_classes = len(self.pid_mapping)
        self.labels = labels


    def _filter_data(self, data):
        valid_counts = (data[:, :, 0] > 0).sum(dim=1)
        keep_mask = valid_counts >= 30
        data = data[keep_mask]

        pT = data[:, :, 0]
        eta = data[:, :, 1]
        phi = data[:, :, 2]
        pid = data[:, :, 3].long()

        valid_mask = pT > 0

        pT_logged = torch.zeros_like(pT)
        pT_logged[valid_mask] = torch.log(pT[valid_mask])
        pT_min, pT_max = pT_logged[valid_mask].min(), pT_logged[valid_mask].max()
        pT_norm = torch.zeros_like(pT)
        pT_norm[valid_mask] = (pT_logged[valid_mask] - pT_min) / (pT_max - pT_min + 1e-6)

        eta_min, eta_max = eta[valid_mask].min(), eta[valid_mask].max()
        eta_norm = torch.zeros_like(eta)
        eta_norm[valid_mask] = (eta[valid_mask] - eta_min) / (eta_max - eta_min + 1e-6)

        phi_sin = torch.zeros_like(phi)
        phi_cos = torch.zeros_like(phi)
        phi_sin[valid_mask] = torch.sin(phi[valid_mask])
        phi_cos[valid_mask] = torch.cos(phi[valid_mask])

        kin_features = torch.stack([pT_norm, eta_norm, phi_sin, phi_cos], dim=-1)

        return {
            "kin": kin_features,
            "pid": pid
        }

    def _build_pid_mapping(self, pid_tensor):
        unique_pids = torch.unique(pid_tensor)
        return {int(pid): idx for idx, pid in enumerate(unique_pids)}

    def __len__(self):
        return self.data["kin"].shape[0]

    def __getitem__(self, idx):
        kin = self.data["kin"][idx]            
        pid = self.data["pid"][idx]              
        mapped_pid = pid.clone()

        for raw_pid, idx_val in self.pid_mapping.items():
            mapped_pid[pid == raw_pid] = idx_val

        pid_oh = F.one_hot(mapped_pid, num_classes=self.num_pid_classes).float()
        features = torch.cat([kin, pid_oh], dim=-1) 
        return {
            "features": features,
            "label": self.labels[idx]
        }
