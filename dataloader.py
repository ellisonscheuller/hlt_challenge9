import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import math

def compute_delta_r(x):
    B, N, F = x.shape
    eta = x[:, :, 1] 
    phi = x[:, :, 2] 

    delta_eta = eta.unsqueeze(2) - eta.unsqueeze(1)  
    delta_phi = phi.unsqueeze(2) - phi.unsqueeze(1)  

    delta_phi = (delta_phi + math.pi) % (2 * math.pi) - math.pi

    delta_r = torch.sqrt(delta_eta ** 2 + delta_phi ** 2) 
    delta_r = delta_r.unsqueeze(-1)  

    return delta_r

def compute_normalization_constants(data):  
    pt = data[:, :, 0]
    eta = data[:, :, 1]
    phi = data[:, :, 2]
    dxy = data[:, :, 3]
    btag = data[:, :, 4]
    has_dxy  = data[:, :, 5] > 0.5
    has_btag = data[:, :, 6] > 0.5

    valid_pt = pt > 0

    if valid_pt.any():
        pt_log = torch.log1p(pt[valid_pt])
        pt_min, pt_max = pt_log.min(), pt_log.max()
    else:
        pt_min = torch.tensor(0.0)
        pt_max = torch.tensor(1.0)

    eta_min, eta_max = eta.min(), eta.max()
    phi_min, phi_max = -torch.pi, torch.pi  
    if has_dxy.any():
        dxy_min, dxy_max = dxy[has_dxy].min(), dxy[has_dxy].max()
    else:
        # fallback to zeros to avoid NaNs; will be unused anyway
        dxy_min, dxy_max = torch.tensor(0.0), torch.tensor(1.0) #check this def if its correct

    # if has_btag.any():
    #     btag_min, btag_max = btag[has_btag].min(), btag[has_btag].max()
    # else:
    #     btag_min, btag_max = torch.tensor(0.0), torch.tensor(1.0) #check this def if its correct

    return {
        'pt_min': pt_min,
        'pt_max': pt_max,
        'eta_min': eta_min,
        'eta_max': eta_max,
        'phi_min': phi_min,
        'phi_max': phi_max, 
        'dxy_min': dxy_min, 
        'dxy_max': dxy_max
    }


class PUPPIDataset(torch.utils.data.Dataset):
   
    def __init__(self, data, labels, norm_constants, device, augment=True):
        self.data = data
        self.norm = norm_constants
        self.device = device
        self.augment = augment
        self.labels = labels  
    
        # pid_tensor = data[:, :, -1].to(torch.int)
        # self.pid_mapping = self._build_pid_mapping(pid_tensor)
        # self.pid_classes = len(self.pid_mapping)
    
        max_particles = torch.randint(1, 8, (1,)).item()

    def __len__(self):
        return self.data.shape[0]

    # def _build_pid_mapping(self, pid_tensor):
    #     unique_pids = torch.unique(pid_tensor)
    #     return {int(pid): idx for idx, pid in enumerate(unique_pids)}

    # def _map_pid(self, pid_tensor):
    #     mapping_tensor = torch.full((max(self.pid_mapping.keys()) + 1,), -1, dtype=torch.long, device=pid_tensor.device)
    #     for pid, idx in self.pid_mapping.items():
    #         mapping_tensor[pid] = idx
    #     return mapping_tensor[pid_tensor]
    def normalize(self, x):
        """
        x: [P, 7] = [pt, eta, phi, dxy, btag, has_dxy, has_btag]
        Returns: [P, 7] with normalized/scaled values and flags kept as channels.
        - pt:   log1p + min–max (train-split stats)
        - eta:  min–max
        - phi:  wrapped to (-pi, pi] then scaled to [0,1]
        - dxy:  min–max where defined (has_dxy), else 0
        - btag: clamped to [0,1] where defined (has_btag), else 0
        - flags: kept as float channels
        Padding (pt==0) rows are zeroed.
        """
        eps = 1e-6

        pt_raw   = x[:, 0]
        eta_raw  = x[:, 1]
        phi_raw  = x[:, 2]
        dxy_raw  = x[:, 3]
        btag_raw = x[:, 4]
        has_dxy  = (x[:, 5] > 0.5)
        has_btag = (x[:, 6] > 0.5)

        valid = pt_raw > 0

        # pt: 
        pt = torch.zeros_like(pt_raw)
        if valid.any():
            pt_log = torch.log1p(pt_raw[valid])
            pt[valid] = (pt_log - self.norm["pt_min"]) / (self.norm["pt_max"] - self.norm["pt_min"] + eps)

        # eta: min–max on valid
        eta = torch.zeros_like(eta_raw)
        if valid.any():
            eta[valid] = (eta_raw[valid] - self.norm["eta_min"]) / (self.norm["eta_max"] - self.norm["eta_min"] + eps)

        # phi:
        phi = torch.zeros_like(phi_raw)
        if valid.any():
            phi[valid] = (phi_raw[valid] + torch.pi) / (2 * torch.pi)

        # dxy: min–max only where defined (valid & has_dxy)
        dxy = torch.zeros_like(dxy_raw)
        dv = valid & has_dxy
        if dv.any():
            dxy[dv] = (dxy_raw[dv] - self.norm["dxy_min"]) / (self.norm["dxy_max"] - self.norm["dxy_min"] + eps)

        # btag: (valid & has_btag)
        btag = torch.zeros_like(btag_raw)
        jb = valid & has_btag
        if jb.any():
            btag[jb] = btag_raw[jb]

        has_dxy_f  = has_dxy.float()
        has_btag_f = has_btag.float()
        has_dxy_f[~valid] = 0.0
        has_btag_f[~valid] = 0.0

        normed = torch.stack([pt, eta, phi, dxy, btag, has_dxy_f, has_btag_f], dim=-1)
        return normed

    
    def make_padding_mask(self, x):
        return x[:, 0] == 0  

    def __getitem__(self, idx):
        kine = self.normalize(self.data[idx]) 
        # pid = x[:, 4].long()
        # pid_idx = self._map_pid(pid)
        # pid_ohe = F.one_hot(pid_idx, num_classes=self.pid_classes).float()
        feat = kine
        mask = self.make_padding_mask(kine)
    
        if self.labels is not None:
            label = self.labels[idx]
            return feat, mask, label
        else:
            return feat, mask


