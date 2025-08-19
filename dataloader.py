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

    pt_log = torch.log1p(pt)
    pt_min, pt_max = pt_log.min(), pt_log.max()
    eta_min, eta_max = eta.min(), eta.max()
    phi_min, phi_max = -torch.pi, torch.pi  
    dxy_min, dxy_max = dxy.min(), dxy.max()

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

def normalize_event(self, x):
    pt = torch.log1p(x[:, 0])
    pt = (pt - self.norm['pt_min']) / (self.norm['pt_max'] - self.norm['pt_min'])

    eta = (x[:, 1] - self.norm['eta_min']) / (self.norm['eta_max'] - self.norm['eta_min'])
    phi = (x[:, 2] + torch.pi) / (2 * torch.pi)

    dxy = (x[:, 3] - self.norm['dxy_min']) / (self.norm['dxy_max'] - self.norm['dxy_min'])

    normed = torch.stack([pt, eta, phi, dxy], dim=-1)

    mask = x[:, 0] == 0
    normed[mask, :] = 0.0

    return normed



class PUPPIDataset(torch.utils.data.Dataset):
   
    def __init__(self, data, labels, norm_constants, device, augment=True):
        self.data = data
        self.norm = norm_constants
        self.device = device
        self.augment = augment
        self.labels = labels  
    
        pid_tensor = data[:, :, -1].to(torch.int)
        self.pid_mapping = self._build_pid_mapping(pid_tensor)
        self.pid_classes = len(self.pid_mapping)
    
        max_particles = torch.randint(1, 8, (1,)).item()

    def __len__(self):
        return self.data.shape[0]

    def _build_pid_mapping(self, pid_tensor):
        unique_pids = torch.unique(pid_tensor)
        return {int(pid): idx for idx, pid in enumerate(unique_pids)}

    def _map_pid(self, pid_tensor):
        mapping_tensor = torch.full((max(self.pid_mapping.keys()) + 1,), -1, dtype=torch.long, device=pid_tensor.device)
        for pid, idx in self.pid_mapping.items():
            mapping_tensor[pid] = idx
        return mapping_tensor[pid_tensor]

    def normalize(self, x):
        pt = torch.log1p(x[:, 0])
        pt = (pt - self.norm['pt_min']) / (self.norm['pt_max'] - self.norm['pt_min'])
    
        eta = (x[:, 1] - self.norm['eta_min']) / (self.norm['eta_max'] - self.norm['eta_min'])
        phi = (x[:, 2] + torch.pi) / (2 * torch.pi)
    
        dxy = (x[:, 3] - self.norm['dxy_min']) / (self.norm['dxy_max'] - self.norm['dxy_min'])
    
        pid = x[:, 4]  # no normalization
    
        mask = x[:, 0] == 0
        phi = phi.clone()
        dxy = dxy.clone()
        phi[mask] = 0.0
        dxy[mask] = 0.0
    
        normed = torch.stack([pt, eta, phi, dxy, pid], dim=-1)
        normed[mask, :4] = 0.0
    
        return normed

    
    def make_padding_mask(self, x):
        return x[:, 0] == 0  

    def __getitem__(self, idx):
        x = self.normalize(self.data[idx]) 
        pid = x[:, 4].long()
        kine = x[:, :4] 
        pid_idx = self._map_pid(pid)
        pid_ohe = F.one_hot(pid_idx, num_classes=self.pid_classes).float()
        feat = torch.cat([kine, pid_ohe], dim=-1)

        mask = self.make_padding_mask(kine)
    
        if self.labels is not None:
            label = self.labels[idx]
            return feat, mask, label
        else:
            return feat, mask


