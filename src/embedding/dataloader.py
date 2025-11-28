import torch
import math
import torch.nn.functional as F
from torch.utils.data import Dataset
from embedding.utils.data_utils import PDGIDs

EPS = 1e-6

class PUPPIDataset(torch.utils.data.Dataset):
   
    def __init__(self, data, labels, norm_constants, device, augment=True, return_raw=False):
        self.data = data
        self.norm = norm_constants
        self.device = device
        self.augment = augment
        self.labels = labels  
        self.return_raw = return_raw
    
    def __len__(self):
        return self.data.shape[0]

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
            pt[valid] = (pt_log - self.norm["pt_min"]) / (self.norm["pt_max"] - self.norm["pt_min"] + EPS)

        # eta: min–max on valid
        eta = torch.zeros_like(eta_raw)
        if valid.any():
            eta[valid] = (eta_raw[valid] - self.norm["eta_min"]) / (self.norm["eta_max"] - self.norm["eta_min"] + EPS)

        # phi:
        phi = torch.zeros_like(phi_raw)
        if valid.any():
            phi[valid] = (phi_raw[valid] + torch.pi) / (2 * torch.pi)

        # dxy: min–max only where defined (valid & has_dxy)
        dxy = torch.zeros_like(dxy_raw)
        dv = valid & has_dxy
        if dv.any():
            dxy[dv] = (dxy_raw[dv] - self.norm["dxy_min"]) / (self.norm["dxy_max"] - self.norm["dxy_min"] + EPS)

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
        feat = kine
        mask = self.make_padding_mask(kine)
    
        if self.labels is not None:
            label = self.labels[idx]
            if self.return_raw:
                x_raw = self.data[idx]
                return feat, mask, label, x_raw
            else:
                return feat, mask, label
        else:
            return feat, mask

class PFCandsDataset(torch.utils.data.Dataset):
    def __init__(
            self, 
            data: torch.Tensor, 
            labels: torch.Tensor, 
            norm_constants: dict, 
            device: torch.device, 
            augment: bool = True, 
            return_raw: bool = False
        ):
        self.data = data
        self.norm = norm_constants
        self.device = device
        self.augment = augment
        self.labels = labels  
        self.return_raw = return_raw

        pdgId_onehot = self._pdgId_2_onehot()
        self.data = torch.cat([self.data[..., :-1], pdgId_onehot], dim=-1)
    
    def __len__(self) -> int:
        return self.data.shape[0]

    def _pdgId_2_onehot(self) -> torch.Tensor:
        """Convert pdgId tensor to one-hot encoding and replace pdgId column with one-hot encoding."""
        pdgId_tensor = self.data[:, :, 5].long()  # [N]
        avail_pdgIds = torch.tensor(PDGIDs, device=pdgId_tensor.device)
        one_hot = (pdgId_tensor.unsqueeze(-1) == avail_pdgIds).float()  # [N, num_pdgIds] boolean
        return one_hot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [P, 7] = [pt, eta, phi, dxy, dxsig, pdgId]
        Returns: [P, 7] with normalized/scaled values and flags kept as channels.
        - pt:   log1p + min–max (train-split stats)
        - eta:  min–max
        - phi:  wrapped to (-pi, pi] then scaled to [0,1]
        - dxy:  min–max where defined (has_dxy), else 0
        - dxsig: min–max where defined (has_dxsig), else 0
        - pdgId: one-hot encoded
        Padding (pt==0) rows are zeroed.
        """

        pt_raw   = x[:, 0]
        eta_raw  = x[:, 1]
        phi_raw  = x[:, 2]
        dxy_raw  = x[:, 3]
        dxsig_raw = x[:, 4]
        pdgId = x[:, 5:]

        pt = torch.zeros_like(pt_raw)
        eta = torch.zeros_like(eta_raw)
        phi = torch.zeros_like(phi_raw)
        dxy = torch.zeros_like(dxy_raw)
        dxysig = torch.zeros_like(dxsig_raw)

        valid = pt_raw > 0 #!!!
        charged = (
            pdgId[:, PDGIDs.index(11)   ] + 
            pdgId[:, PDGIDs.index(13)   ] + 
            pdgId[:, PDGIDs.index(211)  ] +
            pdgId[:, PDGIDs.index(-11)  ] +
            pdgId[:, PDGIDs.index(-13)  ] + 
            pdgId[:, PDGIDs.index(-211) ]
        ) > 0

        if valid.any():
            pt_log = torch.log1p(pt_raw[valid])
            pt[valid] = (pt_log - self.norm["pt_min"]) / (self.norm["pt_max"] - self.norm["pt_min"] + EPS)
            eta[valid] = (eta_raw[valid] - self.norm["eta_min"]) / (self.norm["eta_max"] - self.norm["eta_min"] + EPS)
            phi[valid] = (phi_raw[valid] + torch.pi) / (2 * torch.pi)
            dxy[valid & charged] = (dxy_raw[valid & charged] - self.norm["dxy_mean"]) / (self.norm["dxy_std"] + EPS)
            dxysig[valid & charged] = (dxsig_raw[valid & charged] - self.norm["dxsig_mean"]) / (self.norm["dxsig_std"] + EPS)

        normed = torch.cat(
            [pt.unsqueeze(-1), eta.unsqueeze(-1), phi.unsqueeze(-1), dxy.unsqueeze(-1), dxysig.unsqueeze(-1), pdgId], 
            dim=-1
        )

        return normed
    
    def make_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Padding mask where True indicates a padded particle (pt==0)."""
        return x[:, 0] == 0  

    def __getitem__(self, idx: int) -> tuple:
        feat = self.normalize(self.data[idx]) 
        mask = self.make_padding_mask(feat)
        to_return = (feat, mask)
        if self.labels is not None:
            to_return += (self.labels[idx],)
        if self.return_raw:
            to_return += (self.data[idx],)
        return to_return