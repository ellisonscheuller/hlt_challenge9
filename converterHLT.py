import awkward as ak
import torch
import fire
import numpy as np
from tqdm import tqdm
import uproot

def process_particles(pt, eta, phi, dxy, btag, has_dxy, has_btag, label, max_length=200):
    particles = ak.zip({"pt": pt, "eta": eta, "phi": phi, "dxy": dxy, "btag": btag, "has_dxy": has_dxy, "has_btag": has_btag})
    padded = ak.pad_none(particles, max_length, axis=1)
    array = np.stack(
        [
            ak.to_numpy(padded["pt"]),
            ak.to_numpy(padded["eta"]),
            ak.to_numpy(padded["phi"]),
            ak.to_numpy(padded["dxy"]),
            ak.to_numpy(padded["btag"]),
            ak.to_numpy(padded["has_dxy"]),
            ak.to_numpy(padded["has_btag"])
        ],
        axis=-1,
    )
    tensor = torch.tensor(array, dtype=torch.float32)
    label_tensor = torch.full((tensor.shape[0], max_length, 1), label, dtype=torch.float32)
    return torch.cat([tensor, label_tensor], dim=-1)

def gather_particles(tree):
    """Return per-event arrays of pt, eta, phi, pid for the TrigObj objects we keep."""

    # ---- Jets ---------------------
    jet_pt = tree["ScoutingPFJetRecluster_pt"].array()
    jet_eta = tree["ScoutingPFJetRecluster_eta"].array()
    jet_phi = tree["ScoutingPFJetRecluster_phi"].array()
    jet_dxy = ak.zeros_like(jet_pt)  # no dxy for jets
    jet_btag = (tree["ScoutingPFJetRecluster_particleNet_prob_bb"].array() + tree["ScoutingPFJetRecluster_particleNet_prob_b"].array())
    jet_has_dxy  = ak.zeros_like(jet_pt, dtype=np.int8)  # 0
    jet_has_btag = ak.ones_like(jet_pt,  dtype=np.int8)  # 1
    jets = ak.zip({"pt": jet_pt, "eta": jet_eta, "phi": jet_phi, "dxy": jet_dxy, "btag": jet_btag, "has_dxy": jet_has_dxy, "has_btag": jet_has_btag})

    # ---- Muons -------------------------------------------------------------
    mu_pt = tree["ScoutingMuonVtx_pt"].array()
    mu_eta = tree["ScoutingMuonVtx_eta"].array()
    mu_phi = tree["ScoutingMuonVtx_phi"].array()
    mu_dxy = tree["ScoutingMuonVtx_trk_dxy"].array()
    mu_btag = ak.zeros_like(mu_pt)  # no b-tag for muons
    mu_has_dxy  = ak.ones_like(mu_pt,  dtype=np.int8)  # 1
    mu_has_btag = ak.zeros_like(mu_pt, dtype=np.int8)  # 0
    muons = ak.zip({"pt": mu_pt, "eta": mu_eta, "phi": mu_phi, "dxy": mu_dxy, "btag": mu_btag, "has_dxy": mu_has_dxy, "has_btag": mu_has_btag})

    # ---- Egamma (electrons + photons) ------------------------------
    e_pt = tree["ScoutingElectron_pt"].array()
    e_eta = tree["ScoutingElectron_eta"].array()
    e_phi = tree["ScoutingElectron_phi"].array()
    e_dxy = ak.zeros_like(e_pt)  # no dxy for electrons
    e_btag = ak.zeros_like(e_pt)  # no b-tag for electrons
    e_has_dxy  = ak.zeros_like(e_pt, dtype=np.int8)
    e_has_btag = ak.zeros_like(e_pt, dtype=np.int8)
    electrons = ak.zip({"pt": e_pt, "eta": e_eta, "phi": e_phi, "dxy": e_dxy, "btag": e_btag, "has_dxy": e_has_dxy, "has_btag": e_has_btag})

    photons_pt = tree["ScoutingPhoton_pt"].array()
    photons_eta = tree["ScoutingPhoton_eta"].array()
    photons_phi = tree["ScoutingPhoton_phi"].array()
    photons_dxy = ak.zeros_like(photons_pt)  # no dxy for photons
    photons_btag = ak.zeros_like(photons_pt)  # no b-tag for photons
    photons_has_dxy  = ak.zeros_like(photons_pt, dtype=np.int8)
    photons_has_btag = ak.zeros_like(photons_pt, dtype=np.int8)
    photons = ak.zip({"pt": photons_pt, "eta": photons_eta, "phi": photons_phi, "dxy": photons_dxy, "btag": photons_btag, "has_dxy": photons_has_dxy, "has_btag": photons_has_btag})

    # ---- Energy sums --------------

    ESum_pt = tree["ScoutingMET_pt"].array()
    ESum_phi = tree["ScoutingMET_phi"].array()
    ESum_eta = ak.zeros_like(ESum_pt)               # no well-defined η; keep 0
    ESum_dxy = ak.zeros_like(ESum_pt)  # no dxy for Esum
    Esum_btag = ak.zeros_like(ESum_pt)  # no b-tag for Esum
    ESum_has_dxy  = ak.zeros_like(ESum_pt, dtype=np.int8)
    ESum_has_btag = ak.zeros_like(ESum_pt, dtype=np.int8)
    ESum = ak.zip({"pt": ESum_pt, "eta": ESum_eta, "phi": ESum_phi, "dxy": ESum_dxy, "btag": Esum_btag,"has_dxy": ESum_has_dxy, "has_btag": ESum_has_btag})
    ESum = ESum[:, np.newaxis]

    # ---- Concatenate everything  --------------------
    combined = ak.concatenate([jets, muons, electrons, photons, ESum], axis=1)

    return combined["pt"], combined["eta"], combined["phi"], combined["dxy"], combined["btag"], combined["has_dxy"], combined["has_btag"]

def main(root_files: str, output_path: str):
    """
    Args:
        root_files: Comma-separated list of `file.root:label` entries.
        output_path: Base path; `_train.pt` and `_test.pt` are appended.
    """
    tensors = []

    for entry in tqdm(root_files.split(","), desc="Processing files"):
        try:
            file_path, label_str = entry.split(":")
        except ValueError:
            raise ValueError(
                f"Each entry must look like path/to/file.root:label, got '{entry}'"
            )

        label = int(label_str)
        tree = uproot.open(file_path)["Events"]

        pt, eta, phi, dxy, btag, has_dxy, has_btag = gather_particles(tree)
        event_tensor = process_particles(pt, eta, phi, dxy, btag, has_dxy, has_btag, label=label)

        tensors.append(event_tensor)

    full_tensor = torch.cat(tensors, dim=0)
    max_events = 9000
    full_tensor = full_tensor[:max_events]
    n_events = full_tensor.shape[0]

    indices = torch.randperm(n_events)
    split = int(0.8 * n_events)
    train_idx = indices[:split]
    test_idx = indices[split:]

    torch.save(full_tensor[train_idx], f"{output_path}_train.pt")
    torch.save(full_tensor[test_idx], f"{output_path}_test.pt")


if __name__ == "__main__":
    fire.Fire(main)
