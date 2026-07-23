import os


# ---- Unified datahub path helpers (Codex) ----
def _baseline_dataset_name(default='MIMIC-III'):
    value = os.environ.get('BASELINE_DATASET', default)
    aliases = {
        'mimic-iii': 'MIMIC-III', 'mimic3': 'MIMIC-III', 'iii': 'MIMIC-III',
        'mimic-iv': 'MIMIC-IV', 'mimic4': 'MIMIC-IV', 'iv': 'MIMIC-IV',
    }
    return aliases.get(str(value).strip().lower(), value)


def _baseline_hub_root():
    hub = os.environ.get('BASELINE_DATAHUB')
    if hub:
        return hub
    cur = os.path.abspath(os.path.dirname(__file__))
    for _ in range(10):
        candidate = os.path.join(cur, 'data')
        if os.path.isdir(os.path.join(candidate, 'MIMIC-III')) and os.path.isdir(os.path.join(candidate, 'MIMIC-IV')):
            return candidate
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _baseline_hub_view(view='common', default=None):
    hub = _baseline_hub_root()
    if hub:
        return os.path.abspath(os.path.join(hub, _baseline_dataset_name(), view))
    return default
# ---- End unified datahub path helpers ----

import torch
from config import config
from utils import seed_everything, dill_load
from trainer import MedAlignTrainer

def run_single_model(config):
    print("Hello MedAlign!")
    print(config)

    if config['USE_CUDA'] and torch.cuda.is_available():
        device = torch.device("cuda:{}".format(config['GPU']))
        print(device)
        print(torch.tensor(0).to(device))
    else:
        device = torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    print(device)
    # data initial
    # Shared task files always come from common; only MedAlign-specific
    # molecular/text assets are resolved from the medalign view.
    common_dir = os.environ.get('BASELINE_COMMON_DATA') or _baseline_hub_view('common', os.path.join(config['ROOT'], 'ready'))
    data_dir = os.environ.get('BASELINE_MEDALIGN_DATA') or _baseline_hub_view('medalign', os.path.join(config['ROOT'], 'ready'))
    data_path = os.path.join(common_dir, "records_final.pkl")
    voc_path = os.path.join(common_dir, "voc_final.pkl")
    ddi_adj_path = os.path.join(common_dir, "ddi_A_final.pkl")
    ddi_mask_path = os.path.join(data_dir, "ddi_mask_H.pkl")
    molecule_path = os.path.join(common_dir, "atc3toSMILES.pkl")

    drug_smile_path = os.path.join(data_dir, "drug_smile.pkl")
    smile_subs_path = os.path.join(data_dir, "smile_sub_b.pkl")
    smile_sub_voc_path = os.path.join(data_dir, "smile_sub_voc_b.pkl")
    smile_sub_degree_path = os.path.join(data_dir, "smile_sub_degree_b.pkl")
    smile_sub_recency_path = os.path.join(data_dir, "smile_sub_recency_b.pkl")
    drug_text_embs_path = os.path.join(data_dir, "drug_text_embs.pkl")


    ddi_adj, ddi_mask_H, data, molecule, voc = dill_load(ddi_adj_path), dill_load(ddi_mask_path), dill_load(data_path), dill_load(molecule_path), dill_load(voc_path)
    drug_smile_matrix, smile_subs_matrix, smile_sub_voc, smile_sub_degree, smile_sub_recency ,drug_text_embs= dill_load(drug_smile_path), dill_load(smile_subs_path), dill_load(smile_sub_voc_path), dill_load(smile_sub_degree_path), dill_load(smile_sub_recency_path),dill_load(drug_text_embs_path)

    # model initial
    trainer = MedAlignTrainer(config, device, (ddi_adj, ddi_mask_H, data, molecule, voc), (drug_smile_matrix, smile_subs_matrix, smile_sub_voc, smile_sub_degree, smile_sub_recency),drug_text_embs)

    trainer.main()

    print("Everything is OK!")


if __name__ == '__main__':
    config = config
    seed_everything(config['SEED'])
    run_single_model(config)
