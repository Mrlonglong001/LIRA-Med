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
import numpy as np
import dill
import pickle as pkl
import argparse
from torch.optim import Adam
from modules import MoleRecModel
from modules.gnn import graph_batch_from_smile
from util import buildPrjSmiles
from training import Test, Train


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_model_name(args):
    model_name = [
        f'dim_{args.dim}',  f'lr_{args.lr}', f'coef_{args.coef}',
        f'dp_{args.dp}', f'ddi_{args.target_ddi}'
    ]
    if args.embedding:
        model_name.append('embedding')
    return '-'.join(model_name)


def parse_args():
    parser = argparse.ArgumentParser('Experiment For DrugRec')
    parser.add_argument('--Test', action='store_true', help="evaluating mode")
    parser.add_argument('--dim', default=64, type=int, help='model dimension')
    parser.add_argument('--lr', default=5e-4, type=float, help='learning rate')
    parser.add_argument('--dp', default=0.7, type=float, help='dropout ratio')
    parser.add_argument(
        '--model_name', type=str,
        help="the model name for training, if it's left blank,"
        " the code will generate a new model name on it own"
    )
    parser.add_argument(
        '--resume_path', type=str,
        help='path of well trained model, only for evaluating the model'
    )
    parser.add_argument(
        '--device', type=int, default=0,
        help='gpu id to run on, negative for cpu'
    )
    parser.add_argument(
        '--target_ddi', type=float, default=0.06,
        help='expected ddi for training'
    )
    parser.add_argument(
        '--coef', default=2.5, type=float,
        help='coefficient for DDI Loss Weight Annealing'
    )
    parser.add_argument(
        '--embedding', action='store_true',
        help='use embedding table for substructures' +
        'if it\'s not chosen, the substructure will be encoded by GNN'
    )
    parser.add_argument(
        '--epochs', default=50, type=int,
        help='the epochs for training'
    )
    parser.add_argument(
        '--seed', default=42, type=int,
        help='random seed for reproducibility (default: 42, same as HAC-Rec)'
    )

    args = parser.parse_args()
    if args.Test and args.resume_path is None:
        raise FileNotFoundError('Can\'t Load Model Weight From Empty Dir')
    if args.model_name is None:
        args.model_name = get_model_name(args)

    return args


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    print(args)
    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}')

    # All baselines read the exact same patient records, vocabulary and DDI
    # matrix from common. MoleRec keeps only model-specific molecular assets in
    # its own view.
    common_dir = os.environ.get('BASELINE_COMMON_DATA') or _baseline_hub_view('common', '../data')
    data_dir = os.environ.get('BASELINE_MOLEREC_DATA') or _baseline_hub_view('molerec', '../data')
    data_path = os.path.join(common_dir, 'records_final.pkl')
    voc_path = os.path.join(common_dir, 'voc_final.pkl')
    ddi_adj_path = os.path.join(common_dir, 'ddi_A_final.pkl')
    ddi_mask_path = os.path.join(data_dir, 'ddi_mask_H.pkl')
    molecule_path = os.path.join(data_dir, 'idx2SMILES.pkl')
    substruct_smile_path = os.path.join(data_dir, 'substructure_smiles.pkl')
    with open(ddi_adj_path, 'rb') as Fin:
        ddi_adj = torch.from_numpy(dill.load(Fin)).to(device)
    with open(ddi_mask_path, 'rb') as Fin:
        ddi_mask_H = torch.from_numpy(dill.load(Fin)).to(device)
    with open(data_path, 'rb') as Fin:
        data = dill.load(Fin)
    with open(molecule_path, 'rb') as Fin:
        molecule = dill.load(Fin)
    with open(voc_path, 'rb') as Fin:
        voc = dill.load(Fin)

    diag_voc, pro_voc, med_voc = \
        voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    voc_size = (
        len(diag_voc.idx2word),
        len(pro_voc.idx2word),
        len(med_voc.idx2word)
    )

    # Patient-level split aligned with LIRA-Med/HAC-Rec:
    # train=first 2/3, test=first half of the remainder, val=second half.
    split_point = int(len(data) * 2 / 3)
    eval_len = int(len(data[split_point:]) / 2)
    data_train = data[:split_point]
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]
    print(f"Dataset split: train={len(data_train)}, val={len(data_eval)}, test={len(data_test)}")

    average_projection, smiles_list = \
        buildPrjSmiles(molecule, med_voc.idx2word)
    average_projection = average_projection.to(device)

    molecule_graphs = graph_batch_from_smile(smiles_list)
    molecule_forward = {'batched_data': molecule_graphs.to(device)}
    molecule_para = {
        'num_layer': 4, 'emb_dim': args.dim, 'graph_pooling': 'mean',
        'drop_ratio': args.dp, 'gnn_type': 'gin', 'virtual_node': False
    }

    if args.embedding:
        substruct_para, substruct_forward = None, None
    else:
        with open(substruct_smile_path, 'rb') as Fin:
            substruct_smiles_list = dill.load(Fin)

        substruct_graphs = graph_batch_from_smile(substruct_smiles_list)
        substruct_forward = {'batched_data': substruct_graphs.to(device)}
        substruct_para = {
            'num_layer': 4, 'emb_dim': args.dim, 'graph_pooling': 'mean',
            'drop_ratio': args.dp, 'gnn_type': 'gin', 'virtual_node': False
        }

    model = MoleRecModel(
        global_para=molecule_para, substruct_para=substruct_para,
        emb_dim=args.dim, global_dim=args.dim, substruct_dim=args.dim,
        substruct_num=ddi_mask_H.shape[1], voc_size=voc_size,
        use_embedding=args.embedding, device=device, dropout=args.dp
    ).to(device)

    drug_data = {
        'substruct_data': substruct_forward,
        'mol_data': molecule_forward,
        'ddi_mask_H': ddi_mask_H,
        'tensor_ddi_adj': ddi_adj,
        'average_projection': average_projection
    }

    if args.Test:
        Test(model, args.resume_path, device, data_test, voc_size, drug_data, seed=args.seed)
    else:
        if not os.path.exists(os.path.join('../saved', args.model_name)):
            os.makedirs(os.path.join('../saved', args.model_name))
        log_dir = os.path.join('../saved', args.model_name)
        optimizer = Adam(model.parameters(), lr=args.lr)
        Train(
            model, device, data_train, data_eval, voc_size, drug_data,
            optimizer, log_dir, args.coef, args.target_ddi, EPOCH=args.epochs
        )
