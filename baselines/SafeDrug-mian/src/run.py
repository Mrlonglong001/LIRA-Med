# -*- coding: utf-8 -*-
"""
SafeDrug 5次独立实验包装器 (Wrapper) - 🛡️ 完美对齐版 (修复 Test DDI 形状)
1. 修复了测试阶段扁平化 pred_list 导致 ddi_rate_score 计算崩溃/逻辑错误的致命 Bug，恢复 Patient-level 嵌套记录。
2. 彻底对齐原作者的 beta 惩罚公式、无 AMP 纯 FP32 计算图以及 retain_graph=True。
3. 采用深拷贝 (deepcopy) 和物理磁盘重载，确保测试时使用的是真实最佳权重。
"""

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

import sys
import time
import numpy as np
import torch
import argparse
import dill
import copy
import json
from collections import defaultdict
from sklearn.metrics import average_precision_score, jaccard_score, f1_score
import warnings

warnings.filterwarnings('ignore')

os.environ["OMP_NUM_THREADS"] = "8" 

try:
    import SafeDrug
except ImportError:
    raise ImportError("找不到 SafeDrug.py，请确保当前脚本与 SafeDrug.py 在同一目录下。")


def calculate_prauc_details(y_true, y_prob):
    prauc_samp = average_precision_score(y_true, y_prob, average='samples')
    prauc_mic = average_precision_score(y_true, y_prob, average='micro')
    
    prauc_mac_list = []
    for i in range(y_true.shape[1]):
        if np.sum(y_true[:, i]) > 0:
            prauc_mac_list.append(average_precision_score(y_true[:, i], y_prob[:, i]))
    prauc_mac = np.mean(prauc_mac_list) if prauc_mac_list else 0.0
    
    return prauc_samp, prauc_mic, prauc_mac


def run_single_experiment(seed, args, data_tuple, molecule, ddi_adj, ddi_mask_H, vocab_tuple, med_voc_size, ddi_path, med_voc_idx2word):
    data_train, data_val, data_test = data_tuple

    print(f"\n{'='*60}")
    print(f" 🚀 启动 SafeDrug 实验 | 随机种子: {seed}")
    
    if seed == 42:
        train_p, train_v = len(data_train), sum(len(p) for p in data_train)
        val_p, val_v = len(data_val), sum(len(p) for p in data_val)
        test_p, test_v = len(data_test), sum(len(p) for p in data_test)
        print(f" 📊 [数据集统计]")
        print(f"   - 训练集 (Train) : {train_p:4d} 名患者, 共 {train_v:5d} 次就诊记录")
        print(f"   - 验证集 (Val)   : {val_p:4d} 名患者, 共 {val_v:5d} 次就诊记录")
        print(f"   - 测试集 (Test)  : {test_p:4d} 名患者, 共 {test_v:5d} 次就诊记录")
    print(f"{'='*60}")

    # 重置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True 

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save_dir = os.path.join("saved", f"SafeDrug_Seed{seed}")
    os.makedirs(save_dir, exist_ok=True)

    MPNNSet, N_fingerprints, average_projection = SafeDrug.buildMPNN(
        molecule, med_voc_idx2word, 2, device
    )
    
    model = SafeDrug.SafeDrugModel(
        vocab_tuple, ddi_adj, ddi_mask_H, MPNNSet, N_fingerprints, 
        average_projection, args.dim, device
    )
    model.to(device)

    # 完全对齐原作者的优化器设置
    optimizer = torch.optim.Adam(list(model.parameters()), lr=args.lr)

    best_ja = 0.0
    best_epoch = 0
    best_val_metrics = {}
    best_model_path = os.path.join(save_dir, f"best_model_seed{seed}.pt")
    total_train_steps = len(data_train)

    for epoch in range(args.epochs):
        model.train()
        epoch_start_time = time.time()
        
        for step, patient in enumerate(data_train):
            for idx, adm in enumerate(patient):  # ★ 每个 Admission 更新一次（对齐原版 SafeDrug.py）
                seq_input = patient[: idx + 1]
                target = adm[2]

                y_true = np.zeros((1, med_voc_size))
                y_true[0, target] = 1.0

                multi_target = np.full((1, med_voc_size), -1)
                for med_idx, item in enumerate(target):  # ★ 用 med_idx 避免与外层 idx 混淆
                    multi_target[0][med_idx] = item

                output, loss_ddi = model(seq_input)

                loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    output, torch.FloatTensor(y_true).to(device)
                )
                loss_multi = torch.nn.functional.multilabel_margin_loss(
                    torch.sigmoid(output), torch.LongTensor(multi_target).to(device)
                )

                result = torch.sigmoid(output).detach().cpu().numpy()[0]
                result[result >= 0.5] = 1
                result[result < 0.5] = 0
                y_label = np.where(result == 1)[0]

                current_ddi_rate = SafeDrug.ddi_rate_score([[y_label]], path=ddi_path)

                # ★ 每个 Admission 独立计算当前步的 loss
                if current_ddi_rate <= args.target_ddi:
                    current_loss = 0.95 * loss_bce + 0.05 * loss_multi
                else:
                    beta = min(0, 1 + (args.target_ddi - current_ddi_rate) / args.kp)
                    current_loss = beta * (0.95 * loss_bce + 0.05 * loss_multi) + (1 - beta) * loss_ddi

                # ★ 每个 Admission 独立做一次 backward + step（完全对齐原版 SafeDrug.py）
                optimizer.zero_grad()
                current_loss.backward(retain_graph=True)
                optimizer.step()

            if step % 20 == 0 or step == total_train_steps - 1:
                elapsed_time = time.time() - epoch_start_time
                print(f"\r  ▶ Epoch {epoch:02d}/{args.epochs} | "
                      f"Step {step+1:4d}/{total_train_steps} | "
                      f"Train Time: {elapsed_time:.1f}s | Patient: {step+1}", end="")

        print() 
        
        # 验证集评估
        eval_start_time = time.time()
        val_ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = SafeDrug.eval(
            model, data_val, vocab_tuple, epoch
        )
        eval_time = time.time() - eval_start_time
        
        if ja > best_ja:
            best_ja = ja
            best_epoch = epoch
            best_val_metrics = {
                "best_validation_epoch": int(epoch),
                "best_validation_jaccard": float(ja),
                "validation_ddi_rate": float(val_ddi_rate),
                "validation_prauc": float(prauc),
                "validation_precision": float(avg_p),
                "validation_recall": float(avg_r),
                "validation_f1_samples": float(avg_f1),
                "validation_avg_pred_meds": float(avg_med),
            }
            # 深拷贝存盘
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, open(best_model_path, "wb"))
            
        if epoch % 5 == 0 or epoch == args.epochs - 1 or ja == best_ja:
            print(f"    ↳ Eval Time: {eval_time:.1f}s | Val Jaccard: {ja:.4f} | Val DDI: {val_ddi_rate:.4f}" + 
                  ("  🌟(New Best)" if ja == best_ja else ""))

    print(f"\n 🎉 Seed {seed} 训练完成! 最佳 Epoch: {best_epoch} | Best Val Jaccard: {best_ja:.4f}")

    # ================= 最终测试集评估 =================
    print(f" ⏳ 正在从物理磁盘加载最佳模型 (Epoch {best_epoch}) 对 Test Set 进行最终评估...")
    
    if os.environ.get("BASELINE_GRID_SEARCH", "0") == "1":
        run_dir = os.environ.get("BASELINE_RUN_DIR")
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            metrics_path = os.path.join(run_dir, "validation_metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as handle:
                json.dump(best_val_metrics, handle, indent=2, ensure_ascii=False)
            print(f"[GRID] Validation-only metrics saved: {metrics_path}")
        print("[GRID] Test evaluation skipped during hyperparameter search")
        return best_val_metrics

    model.load_state_dict(torch.load(open(best_model_path, "rb")))
    model.eval()
    
    y_true_list, y_prob_list = [], []
    smm_record = []  # ★ 终极修复：存储 Patient-level 的嵌套处方记录
    
    with torch.no_grad():
        for step, patient in enumerate(data_test):
            patient_preds = []
            for idx, adm in enumerate(patient):
                seq_input = patient[: idx + 1]
                target = adm[2]
                
                y_t = np.zeros((1, med_voc_size))
                y_t[0, target] = 1.0
                y_true_list.append(y_t)
                
                out, _ = model(seq_input)
                y_p = torch.sigmoid(out).cpu().numpy()
                y_prob_list.append(y_p)
                
                # ★ 构建患者单次就诊的预测标签
                y_pred_tmp = (y_p[0] >= 0.5).astype(int)
                y_pred_label_tmp = sorted(list(np.where(y_pred_tmp == 1)[0]))
                patient_preds.append(y_pred_label_tmp)
            
            # 将该患者的所有就诊记录作为一个整体加入
            smm_record.append(patient_preds)
            
    y_true_all = np.vstack(y_true_list)
    y_prob_all = np.vstack(y_prob_list)
    y_pred_all = (y_prob_all >= 0.5).astype(int)

    pred_dir = os.environ.get("BASELINE_PRED_DIR")
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
        pred_path = os.path.join(pred_dir, f"safedrug_seed{seed}_predictions.npz")
        np.savez_compressed(
            pred_path,
            y_true=y_true_all.astype(np.int8),
            y_prob=y_prob_all.astype(np.float32),
            y_pred_native=y_pred_all.astype(np.int8),
            seed=np.array([seed], dtype=np.int64),
            score_semantics=np.asarray(['sigmoid_probability']),
            prediction_policy=np.asarray(['fixed_threshold_0.5']),
        )
        print(f"   [PRED] saved: {pred_path}")
    
    t_ja = jaccard_score(y_true_all, y_pred_all, average='samples', zero_division=0)
    f1_samp = f1_score(y_true_all, y_pred_all, average='samples', zero_division=0)
    f1_mic = f1_score(y_true_all, y_pred_all, average='micro', zero_division=0)
    prauc_samp, prauc_mic, prauc_mac = calculate_prauc_details(y_true_all, y_prob_all)

    # ★ 终极修复：使用严格还原结构的 Patient-level 记录计算 DDI
    t_ddi = SafeDrug.ddi_rate_score(smm_record, path=ddi_path)
    
    avg_med_final = y_pred_all.sum() / y_pred_all.shape[0]
    print(f"   ↳ [Debug] 测试集平均每次就诊开药数 (AVG_MED) = {avg_med_final:.2f}")

    return {
        'jaccard': t_ja,
        'f1_samples': f1_samp,
        'f1_micro': f1_mic,
        'prauc_samples': prauc_samp,
        'prauc_micro': prauc_mic,
        'prauc_macro': prauc_mac,
        'ddi_rate': t_ddi,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--target_ddi", type=float, default=0.06)
    parser.add_argument("--kp", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="42,142,242,342,442")
    args = parser.parse_args()

    print("\n 🚀 正在预加载全体数据集，请稍候...")
    data_path = os.environ.get('BASELINE_SAFEDRUG_DATA') or _baseline_hub_view('common', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'output')))
    ddi_path = os.path.join(data_path, 'ddi_A_final.pkl')
    ddi_mask_path = os.path.join(data_path, 'ddi_mask_H.pkl')
    
    data = dill.load(open(os.path.join(data_path, 'records_final.pkl'), 'rb'))
    voc = dill.load(open(os.path.join(data_path, 'voc_final.pkl'), 'rb'))
    ddi_adj = dill.load(open(ddi_path, 'rb'))
    ddi_mask_H = dill.load(open(ddi_mask_path, 'rb'))
    molecule = dill.load(open(os.path.join(data_path, 'atc3toSMILES.pkl'), 'rb'))
    
    med_voc_idx2word = voc['med_voc'].idx2word
    med_voc_size = len(med_voc_idx2word)
    vocab_tuple = (
        len(voc['diag_voc'].idx2word), 
        len(voc['pro_voc'].idx2word), 
        med_voc_size
    )

    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point : split_point + eval_len]
    data_val = data[split_point + eval_len :]
    data_tuple = (data_train, data_val, data_test)

    seeds = [int(x.strip()) for x in args.seeds.replace(" ", ",").split(",") if x.strip()]
    all_results = defaultdict(list)

    for seed in seeds:
        res = run_single_experiment(
            seed, args, data_tuple, molecule, ddi_adj, ddi_mask_H, 
            vocab_tuple, med_voc_size, ddi_path, med_voc_idx2word
        )
        if os.environ.get("BASELINE_GRID_SEARCH", "0") == "1":
            print(
                f"[GRID] Seed {seed} => Best Val Jaccard: "
                f"{res['best_validation_jaccard']:.4f} at epoch "
                f"{res['best_validation_epoch']}"
            )
            continue
        print(f" ✅ [Test Result] Seed {seed} => Jaccard: {res['jaccard']:.4f}, DDI: {res['ddi_rate']:.4%}")
        for k, v in res.items():
            all_results[k].append(v)

        # ★ 彻底清理 GPU 显存，防止实验间状态残留
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if os.environ.get("BASELINE_GRID_SEARCH", "0") == "1":
        return

    print(f"\n{'='*60}\n 🏆 SafeDrug 5次实验指标汇总 (Mean ± Std) \n{'='*60}")
    print(f" Jaccard      : {np.mean(all_results['jaccard']):.4f} ± {np.std(all_results['jaccard']):.4f}")
    print(f" F1 (samples) : {np.mean(all_results['f1_samples']):.4f} ± {np.std(all_results['f1_samples']):.4f}")
    print(f" F1 (micro)   : {np.mean(all_results['f1_micro']):.4f} ± {np.std(all_results['f1_micro']):.4f}")
    print(f" PRAUC (samp) : {np.mean(all_results['prauc_samples']):.4f} ± {np.std(all_results['prauc_samples']):.4f}")
    print(f" PRAUC (micro): {np.mean(all_results['prauc_micro']):.4f} ± {np.std(all_results['prauc_micro']):.4f}")
    print(f" PRAUC (macro): {np.mean(all_results['prauc_macro']):.4f} ± {np.std(all_results['prauc_macro']):.4f}")
    print(f" DDI Rate     : {np.mean(all_results['ddi_rate']):.4%} ± {np.std(all_results['ddi_rate']):.4%}")
    print("=" * 60)

if __name__ == '__main__':
    main()
