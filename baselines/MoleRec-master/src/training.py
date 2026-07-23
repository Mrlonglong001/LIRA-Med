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
from util import llprint, multi_label_metric, ddi_rate_score, get_n_params
import time
from collections import defaultdict
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.nn.functional import multilabel_margin_loss
import math
import dill
import json


def eval_one_epoch(model, data_eval, voc_size, drug_data, threshold=0.5):
    """单轮评估，返回指标字典（与 HAC-Rec evaluate.py 对齐）"""
    model = model.eval()
    all_y_gt, all_y_pred, all_y_pred_prob = [], [], []
    smm_record = []
    med_cnt, visit_cnt = 0, 0
    for step, input_seq in enumerate(data_eval):
        y_gt, y_pred, y_pred_prob = [], [], []
        for adm_idx, adm in enumerate(input_seq):
            output, _ = model(
                patient_data=input_seq[:adm_idx + 1],
                **drug_data
            )
            y_gt_tmp = np.zeros(voc_size[2])
            y_gt_tmp[adm[2]] = 1
            y_gt.append(y_gt_tmp)

            output = torch.sigmoid(output).detach().cpu().numpy()[0]
            y_pred_prob.append(output)

            y_pred_tmp = output.copy()
            y_pred_tmp[y_pred_tmp >= threshold] = 1
            y_pred_tmp[y_pred_tmp < threshold] = 0
            y_pred.append(y_pred_tmp)

            visit_cnt += 1
            med_cnt += np.sum(y_pred_tmp)
        smm_record.append([np.where(y == 1)[0] for y in y_pred])
        all_y_gt.extend(y_gt)
        all_y_pred.extend(y_pred)
        all_y_pred_prob.extend(y_pred_prob)
        llprint('\rtest step: {} / {}'.format(step + 1, len(data_eval)))

    y_gt = np.array(all_y_gt)
    y_pred = np.array(all_y_pred)
    y_prob = np.array(all_y_pred_prob)

    metrics = multi_label_metric(y_gt, y_pred, y_prob)
    ddi_rate = ddi_rate_score(smm_record, path=os.path.join(os.environ.get('BASELINE_COMMON_DATA') or _baseline_hub_view('common', '../data'), 'ddi_A_final.pkl'))
    metrics['ddi_rate'] = ddi_rate
    metrics['avg_med'] = med_cnt / visit_cnt

    output_str = (
        '\nDDI Rate: {:.4f}, Jaccard: {:.4f}, '
        'F1(s): {:.4f}, F1(micro): {:.4f}, F1(macro): {:.4f}, '
        'PRAUC(s): {:.4f}, PRAUC(micro): {:.4f}, PRAUC(macro): {:.4f}, '
        'AVG_MED: {:.4f}\n'
    )
    llprint(output_str.format(
        ddi_rate, metrics['jaccard'],
        metrics['f1_sample'], metrics['f1_micro'], metrics['f1_macro'],
        metrics['prauc_samples'], metrics['prauc_micro'], metrics['prauc_macro'],
        metrics['avg_med']
    ))
    return metrics


def ddi_safe_mask(y_prob, ddi_matrix, threshold, penalty):
    """DDI 安全屏障后处理（与 HAC-Rec evaluate.py 完全一致）"""
    safe_prob = y_prob.copy()
    for i in range(y_prob.shape[0]):
        pred_idx = np.where(safe_prob[i] >= threshold)[0]
        if len(pred_idx) < 2:
            continue
        for a in range(len(pred_idx)):
            for b in range(a + 1, len(pred_idx)):
                da, db = pred_idx[a], pred_idx[b]
                if da < ddi_matrix.shape[0] and (ddi_matrix[da, db] == 1 or ddi_matrix[db, da] == 1):
                    if safe_prob[i, da] > safe_prob[i, db]:
                        safe_prob[i, db] -= penalty
                    else:
                        safe_prob[i, da] -= penalty
    return safe_prob


def Test(model, model_path, device, data_test, voc_size, drug_data,
         seed=42, threshold=0.5, penalty=0.15):
    """
    测试函数（与 HAC-Rec 评估流程对齐）:
    - 基线评估 (threshold)
    - DDI 安全屏障后处理 (penalty)
    - 10x bootstrap 汇报均值±标准差
    """
    with open(model_path, 'rb') as Fin:
        model.load_state_dict(torch.load(Fin, map_location=device))
    model = model.to(device).eval()
    print('--------------------Begin Testing--------------------')

    # 加载 DDI 矩阵
    ddi_path = os.path.join(os.environ.get('BASELINE_COMMON_DATA') or _baseline_hub_view('common', '../data'), 'ddi_A_final.pkl')
    with open(ddi_path, 'rb') as Fin:
        ddi_matrix = dill.load(Fin)
    if not isinstance(ddi_matrix, np.ndarray):
        ddi_matrix = np.array(ddi_matrix)

    pred_npz = os.environ.get("BASELINE_PRED_NPZ")
    if pred_npz:
        all_y_gt_full, all_y_prob_full = [], []
        with torch.no_grad():
            for input_seq in data_test:
                for adm_idx, adm in enumerate(input_seq):
                    output, _ = model(
                        patient_data=input_seq[:adm_idx + 1],
                        **drug_data
                    )
                    prob = torch.sigmoid(output).detach().cpu().numpy()[0]
                    y_gt_tmp = np.zeros(voc_size[2])
                    y_gt_tmp[adm[2]] = 1
                    all_y_prob_full.append(prob)
                    all_y_gt_full.append(y_gt_tmp)
        os.makedirs(os.path.dirname(os.path.abspath(pred_npz)), exist_ok=True)
        np.savez_compressed(
            pred_npz,
            y_true=np.asarray(all_y_gt_full, dtype=np.int8),
            y_prob=np.asarray(all_y_prob_full, dtype=np.float32),
            y_pred_native=(np.asarray(all_y_prob_full) >= threshold).astype(np.int8),
            seed=np.array([seed], dtype=np.int64),
            score_semantics=np.asarray(['sigmoid_probability']),
            prediction_policy=np.asarray([f'fixed_threshold_{threshold:g}']),
        )
        print(f"[PRED] saved: {pred_npz}")

    sample_size = round(len(data_test) * 0.8)
    np.random.seed(seed)

    all_results = []
    for _ in range(10):
        np.random.seed(seed)  # 每次都用同一 seed 采样，保证可复现
        test_sample = np.random.choice(data_test, sample_size, replace=True)

        # === 基线评估 ===
        base_metrics = eval_one_epoch(model, test_sample, voc_size, drug_data, threshold=threshold)
        result = {f'base_{k}': v for k, v in base_metrics.items()}

        # === DDI 安全屏障 ===
        # 收集 y_prob 和 y_gt 用于后处理
        model_test = model.eval()
        all_y_gt, all_y_prob = [], []
        with torch.no_grad():
            for input_seq in test_sample:
                for adm_idx, adm in enumerate(input_seq):
                    output, _ = model(
                        patient_data=input_seq[:adm_idx + 1],
                        **drug_data
                    )
                    output = torch.sigmoid(output).detach().cpu().numpy()[0]
                    all_y_prob.append(output)
                    y_gt_tmp = np.zeros(voc_size[2])
                    y_gt_tmp[adm[2]] = 1
                    all_y_gt.append(y_gt_tmp)

        y_gt_arr = np.array(all_y_gt)
        y_prob_arr = np.array(all_y_prob)
        safe_prob = ddi_safe_mask(y_prob_arr, ddi_matrix, threshold, penalty)
        safe_pred = (safe_prob >= threshold).astype(int)
        safe_metrics = multi_label_metric(y_gt_arr, safe_pred, safe_prob)
        safe_metrics['ddi_rate'] = ddi_rate_score(
            [[np.where(safe_pred[i] == 1)[0] for i in range(safe_pred.shape[0])]],
            path=ddi_path
        )
        safe_metrics['avg_med'] = safe_pred.sum(axis=1).mean()
        result.update({f'safe_{k}': v for k, v in safe_metrics.items()})

        all_results.append(result)

    # 汇总 10x bootstrap 结果
    import pandas as pd
    df = pd.DataFrame(all_results)

    print('\n' + '=' * 70)
    print('  基线评估 (threshold={:.2f})'.format(threshold))
    print('=' * 70)
    base_keys = [k for k in df.columns if k.startswith('base_')]
    for k in base_keys:
        name = k.replace('base_', '')
        vals = df[k].dropna()
        if len(vals) > 0:
            if k == 'base_ddi_rate':
                print(f"  {name:<18}: {vals.mean():.4f} ± {vals.std():.4f}")
            else:
                print(f"  {name:<18}: {vals.mean():.4f} ± {vals.std():.4f}")

    print('\n' + '=' * 70)
    print('  DDI 安全屏障 (penalty={:.2f})'.format(penalty))
    print('=' * 70)
    safe_keys = [k for k in df.columns if k.startswith('safe_')]
    for k in safe_keys:
        name = k.replace('safe_', '')
        vals = df[k].dropna()
        if len(vals) > 0:
            if k == 'safe_ddi_rate':
                print(f"  {name:<18}: {vals.mean():.4f} ± {vals.std():.4f}")
            else:
                print(f"  {name:<18}: {vals.mean():.4f} ± {vals.std():.4f}")

    # 返回汇总字典（便于 run_experiment.py 解析）
    summary = {}
    for k in base_keys + safe_keys:
        vals = df[k].dropna()
        if len(vals) > 0:
            summary[k] = {'mean': float(vals.mean()), 'std': float(vals.std())}
    return summary


def Train(
    model, device, data_train, data_eval, voc_size, drug_data,
    optimizer, log_dir, coef, target_ddi, EPOCH=50
):
    history, best_epoch, best_ja = defaultdict(list), 0, 0
    total_train_time, ddi_losses, ddi_values = 0, [], []
    for epoch in range(EPOCH):
        print(f'----------------Epoch {epoch + 1}------------------')
        model = model.train()
        tic, ddi_losses_epoch = time.time(), []
        for step, input_seq in enumerate(data_train):
            for adm_idx, adm in enumerate(input_seq):
                bce_target = torch.zeros((1, voc_size[2])).to(device)
                bce_target[:, adm[2]] = 1

                multi_target = -torch.ones((1, voc_size[2])).long()
                for idx, item in enumerate(adm[2]):
                    multi_target[0][idx] = item
                multi_target = multi_target.to(device)

                result, loss_ddi = model(
                    patient_data=input_seq[:adm_idx + 1],
                    **drug_data
                )

                sigmoid_res = torch.sigmoid(result)

                loss_bce = binary_cross_entropy_with_logits(result, bce_target)
                loss_multi = multilabel_margin_loss(sigmoid_res, multi_target)

                result = sigmoid_res.detach().cpu().numpy()[0]
                result[result >= 0.5] = 1
                result[result < 0.5] = 0
                y_label = np.where(result == 1)[0]
                current_ddi_rate = ddi_rate_score(
                    [[y_label]], path=os.path.join(os.environ.get('BASELINE_COMMON_DATA') or _baseline_hub_view('common', '../data'), 'ddi_A_final.pkl')
                )

                if current_ddi_rate <= target_ddi:
                    loss = 0.95 * loss_bce + 0.05 * loss_multi
                else:
                    beta = coef * (1 - (current_ddi_rate / target_ddi))
                    beta = min(math.exp(beta), 1)
                    loss = beta * (0.95 * loss_bce + 0.05 * loss_multi) \
                        + (1 - beta) * loss_ddi

                ddi_losses_epoch.append(loss_ddi.detach().cpu().item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            llprint('\rtraining step: {} / {}'.format(step, len(data_train)))
        ddi_losses.append(sum(ddi_losses_epoch) / len(ddi_losses_epoch))
        print(f'\nddi_loss : {ddi_losses[-1]}\n')
        train_time, tic = time.time() - tic, time.time()
        total_train_time += train_time
        metrics = eval_one_epoch(model, data_eval, voc_size, drug_data)
        ddi_rate = metrics['ddi_rate']
        ja = metrics['jaccard']
        prauc = metrics['prauc_samples']
        avg_f1 = metrics['f1_sample']
        avg_med = metrics['avg_med']
        print(f'training time: {train_time}, testing time: {time.time() - tic}')
        ddi_values.append(ddi_rate)
        history['ja'].append(ja)
        history['ddi_rate'].append(ddi_rate)
        history['avg_f1'].append(avg_f1)
        history['prauc'].append(prauc)
        history['med'].append(avg_med)
        history['f1_sample'].append(metrics['f1_sample'])
        history['f1_micro'].append(metrics['f1_micro'])
        history['f1_macro'].append(metrics['f1_macro'])
        history['prauc_samples'].append(metrics['prauc_samples'])
        history['prauc_micro'].append(metrics['prauc_micro'])
        history['prauc_macro'].append(metrics['prauc_macro'])

        if epoch >= 5:
            print('ddi: {}, Med: {}, Ja: {}, F1: {}, PRAUC: {}'.format(
                np.mean(history['ddi_rate'][-5:]),
                np.mean(history['med'][-5:]),
                np.mean(history['ja'][-5:]),
                np.mean(history['avg_f1'][-5:]),
                np.mean(history['prauc'][-5:])
            ))

        model_name = 'Epoch_{}_TARGET_{:.2f}_JA_{:.4f}_DDI_{:.4f}.model'.format(
            epoch, target_ddi, ja, ddi_rate
        )
        torch.save(model.state_dict(), os.path.join(log_dir, model_name))
        if epoch != 0 and best_ja < ja:
            best_epoch = epoch
            best_ja = ja
        print('best_epoch: {}'.format(best_epoch))
        with open(os.path.join(log_dir, 'best.txt'), 'a') as Fout:
            Fout.write(f'{best_epoch}\n')
        with open(os.path.join(log_dir, 'ddi_losses.txt'), 'w') as Fout:
            for dloss, dvalue in zip(ddi_losses, ddi_values):
                Fout.write(f'{dloss}\t{dvalue}\n')

        with open(os.path.join(log_dir, 'history.pkl'), 'wb') as Fout:
            dill.dump(history, Fout)
    print('avg training time/epoch: {:.4f}'.format(total_train_time / EPOCH))
    best_metrics = {
        'best_validation_epoch': int(best_epoch),
        'best_validation_jaccard': float(history['ja'][best_epoch]),
        'validation_prauc': float(history['prauc'][best_epoch]),
        'validation_ddi_rate': float(history['ddi_rate'][best_epoch]),
        'validation_f1_samples': float(history['avg_f1'][best_epoch]),
        'validation_avg_pred_meds': float(history['med'][best_epoch]),
        'epochs_trained': int(len(history['ja'])),
    }
    run_dir = os.environ.get('BASELINE_RUN_DIR')
    if run_dir:
        metrics_path = os.path.join(run_dir, 'validation_metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as fout:
            json.dump(best_metrics, fout, indent=2)
        print('[GRID] validation metrics saved:', metrics_path)
