import math
import dill
import json
import torch
import os
import time
import numpy as np
import torch.nn.functional as F
from collections import defaultdict
from utils import train_test_split, calculate_metrics, ddi_rate_score, llprint
from model.models import MedAlign

class MedAlignTrainer():
    def __init__(self, config, device, datasets, new_datasets,drug_text_embs):
        super(MedAlignTrainer, self).__init__()
        self.use_cuda = config["USE_CUDA"]
        self.device = device
        self.ddi_adj, self.ddi_mask_H, self.data, self.molecule, self.voc = datasets
        self.drug_smile_matrix, self.smile_subs_matrix, self.smile_sub_voc, self.smile_sub_degree, self.smile_sub_recency = new_datasets
        self.drug_text_embs=drug_text_embs

        for i in range(len(self.data)):
            for j in range(len(self.data[i])):
                self.data[i][j] = self.data[i][j][:3]
        # print(self.data)
        self.root = config["ROOT"]
        self.task = config["TASK"]
        self.epochs = config["EPOCH"]
        self.embed_dim = config["DIM"]
        self.batch_sz = config["BATCH"]
        self.lr = config["LR"]
        self.wd = config["WD"]
        self.ratio = config["RATIO"]

        self.target_ddi = config["DDI"]
        self.kp = config['KP']
        self.model_name = config["MODEL"]
        self.log = config['LOG']
        self.hist = config['HIST']

        self.result = {}

        self.get_data()


    def get_data(self):
        # voc
        self.diag_voc, self.pro_voc, self.med_voc = self.voc["diag_voc"], self.voc["pro_voc"], self.voc["med_voc"]
        self.smile_voc, self.sub_voc = self.smile_sub_voc['smile_voc'], self.smile_sub_voc['sub_voc']
        self.voc_size = (
        len(self.diag_voc.idx2word), len(self.pro_voc.idx2word), len(self.med_voc.idx2word), len(self.smile_voc),
        len(self.sub_voc))
        # device
        self.drug_smile_matrix = torch.tensor(self.drug_smile_matrix, dtype=torch.float).to(self.device)
        self.smile_subs_matrix = torch.tensor(self.smile_subs_matrix, dtype=torch.float).to(self.device)
        self.smile_sub_recency = torch.tensor(self.smile_sub_recency, dtype=torch.float).to(self.device)
        self.smile_sub_degree = torch.tensor(self.smile_sub_degree, dtype=torch.float).to(self.device)
        self.ddi_adj = torch.tensor(self.ddi_adj, dtype=torch.float).to(self.device)

        # train-test split
        split_point = int(len(self.data) * self.ratio)
        self.data_train, self.data_test, self.data_valid = train_test_split(self.data, split_point)



    def get_model(self):
        model = MedAlign(self.voc_size, self.embed_dim, self.drug_smile_matrix, self.smile_subs_matrix, self.ddi_adj,
                        (self.smile_sub_recency, self.smile_sub_degree), self.device,self.drug_text_embs)
        model = model.to(self.device)
        return model

    def get_opt(self, model):
        optimizer = torch.optim.Adam(params=model.parameters(), lr=self.lr, weight_decay=self.wd)
        return optimizer

    def train(self, model, data, criterion, optimizer, epoch):
        print('Training Epoch {}:'.format(epoch))
        model.to(self.device)
        model.train()
        ddi_losses_epoch = []
        pre = [0.06 for i in range(self.hist)]
        pre_ddi = [0 for i in range(self.hist)]
        model.Modality_Alignment()
        for step, input in enumerate(data):  # patient
            loss = 0
            for idx, adm in enumerate(input):  # visit
                seq_input = input[: idx + 1]  # k visit
                # print(seq_input)
                loss_bce_target = np.zeros((1, self.voc_size[2]))
                loss_bce_target[:, adm[2]] = 1
                loss_multi_target = np.full((1, self.voc_size[2]), -1)
                for idx, item in enumerate(adm[2]):
                    loss_multi_target[0][idx] = item
                # result, loss_ddi,ot_loss_structure,ot_loss_text = model(seq_input)

                result, loss_ddi = model(seq_input)
                loss_bce = F.binary_cross_entropy_with_logits(
                    result, torch.FloatTensor(loss_bce_target).to(self.device)
                )
                loss_multi = F.multilabel_margin_loss(
                    torch.sigmoid(result), torch.LongTensor(loss_multi_target).to(self.device)
                )
                result = torch.sigmoid(result).detach().cpu().numpy()[0]


                result[result >= 0.5] = 1
                result[result < 0.5] = 0
                y_label = np.where(result == 1)[0]  # [1, drug_num]
                current_ddi_rate = ddi_rate_score(
                    [[y_label]], self.ddi_adj
                )

                # # stack
                pre.pop(0)
                pre.append(current_ddi_rate)
                avg_ddi = sum(pre) / len(pre)

                pre_ddi.pop(0)
                pre_ddi.append(loss_ddi)

                ddi_losses_epoch.append(loss_ddi.detach().cpu().item())

                if avg_ddi <= self.target_ddi:
                    if current_ddi_rate <= self.target_ddi:
                        loss = 0.95 * loss_bce + 0.05 * loss_multi
                    else:
                        loss = (
                                0.99 * (0.95 * loss_bce + 0.05 * loss_multi)
                                + 0.01 * loss_ddi  #
                        )
                else:
                    y = 0.95

                    beta = self.kp * (1 / (avg_ddi / self.target_ddi - 1 + 1e-8))
                    beta = min(math.tanh(beta), 1)
                    loss = (
                            beta * (y * loss_bce + (1 - y) * loss_multi)
                            + (1 - beta) * loss_ddi
                    )
                loss=loss.to(self.device)
                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=0.1, norm_type=2)
                optimizer.step()

            llprint("\rtraining step: {} / {}".format(step, len(data)))
        print()
        return sum(ddi_losses_epoch) / len(ddi_losses_epoch)

    def eval(self, model, data, prediction_path=None):
        print('Evaluating:')
        model.eval()
        smm_record = []
        ja, prauc, avg_p, avg_r, avg_f1 = [[] for _ in range(5)]
        med_cnt, visit_cnt = 0, 0
        all_y_true, all_y_prob, all_y_pred = [], [], []

        for step, input in enumerate(data):
            y_gt, y_pred, y_pred_prob, y_pred_label = [], [], [], []
            for adm_idx, adm in enumerate(input):
                target_output, *_ = model(input[: adm_idx + 1])
                y_gt_tmp = np.zeros(self.voc_size[2])
                y_gt_tmp[adm[2]] = 1
                y_gt.append(y_gt_tmp)  # binary label

                # prediction prod
                target_output = torch.sigmoid(target_output).detach().cpu().numpy()[0]
                y_pred_prob.append(target_output)
                all_y_true.append(y_gt_tmp)
                all_y_prob.append(target_output)

                # prediction med set
                #原0.5
                y_pred_tmp = target_output.copy()
                y_pred_tmp[y_pred_tmp >= 0.5] = 1
                y_pred_tmp[y_pred_tmp < 0.5] = 0
                y_pred.append(y_pred_tmp)
                all_y_pred.append(y_pred_tmp)

                # prediction label
                y_pred_label_tmp = np.where(y_pred_tmp == 1)[0]
                y_pred_label.append(sorted(y_pred_label_tmp))

                visit_cnt += 1
                med_cnt += len(y_pred_label_tmp)
            smm_record.append(y_pred_label)

            adm_ja, adm_prauc, adm_avg_p, adm_avg_r, adm_avg_f1 = calculate_metrics(
                np.array(y_gt), np.array(y_pred), np.array(y_pred_prob)
            )
            ja.append(adm_ja)
            prauc.append(adm_prauc)
            avg_p.append(adm_avg_p)
            avg_r.append(adm_avg_r)
            avg_f1.append(adm_avg_f1)
            llprint("\rtest step: {} / {}".format(step, len(data)))

        # ddi rate
        ddi_rate = ddi_rate_score(smm_record, self.ddi_adj)

        llprint(
            "\nDDI Rate: {:.4}, Jaccard: {:.4},  PRAUC: {:.4}, AVG_PRC: {:.4}, AVG_RECALL: {:.4}, AVG_F1: {:.4}, AVG_MED: {:.4}\n".format(
                ddi_rate,
                np.mean(ja),
                np.mean(prauc),
                np.mean(avg_p),
                np.mean(avg_r),
                np.mean(avg_f1),
                med_cnt / visit_cnt,
            )
        )

        if prediction_path:
            os.makedirs(os.path.dirname(os.path.abspath(prediction_path)), exist_ok=True)
            np.savez_compressed(
                prediction_path,
                y_true=np.asarray(all_y_true, dtype=np.int8),
                y_prob=np.asarray(all_y_prob, dtype=np.float32),
                y_pred_native=np.asarray(all_y_pred, dtype=np.int8),
                score_semantics=np.asarray(['sigmoid_probability']),
                prediction_policy=np.asarray(['fixed_threshold_0.5']),
            )
            print(f'[PRED] saved {len(all_y_true)} visits: {prediction_path}')

        return (
            ddi_rate,
            np.mean(ja),
            np.mean(prauc),
            np.mean(avg_p),
            np.mean(avg_r),
            np.mean(avg_f1),
            med_cnt / visit_cnt,
        )

    def main(self, test=False, case=False):
        model = self.get_model()
        optimizer = self.get_opt(model)
        criterion = None
        history = defaultdict(list)
        best_epoch, best_ja = 0, 0

        ddi_losses, ddi_values = [], []
        epochs_without_improvement = 0
        patience = 20

        save_dir = os.path.join(self.log, self.model_name + '-' + self.task)
        os.makedirs(save_dir, exist_ok=True)
        best_model_path = os.path.join(save_dir, "best.model")

        for epoch in range(self.epochs):
            start = time.time()
            ddi_mean = self.train(model, self.data_train, criterion, optimizer, epoch)
            ddi_losses.append(ddi_mean)
            end = time.time()
            ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = self.eval(
                model, self.data_valid)
            print(
                "all time: {}, test time: {}".format(
                    time.time() - start, time.time() - end
                )
            )
            ddi_values.append(ddi_rate)

            history["ja"].append(ja)
            history["ddi_rate"].append(ddi_rate)
            history["avg_p"].append(avg_p)
            history["avg_r"].append(avg_r)
            history["avg_f1"].append(avg_f1)
            history["prauc"].append(prauc)
            history["med"].append(avg_med)

            if epoch >= 5:
                print(
                    "ddi: {}, Med: {}, Ja: {}, F1: {}, PRAUC: {}".format(
                        np.mean(history["ddi_rate"][-5:]),
                        np.mean(history["med"][-5:]),
                        np.mean(history["ja"][-5:]),
                        np.mean(history["avg_f1"][-5:]),
                        np.mean(history["prauc"][-5:]),
                    )
                )

            torch.save(
                model.state_dict(),
                open(os.path.join(self.log, self.model_name + '-' + self.task,
                                  "Epoch_{}_TARGET_{:.2}_JA_{:.4}_DDI_{:.4}.model".format(
                                      epoch, self.target_ddi, ja, ddi_rate), ), "wb", ), )

            if epoch == 0 or best_ja < ja:
                best_epoch = epoch
                best_ja = ja
                epochs_without_improvement = 0
                torch.save(model.state_dict(), best_model_path)
            elif best_ja >= ja:
                epochs_without_improvement += 1
            print("best_epoch: {}".format(best_epoch))
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}. No improvement in {patience} epochs.")
                break
        with open(os.path.join(
                self.log,
                self.model_name + '-' + self.task, "ddi_loss_{}.txt".format(self.model_name)
        ), 'w') as Fout:
            for dloss, dvalue in zip(ddi_losses, ddi_values):
                Fout.write(f'{dloss}\t{dvalue}\n')

        dill.dump(
            history,
            open(
                os.path.join(
                    self.log, self.model_name + '-' + self.task, "history2_{}.pkl".format(self.model_name)
                ),
                "wb",
            ),
        )

        best_index = int(best_epoch)
        validation_metrics = {
            "best_validation_epoch": best_index,
            "best_validation_jaccard": float(best_ja),
            "validation_ddi_rate": float(history["ddi_rate"][best_index]),
            "validation_prauc": float(history["prauc"][best_index]),
            "validation_precision": float(history["avg_p"][best_index]),
            "validation_recall": float(history["avg_r"][best_index]),
            "validation_f1_samples": float(history["avg_f1"][best_index]),
            "validation_avg_pred_meds": float(history["med"][best_index]),
            "epochs_trained": int(len(history["ja"])),
        }
        run_dir = os.environ.get("BASELINE_RUN_DIR", save_dir)
        os.makedirs(run_dir, exist_ok=True)
        validation_path = os.path.join(run_dir, "validation_metrics.json")
        with open(validation_path, "w", encoding="utf-8") as handle:
            json.dump(validation_metrics, handle, indent=2, ensure_ascii=False)
        print(f"Validation metrics saved to {validation_path}")

        if os.environ.get("BASELINE_GRID_SEARCH", "0") == "1":
            print("[GRID] Test evaluation skipped during hyperparameter search")
            return validation_metrics

        if os.path.isfile(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        test_values = self.eval(
            model,
            self.data_test,
            prediction_path=os.environ.get('BASELINE_PRED_NPZ'),
        )
        test_ddi, test_ja, test_prauc, test_p, test_r, test_f1, test_avg_med = test_values
        test_visit_count = sum(len(patient) for patient in self.data_test)
        test_gt_count = sum(len(adm[2]) for patient in self.data_test for adm in patient)
        test_metrics = {
            "checkpoint": best_model_path,
            "best_validation_epoch": int(best_epoch),
            "best_validation_jaccard": float(best_ja),
            "ddi_rate": float(test_ddi),
            "jaccard": float(test_ja),
            "prauc": float(test_prauc),
            "precision": float(test_p),
            "recall": float(test_r),
            "f1_samples": float(test_f1),
            "avg_pred_meds": float(test_avg_med),
            "avg_gt_meds": float(test_gt_count / test_visit_count) if test_visit_count else 0.0,
            "test_visits": int(test_visit_count),
        }
        with open(os.path.join(save_dir, "test_metrics.json"), "w", encoding="utf-8") as handle:
            json.dump(test_metrics, handle, indent=2, ensure_ascii=False)
        print(f"Final test metrics saved to {os.path.join(save_dir, 'test_metrics.json')}")


