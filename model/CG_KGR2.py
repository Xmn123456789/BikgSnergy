import copy
import os
import torch
import logging
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, _utils
from time import time
from utility.data_loader import construct_adj, load_kg, get_drug_cell_dict
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, accuracy_score, roc_curve
import sklearn.metrics as m
from src.aggregators import EntityAggregator, UserAggregator, EntityAggregator_cell
from data.dataset import RecoDataset

from utility.train_helper import l2_loss

# from sklearn.metrics import f1_score, roc_auc_score

from utility.evaluate_helper import ctr_evaluate, topk_settings, topk_evaluate, get_total_parameters


class CGKGR(nn.Module):
    def __init__(self, args, train_data, eval_data, test_data):
        super(CGKGR, self).__init__()
        # Dataset
        self.train_data = train_data
        self.eval_data = eval_data
        self.test_data = test_data

        self.n_cells = max(max(self.train_data[:, 2]), max(self.eval_data[:, 2]), max(self.test_data[:, 2])) + 1
        self.n_drugs = max(max(self.train_data[:, 0]), max(self.eval_data[:, 0]), max(self.test_data[:, 0]),
                           max(self.train_data[:, 1]), max(self.eval_data[:, 1]), max(self.test_data[:, 1])) + 1

        # Configuration
        self.args = args
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # General hyper-parameters
        self.n_layer = args.n_layer
        self.n_head = args.n_head
        self.batch_size = args.batch_size
        self.sample_size = args.sample_size
        self.patience = args.patience

        self.dropout = args.dropout
        self.node_dim = args.node_dim
        self.l2_weight = args.l2_weight
        self.lr = args.lr
        self.linear2 = nn.Linear(self.node_dim * 2, self.node_dim)

        # User-Item Interaction
        self.cell_drug_dict, self.drug_cell_dict = get_drug_cell_dict(train_data)

        # Knowledge graph
        data_dir = os.path.join(args.data_dir, args.data_name)
        kg_file = os.path.join(data_dir, args.kg_file)
        kg_dict, n_relation, n_entity, n_triplet = load_kg(kg_file)

        # Sample Ngh
        self.ngh_sample_dict = construct_adj(args, self.n_cells, self.n_drugs, n_entity, kg_dict, self.cell_drug_dict,
                                             self.drug_cell_dict)

        # User-Entity Aggregator
        # currently we have n_layers for entity aggregator
        Entity_aggregator = EntityAggregator
        # current we only have 1 layer for user aggregator
        User_aggregator = UserAggregator

        Entity_aggregator_cell = EntityAggregator_cell

        # Define User_aggregator
        self.user_aggregator = User_aggregator(self.args, act_f=torch.tanh, name=None).to(self.device)

        # Define Entity_aggregator_cell
        self.entity_aggregators_cell_list = nn.ModuleList()  # store all entity_aggregators
        for i in range(self.n_layer):
            if i == self.n_layer - 1:
                entity_aggregator_cell = Entity_aggregator_cell(self.args, act_f=torch.tanh, name=None).to(self.device)
            else:
                entity_aggregator_cell = Entity_aggregator_cell(self.args, act_f=F.relu, name=None).to(self.device)
            self.entity_aggregators_cell_list.append(entity_aggregator_cell)

            # Define Entity_aggregator
            self.entity_aggregators_list = nn.ModuleList()  # store all entity_aggregators
            for i in range(self.n_layer):
                if i == self.n_layer - 1:
                    entity_aggregator = Entity_aggregator(self.args, act_f=torch.tanh, name=None).to(self.device)
                else:
                    entity_aggregator = Entity_aggregator(self.args, act_f=F.relu, name=None).to(self.device)
                self.entity_aggregators_list.append(entity_aggregator)

        # Build Inputs
        self._build_inputs(self.n_cells, n_entity, n_relation)

    def _build_inputs(self, n_user, n_entity, n_relation):
        self.n_user = n_user
        self.n_entity = n_entity
        self.n_relation = n_relation

        self.user_emb_matrix = torch.nn.Embedding(self.n_user, self.node_dim)
        nn.init.xavier_uniform_(self.user_emb_matrix.weight)
        self.entity_emb_matrix = torch.nn.Embedding(self.n_entity, self.node_dim)
        nn.init.xavier_uniform_(self.entity_emb_matrix.weight)
        self.W_R = nn.Parameter(torch.Tensor(n_relation + 1, self.node_dim, self.node_dim))
        nn.init.xavier_uniform_(self.W_R)

        self.adj_u2i = torch.tensor(self.ngh_sample_dict['adj_u2i'])
        self.adj_i2u = torch.tensor(self.ngh_sample_dict['adj_i2u'])
        self.adj_e2e = torch.tensor(self.ngh_sample_dict['adj_e2e'])
        self.adj_relation = torch.tensor(self.ngh_sample_dict['adj_relation'])

    def _get_item_ngh(self, user_seeds):
        """
        :param user_seeds:      [batch_size]
        :return:                [batch_size, sample_size]
        """
        # return self.adj_u2i[user_seeds].long()
        return torch.reshape(self.adj_u2i[user_seeds], [self.adj_u2i[user_seeds].shape[0], -1]).long()

    def _get_user_ngh(self, item_seeds):
        """
        :param item_seeds:      [batch_size]
        :return:                [batch_size, sample_size]
        """
        # return self.adj_i2u[item_seeds].long()
        return torch.reshape(self.adj_i2u[item_seeds], [self.adj_u2i[item_seeds].shape[0], -1]).long()

    def _get_entity_ngh_multihop(self, item_seeds):
        """
        :param item_seeds:  [batch_size]
        :return:   entity: {[batch_size, 1], [batch_size, n_neighbor], [batch_size, n_neighbor^2], ..., [batch_size, n_neighbor^n_layer]}
                           relation: {[batch_size, n_neighbor], [batch_size, n_neighbor^2], ..., [batch_size, n_neighbor^n_layer]}
        """
        #   [batch_size, 1]
        item_seeds = torch.unsqueeze(item_seeds, dim=1)
        entities = [item_seeds]
        relations = []
        for i in range(self.n_layer):
            neighbor_entities = torch.reshape(self.adj_e2e[entities[i]], [self.batch_size, -1]).long().to(self.device)
            neighbor_relations = torch.reshape(self.adj_relation[entities[i]],
                                               [self.batch_size, -1]).long().to(self.device)
            entities.append(neighbor_entities)
            relations.append(neighbor_relations)
        return entities, relations

    def aggregate_for_cell_o(self, user_index):
        """
        :param args:
        :param user_index:              [batch_size]
        :return:                        [batch_size, dim]
        """
        # [batch_size, sample_size]
        item_ngh_index = self._get_item_ngh(user_index).to(self.device)  # 获得user的交互item
        # [batch_size, d]
        user_embedding = self.entity_emb_matrix(user_index).to(self.device)  # user_emb_matrix
        # [batch_size, sample_size, d]
        item_ngh_embedding = self.entity_emb_matrix(item_ngh_index).to(self.device)
        # W_ui:   [dim, dim]
        W_ui = self.W_R[self.n_relation].to(self.device)

        output = self.user_aggregator(user_embedding, item_ngh_embedding, W_ui)

        return output

    # def aggregate_for_cells(self, user_index, d_embeddings, user_embeddings_o):
    #     """
    #     :param args:
    #     :param user_index:              [batch_size]
    #     :return:                        [batch_size, dim]
    #     """
    #     # [batch_size, sample_size]
    #     item_ngh_index = self._get_item_ngh(user_index).to(self.device)
    #     # [batch_size, d]
    #     user_embedding = self.entity_emb_matrix(user_index).to(self.device)  # user_emb_matrix
    #     # [batch_size, sample_size, d]
    #     item_ngh_embedding = self.entity_emb_matrix(item_ngh_index).to(self.device)  # 细胞系的邻居药物嵌入
    #
    #     entities, relations = self._get_entity_ngh_multihop(user_index)
    #     entity_embeddings_cell = [self.entity_emb_matrix(i) for i in entities]
    #     is_item_layer = False
    #     for i in range(self.n_layer):
    #         entity_aggregator_cell = self.entity_aggregators_cell_list[i]
    #         if i == self.n_layer - 1:
    #             is_item_layer = True
    #
    #         entity_vectors_next_iter = []
    #         for hop in range(self.n_layer - i):
    #             # [batch_size, -1, sampled_size, dim]
    #             shape = [self.batch_size, -1, self.sample_size, self.node_dim]
    #             # [batch_size, -1, sampled_size, dim, dim]
    #             tmp_index = torch.reshape(relations[hop], [self.batch_size, -1, self.sample_size])
    #
    #             W_r = self.W_R[tmp_index]
    #             W_ui = self.W_R[self.n_relation]
    #             para = [W_r, W_ui]
    #
    #             embeddings = entity_aggregator_cell(self_embeddings=entity_embeddings_cell[hop],
    #                                                 ngh_user_embeddings=item_ngh_embedding,
    #                                                 ngh_entity_embeddings=torch.reshape(entity_embeddings_cell[hop + 1],
    #                                                                                     shape),
    #                                                 user_embeddings=d_embeddings,
    #                                                 item_embeddings=user_embedding,
    #                                                 user_embeddings_o=user_embeddings_o,
    #                                                 parameters=para,
    #                                                 is_item_layer=is_item_layer)
    #             entity_vectors_next_iter.append(embeddings)
    #         entity_embeddings = entity_vectors_next_iter
    #
    #     res = torch.reshape(entity_embeddings[0], [self.batch_size, self.node_dim])
    #
    #     # W_ui:   [dim, dim]
    #     # W_ui = self.W_R[self.n_relation].to(self.device)
    #
    #     # output = self.user_aggregator(user_embedding, item_ngh_embedding, W_ui)
    #
    #     return res

    def aggregate_for_items(self, item_index, new_user_embeddings):
        """
        :param args:
        :param item_index:              [batch_size]
        :param new_user_embeddings:     [batch_size, dim]
        :param W_R                      [n_relation, dim, dim]
        :return:
        """
        # [batch_size, sample_size]
        ngh_user_index = self._get_user_ngh(item_index).to(self.device)  # 获得交互数据中药物-细胞系邻居
        # [batch_size, dim]
        item_embeddings = self.entity_emb_matrix(item_index).to(self.device)

        # [batch_size, sample_size, dim]
        ngh_user_embeddings = self.entity_emb_matrix(ngh_user_index).to(self.device)

        # part 2: aggregate from entity side in KG
        # entities is a list of i-iter (i = 0, 1, ..., n_iter) neighbors for the batch of items
        # entity: {[batch_size, 1], [batch_size, n_neighbor], [batch_size, n_neighbor^2], ..., [batch_size, n_neighbor^n_layer]}
        # relation: {[batch_size, n_neighbor], [batch_size, n_neighbor^2], ..., [batch_size, n_neighbor^n_layer]}
        entities, relations = self._get_entity_ngh_multihop(item_index)  # 获得药物在KG中的相关实体和关系

        entity_embeddings = [self.entity_emb_matrix(i) for i in entities]  # 实体嵌入表示
        is_item_layer = False
        for i in range(self.n_layer):
            entity_aggregator = self.entity_aggregators_list[i]
            if i == self.n_layer - 1:
                is_item_layer = True

            entity_vectors_next_iter = []
            for hop in range(self.n_layer - i):
                # [batch_size, -1, sampled_size, dim]
                shape = [self.batch_size, -1, self.sample_size, self.node_dim]
                # [batch_size, -1, sampled_size, dim, dim]
                tmp_index = torch.reshape(relations[hop], [self.batch_size, -1, self.sample_size])

                W_r = self.W_R[tmp_index]
                W_ui = self.W_R[self.n_relation]
                para = [W_r, W_ui]

                embeddings = entity_aggregator(self_embeddings=entity_embeddings[hop],
                                               ngh_user_embeddings=ngh_user_embeddings,
                                               ngh_entity_embeddings=torch.reshape(entity_embeddings[hop + 1], shape),
                                               user_embeddings=new_user_embeddings,
                                               item_embeddings=item_embeddings,
                                               parameters=para,
                                               is_item_layer=is_item_layer)

                entity_vectors_next_iter.append(embeddings)
            entity_embeddings = entity_vectors_next_iter

        res = torch.reshape(entity_embeddings[0], [self.batch_size, self.node_dim])

        return res

    def forward(self, drug1, drug2, cell):

        # [batch_size, dim]
        user_embeddings_o = self.aggregate_for_cell_o(cell)
        new_item_embeddings1 = self.aggregate_for_items(drug1, user_embeddings_o)
        new_item_embeddings2 = self.aggregate_for_items(drug2, user_embeddings_o)
        # new_user_embeddings1 = self.aggregate_for_cells(cell, new_item_embeddings1, user_embeddings_o)
        # new_user_embeddings2 = self.aggregate_for_cells(cell, new_item_embeddings2, user_embeddings_o)
        # new_user_embeddings = torch.cat([new_user_embeddings1, new_user_embeddings2], dim=-1)
        # new_user_embeddings = self.linear2(new_user_embeddings)
        # new_user_embeddings = torch.max(new_user_embeddings1, new_user_embeddings2)

        combine_drug = torch.max(new_item_embeddings1, new_item_embeddings2)
        scores = torch.sum(combine_drug * user_embeddings_o, dim=-1)
        scores_normalized = torch.sigmoid(scores)

        return scores, scores_normalized

    def evaluate(self, drug1, drug2, cell, labels):
        _, scores_normalized = self.forward(drug1, drug2, cell)
        scores_normalized = scores_normalized.detach().cpu().numpy()
        auc = roc_auc_score(y_true=labels, y_score=scores_normalized)
        p, r, t = precision_recall_curve(y_true=labels, probas_pred=scores_normalized)
        aupr = m.auc(r, p)
        fpr, tpr, threshold = roc_curve(labels, scores_normalized)
        # 利用Youden's index计算阈值
        spc = 1 - fpr
        j_scores = tpr - fpr
        best_youden, youden_thresh, youden_sen, youden_spc = sorted(zip(j_scores, threshold, tpr, spc))[-1]
        predicted_label = copy.deepcopy(scores_normalized)
        youden_thresh = round(youden_thresh, 3)
        print(youden_thresh)
        scores_normalized[scores_normalized >= youden_thresh] = 1
        scores_normalized[scores_normalized < youden_thresh] = 0
        acc = accuracy_score(y_true=labels, y_pred=scores_normalized)
        return auc, aupr, acc

    def get_scores(self, user_indices, item_indices):
        _, scores_normalized = self.forward(user_indices, item_indices)
        return scores_normalized

    def train_model(self):
        # Define Eval Value
        max_eval_auc = 0.0
        best_test_auc = 0.0
        best_test_aupr = 0.0
        best_test_acc = 0.0
        best_epoch1 = 0

        # Define Dataset
        train_dataset = RecoDataset(self.train_data)
        eval_dataset = RecoDataset(self.eval_data)
        test_dataset = RecoDataset(self.test_data)

        # Define Dataloader
        train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True,
                                                       drop_last=True)
        eval_dataloader = torch.utils.data.DataLoader(dataset=eval_dataset, batch_size=self.batch_size, shuffle=True)
        test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=self.batch_size, shuffle=True)

        # Define Optimizer
        # for name, param in self.named_parameters():
        #     print(name, param.size())
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        for epoch in range(1, self.args.n_epoch + 1):
            time0 = time()
            total_loss, total_base_loss, total_reg_loss = 0.0, 0.0, 0.0
            iter = 0

            # Training
            for drug1, drug2, cell, labels in train_dataloader:
                drug1_indices = drug1.long().to(self.device)
                drug2_indices = drug2.long().to(self.device)
                cell_indices = cell.long().to(self.device)
                labels = labels.float().to(self.device)
                scores, scores_normalized = self.forward(drug1_indices, drug2_indices, cell_indices)

                # Base Loss
                self.base_loss = F.binary_cross_entropy(scores_normalized, labels)

                # L2 Loss
                self.l2_loss = l2_loss(
                    # self.user_emb_matrix(cell_indices),
                    self.entity_emb_matrix(cell_indices),
                    self.entity_emb_matrix(drug1_indices),
                    self.entity_emb_matrix(drug2_indices),
                    self.W_R,
                )

                W = self.user_aggregator.get_weight()
                b = self.user_aggregator.get_bias()
                self.l2_loss = self.l2_loss + l2_loss(
                    W,
                    b,
                )
                for aggregator in self.entity_aggregators_list:
                    W1, W2 = aggregator.get_weight()
                    b1, b2 = aggregator.get_bias()
                    self.l2_loss = self.l2_loss + l2_loss(
                        W1,
                        b1,
                    )
                    if W2 is not None:
                        self.l2_loss = self.l2_loss + l2_loss(W2)
                    if b2 is not None:
                        self.l2_loss = self.l2_loss + l2_loss(b2)

                loss = self.base_loss + self.l2_weight * self.l2_loss
                total_loss += loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                iter += 1

            time_train = time() - time0

            # Evaluate
            if self.args.task == 'ctr':
                # ctr evaluation
                time0 = time()
                train_auc, train_aupr, train_acc = ctr_evaluate(self, self.train_data, self.args.batch_size)
                eval_auc, eval_aupr, eval_acc = ctr_evaluate(self, self.eval_data, self.args.batch_size)
                test_auc, test_aupr, test_acc = ctr_evaluate(self, self.test_data, self.args.batch_size)
                if (epoch == 0):
                    best_test_auc = test_auc
                    best_test_aupr = test_aupr
                    best_test_acc = test_acc
                    earlystop_count = 0
                else:
                    if eval_auc > max_eval_auc:
                        max_eval_auc = eval_auc
                        best_test_auc = test_auc
                        best_test_aupr = test_aupr
                        best_test_acc = test_acc
                        best_epoch1 = epoch
                        earlystop_count = 0
                    if earlystop_count != self.patience:
                        earlystop_count += 1
                    else:
                        logging.info('early stop!!!!')
                        break

                time1 = time() - time0
                logging.info('Epoch %d  Loss: %.4f  Train-Time: %.3fs  CTR-eval-Time: %.3fs '
                             % (epoch, total_loss / iter, time_train, time1))
                logging.info(
                    'Train auc: %.4f  aupr: %.4f  acc: %.4f      Eval auc: %.4f  aupr: %.4f  acc: %.4f      Test auc: '
                    '%.4f  aupr: %.4f  acc: %.4f '
                    % (train_auc, train_aupr, train_acc, eval_auc, eval_aupr, eval_acc, test_auc, test_aupr, test_acc))

            else:
                raise NotImplementedError

        # k_list = [1, 5, 10, 20, 50, 100]
        return best_epoch1, best_test_auc, best_test_aupr, best_test_acc
