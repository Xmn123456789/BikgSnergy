from warnings import simplefilter

simplefilter(action='ignore', category=FutureWarning)

import os
import sys
import torch
import numpy as np
from src.parse import *
from utility.log_helper import *
from utility.data_loader import data_split, load_data
from utility.train_helper import set_random_seed
from data.dataset import RecoDataset
from model.CG_KGR2 import CGKGR
import warnings

warnings.filterwarnings('ignore')#忽略所有警告

if __name__ == "__main__":
    PATH = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(PATH)
    ROOT = os.path.join(PATH, '/')
    sys.path.append(ROOT)

    #### Add Configuration ####
    #args = parse_args_OS()
    #args = parse_args_DrugCombDB()
    args = parse_args_DrugCombDB()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    #### Log Information ####
    log_name = create_log_name(args.saved_dir)

    log_config(path=args.saved_dir, name=log_name, level=logging.DEBUG, console_level=logging.DEBUG, console=True)
    logging.info(args)
    logging.info('CG-KGR experiments.')

    #### Data split ####
    dataset_dir = os.path.join(PATH, args.data_dir, args.data_name)
    if os.path.isfile(os.path.join(dataset_dir, 'train5.csv')):
        print('The dataset has been split')
    else:
        data_split(args)

    #### Create Dataset ####
    file_name = [1, 2, 3, 4, 5]
    # file_name = [2]
    auc = []
    aupr = []
    acc = []
    # f1 = []

    k_list = []
    for i in file_name:
        train_file = 'train' + str(i) + '.csv'
        eval_file = 'valid' + str(i) + '.csv'
        test_file = 'test' + str(i) + '.csv'

        logging.info(train_file)

        train_data, eval_data, test_data = load_data(args, train_file, eval_file, test_file)

        #### Define Recommender ####
        recommender = CGKGR(args, train_data, eval_data, test_data).to(device)

        #### Set Random Seed ####
        set_random_seed(args.seed)

        #### Training ####
        # for para in recommender.named_parameters():
        #     print(para)
        best_epoch1, best_test_auc, best_test_aupr, best_test_acc = recommender.train_model()
        path = 'save/model_save-' + str(i)     # 这里会报错，你可以在当前目录中建一个文件夹为save，用来保存模型训练的参数，或者删掉这段代码，不保存训练参数
        torch.save(recommender.state_dict(), path)

        logging.info('')
        auc.append(best_test_auc)
        aupr.append(best_test_aupr)
        acc.append(best_test_acc)

        logging.info(
            'CV: %d   CTR Evaluation - Best epoch: %d   corresponding Test auc: %.4f    corresponding Test aupr: %.4f '
            '   corresponding Test acc: %.4f '
            % (i, best_epoch1, best_test_auc, best_test_aupr, best_test_acc))

        # logging.info('Top@k Evaluation')
        # for j, k in enumerate(k_list):
        #     idx = best_epoch2[j]
        #     recall_list[j].append(test_recall_list[idx - 1][j])
        #     ndcg_list[j].append(test_ndcg_list[idx - 1][j])
        #     logging.info('Top@%d:  Best epoch: %d   corresponding Test R: %.4f    corresponding Test NDCG: %.4f'
        #                  % (k, best_epoch2[j], test_recall_list[idx - 1][j], test_ndcg_list[idx - 1][j]))
        logging.info('--------------------------------')
        logging.info('')

    # for i, k in enumerate(k_list):
    #     logging.info('Top@%d recommendation:   Avg-best-R %.4f | Avg-best-NDCG: %.4f ' %
    #                  (k, np.mean(recall_list[i]), np.mean(ndcg_list[i])))

    logging.info('Avg-best-auc %.4f | Avg-best-aupr: %.4f | Avg-best-acc: %.4f | Max-best-Auc: %.4f | Max-best-aupr: '
                 '%.4f | Max-best-acc: %.4f' %
                 (np.mean(auc), np.mean(aupr), np.mean(acc), max(auc), max(aupr), max(acc)))
    logging.info('********************************************************************************************')
    logging.info('********************************************************************************************')
