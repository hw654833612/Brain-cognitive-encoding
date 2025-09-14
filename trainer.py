import torch
import logging
import numpy as np
import scipy.io as scio
from utils.util import ContrastiveLoss_multi, ContrastiveLoss_new
import h5py
from audtorch.metrics.functional import pearsonr
from torch.cuda.amp import GradScaler
import pandas as pd
import os
from sklearn import preprocessing
from torch_geometric.data import Data
from torch_geometric.transforms import FaceToEdge
from tqdm import tqdm
import time

# 定义训练函数
def train(model, train_loader, criterion1, criterion2, optimizer, device):
    model.train()
    scaler = GradScaler()
    running_loss = 0.0
    running_mse_loss = 0.0
    running_contrastive_loss = 0.0
    running_class_loss = 0.0
    iter_num = 0
    total = 0
    correct = 0
    pcc = 0

    parcellation = np.load('./data/parcellation2.npz')['Prompts'].astype(np.float32).T
    parcellation = torch.from_numpy(parcellation).cuda()

    hcp_mmp = scio.loadmat('./data/hcpmmp_idx.mat')['hcpmmp_idx']
    hcp_mmp = hcp_mmp[np.where(hcp_mmp > 0)]
    hcp_mmp = hcp_mmp.astype(np.float16)
    hcp_mmp = torch.from_numpy(hcp_mmp).cuda()

    h5f = h5py.File('./data/text_prompts.h5', 'r')
    promption = h5f['Prompts'][:]
    promption = promption.astype(np.float32).T
    promption = torch.from_numpy(promption).cuda()

    for i_batch, sample_batch in enumerate(train_loader):
        struc_features, edge_index, task_value, target_label = sample_batch.x, sample_batch.edge_index, sample_batch.y, torch.arange(46).type(torch.LongTensor)
        struc_features, edge_index, task_value, target_label = struc_features.to(device), edge_index.to(device), task_value.to(device), target_label.to(device)
        
        target_label = (target_label.unsqueeze(0)).expand(2, 46)
        task_value = task_value.contiguous().view(2, -1, 47)
        task_value = torch.cat((task_value[:, :, :37], task_value[:, :, 38:]), axis=2)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs_regress, outputs_class, loss, loss1, loss2, loss3 = model(struc_features, edge_index, promption, hcp_mmp, task_value, target_label)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            outputs_soft = torch.softmax(outputs_class.data, 1)
            _, predicted = torch.max(outputs_soft.data, 1)
            total += target_label.size(0)

            batch_total = target_label.size(0)
            batch_corr = (predicted == target_label).sum().item()
            batch_pcc = 0
            for i in range(task_value.size(0)):
                batch_pcc += pearsonr(outputs_regress[i, :, :].transpose(0, 1),
                                      task_value[i, :, :].transpose(0, 1)).mean().item()
            pcc += batch_pcc
            correct += batch_corr / 46
        running_loss += loss.detach().item() * batch_total
        running_mse_loss += loss1.detach().item() * batch_total
        running_contrastive_loss += loss2.detach().item() * batch_total
        running_class_loss += loss3.detach().item() * batch_total

        iter_num += 1
        logging.info('iteration %d : total loss : %f - loss_regress : %f - loss_contrastive : %f - loss_class : %f - train Accuracy : %f - train Pcc : %f' %
                     (iter_num, loss.detach().item(), loss1.detach().item(), loss2.detach().item(), loss3.detach().item(), 100 * batch_corr / (batch_total*46), batch_pcc / batch_total))

        if (i_batch+1) % 10 == 0:
            print(pcc)
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_mse_loss = running_mse_loss / len(train_loader.dataset)
    epoch_contrastive_loss = running_contrastive_loss / len(train_loader.dataset)
    epoch_class_loss = running_class_loss / len(train_loader.dataset)
    accuracy = 100 * correct / total
    pcc = pcc / total

    return epoch_loss, epoch_mse_loss, epoch_contrastive_loss, epoch_class_loss, accuracy, pcc


# 定义验证函数
def evaluate(model, val_loader, criterion1, criterion2, device, count):
    model.eval()
    running_loss = 0.0
    running_mse_loss = 0.0
    running_contrastive_loss = 0.0
    running_class_loss = 0.0
    correct = 0
    total = 0
    iter_num = 0
    pcc = 0

    hcp_mmp = scio.loadmat('./data/hcpmmp_idx.mat')['hcpmmp_idx']
    hcp_mmp = hcp_mmp[np.where(hcp_mmp > 0)].astype(np.float32)
    hcp_mmp = torch.from_numpy(hcp_mmp).cuda()

    h5f = h5py.File('./data/text_prompts.h5', 'r')
    promption = h5f['Prompts'][:]
    promption = promption.astype(np.float32).T
    promption = torch.from_numpy(promption).cuda()
    record_task = torch.zeros((39, 46))
    task_captions = pd.read_excel('./data/task_caption/task.xlsx')
    print("--------------------------------")
    with torch.no_grad():
        for i_batch, sample_batch in enumerate(val_loader):
            struc_features, edge_index, task_value, target_label = sample_batch.x, sample_batch.edge_index, sample_batch.y, torch.arange(
                46).type(torch.LongTensor)
            struc_features, edge_index, task_value, target_label = struc_features.to(device), edge_index.to(
                device), task_value.to(device), target_label.to(device)
            target_label = (target_label.unsqueeze(0))
            task_value = torch.cat((task_value[:, :37], task_value[:, 38:]), axis=1)
            task_value = task_value.unsqueeze(0)
            outputs_regress, outputs_class = model(struc_features, edge_index, promption, hcp_mmp, task_value, target_label)

            # caculate accuracy
            outputs_soft = torch.softmax(outputs_class.data, 1)
            _, predicted = torch.max(outputs_soft.data, 1)
            total += target_label.size(0)

            batch_pcc = 0
            hcp_idx = hcp_mmp > 0
            for i in range(task_value.size(0)):
                batch_pcc += pearsonr(outputs_regress[i, hcp_idx, :].transpose(0, 1),
                                      task_value[i, :, :].transpose(0, 1)).mean().item()

                record_task[i_batch, :] = pearsonr(outputs_regress[i, hcp_idx, :].transpose(0, 1),
                                      task_value[i, :, :].transpose(0, 1))[:, 0]
            batch_total = target_label.size(0)
            batch_corr = (predicted == target_label).sum().item()
            pcc += batch_pcc
            correct += batch_corr / 46
            logging.info(
                'iteration %d - val Accuracy : %f - val Pcc : %f' % (
                iter_num, 100 * batch_corr / (batch_total*46), batch_pcc / batch_total))

            iter_num += 1


    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_mse_loss = running_mse_loss / len(val_loader.dataset)
    epoch_contrastive_loss = running_contrastive_loss / len(val_loader.dataset)
    epoch_class_loss = running_class_loss / len(val_loader.dataset)
    accuracy = 100 * correct / total
    pcc = pcc / total
    torch.cuda.empty_cache()
    for ii in range(46):
        logging.info(
            ' %s :  %f' % (task_captions.iloc[ii, 0], record_task[:, ii].mean().item()))
    return epoch_loss, epoch_mse_loss, epoch_contrastive_loss, epoch_class_loss, accuracy, pcc
    
import os.path as osp

def compute_corr_coeff(A,B):
    # Rowwise mean of input arrays & subtract from input arrays
    A_mA = A - A.mean(1)[:,None]
    B_mB = B - B.mean(1)[:,None]

    # Sum of squares across rows
    ssA = (A_mA**2).sum(1)
    ssB = (B_mB**2).sum(1)

    # corr coeff
    return np.dot(A_mA,B_mB.T)/np.sqrt(np.dot(ssA[:,None],ssB[None]))