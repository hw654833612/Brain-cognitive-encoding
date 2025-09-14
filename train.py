import os
import shutil
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from dataloaders.hcp_new_dataset import HCPDataset_train, HCPDataset_test
from torch_geometric.loader import DataLoader
import numpy as np
import argparse
import logging
from models.new_net import new_DeBF_prompt1124, new_DeBF_prompt_ab, new_DeBF_prompt1212
import torch.backends.cudnn as cudnn
import random
from trainer_DeBF1124 import train, evaluate, evaluate2
import time
from sklearn import preprocessing
from torch_geometric.transforms import FaceToEdge

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='./data', help='Name of Experiment')
parser.add_argument('--exp', type=str,  default='PG_DCAM', help='model_name')
parser.add_argument('--max_epoch', type=int,  default=200, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=2, help='batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.001, help='basic learning rate 00002,')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed') #1337
parser.add_argument('--gpu', type=str,  default='2', help='GPU to use')
parser.add_argument('--lr_decay', type=float, default=0.7, help='Decay rate for lr decay [default: 0.7]')
parser.add_argument('--step_size', type=int, default=40, help='Decay step for lr decay [default: every 10 epochs]')

args = parser.parse_args()

train_data_path = args.root_path
snapshot_path = "./models/" + args.exp + "/"
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size * len(args.gpu.split(','))
max_epoch = args.max_epoch
base_lr = args.base_lr

LEARNING_RATE_CLIP = 1e-5
MOMENTUM_ORIGINAL = 0.1
MOMENTUM_DECCAY = 0.5
MOMENTUM_DECCAY_STEP = args.step_size

if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

if __name__ == "__main__":

    ## set log file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    xx = time.asctime()
    xx = time.strftime("%Y_%m_%d_%H_%M_%S")
    logging.basicConfig(filename=snapshot_path + '/' + xx + 'Adam_bt' + str(batch_size) + 'lr' + str(base_lr) + ".txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    print('Logging files generated!')

    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv1d') != -1:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('Linear') != -1 and m.bias is True:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm') != -1:
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)

    def bn_momentum_adjust(m, momentum):
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
            m.momentum = momentum

    ## load model
    model = new_DeBF_prompt1212(channel=62)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    model = model.apply(weights_init)


    num_params = 0
    for param in model.parameters():
        num_params += param.numel()
    print('Total number of parameters: %d' % num_params)
    print('%s model built!' % (args.exp))
    logging.info(model)
    print(device)

    main_path = ('./PG_DCAM/new_data/tmp1')
    train_dataset_mesh = HCPDataset_train(main_path, transform=FaceToEdge())
    trainloader = DataLoader(train_dataset_mesh, batch_size=2, shuffle=True, drop_last=True, num_workers=4)
    test_dataset_mesh = HCPDataset_test(main_path, transform=FaceToEdge())
    testloader = DataLoader(test_dataset_mesh, batch_size=1, shuffle=False, drop_last=False, num_workers=4)

    print('Data list read!')

    def worker_init_fn(worker_id):
        random.seed(args.seed+worker_id)

    optimizer = optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0001, amsgrad=False)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)

    logging.info("{} itertations per epoch".format(len(trainloader)))
    lr = base_lr
    # loss function
    criterion1 = nn.SmoothL1Loss()
    criterion2 = nn.CrossEntropyLoss()
    train_losses = np.zeros((200, 4))
    val_losses = np.zeros((200, 4))
    accuracy = np.zeros((200, 2))
    pcc = np.zeros((200, 2))
    r2s = np.zeros((200, 1))
    count = 0
    best_corr = 0
    best_r2 = 0
    for i in range(max_epoch):
        epoch = i
        lr = max(args.base_lr * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        logging.info('Learning rate:%f' % optimizer.state_dict()['param_groups'][0]['lr'])

        train_loss, train_mse_loss, train_contrastive_loss, train_class_loss, train_accuracy, train_pcc = train(model, trainloader, criterion1, criterion2, optimizer, device)
        val_loss, val_mse_loss, val_contrastive_loss, val_class_loss, val_accuracy, val_pcc, r2 = evaluate2(model, testloader, criterion1, criterion2, device, count)
        train_losses[count, 0], train_losses[count, 1], train_losses[count, 2], train_losses[count, 3] = train_loss, train_mse_loss, train_contrastive_loss, train_class_loss
        val_losses[count, 0], val_losses[count, 1], val_losses[count, 2], val_losses[
            count, 3] = val_loss, val_mse_loss, val_contrastive_loss, val_class_loss
        accuracy[count, 0] = train_accuracy
        accuracy[count, 1] = val_accuracy
        pcc[count, 0] = train_pcc
        pcc[count, 1] = val_pcc
        count += 1
        if val_pcc > best_corr:
            best_corr = val_pcc
            save_mode_path = os.path.join(snapshot_path, 'model16', xx + 'Adam_bt' + str(batch_size) + 'lr' + str(base_lr) + '_epoch_best_' + str(epoch+1) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
        logging.info(f"Epoch {epoch+1}/{max_epoch}, Train Loss: {train_loss:.4f}, train Accuracy: {train_accuracy:.3f} %, train Pcc: {train_pcc:.3f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.3f} %, Val Pcc: {val_pcc:.3f}, {best_corr: .4f}")
        np.savez(snapshot_path + '/loss_figure16/epoch_' + str(count) + '_metrics', train_losses=train_losses[:count, :], val_losses=val_losses[:count, :], acc=accuracy[:count, :], pcc=pcc[:count, :])
