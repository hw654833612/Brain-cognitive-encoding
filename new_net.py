import torch
import torch.nn as nn
import math
from torch.autograd import Variable
from torch_geometric.nn.conv import GATConv
from .local import LGA
import torch.nn.functional as F
from torch.nn.init import normal
import time
from utils.util import ContrastiveLoss_new, ContrastiveLoss_multi
from .net_utils import TransformerBlock, ContextModel

class PositionalEncoding(nn.Module):
   "Implement the PE function."

   def __init__(self, d_model, dropout, max_len=5000):
      super(PositionalEncoding, self).__init__()
      self.dropout = nn.Dropout(p=dropout)

      # Compute the positional encodings once in log space.
      pe = torch.zeros(max_len, d_model)
      position = torch.arange(0, max_len).unsqueeze(1)
      div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-1 * math.log(10000.0) / d_model))
      pe[:, 0::2] = torch.sin(position * div_term)
      pe[:, 1::2] = torch.cos(position * div_term)
      pe = pe.unsqueeze(0)
      self.register_buffer('pe', pe)

   def forward(self, x):
       x = x + Variable(self.pe[:, :x.size(1)],
                       requires_grad=False)
       return self.dropout(x)


class PG_DCAM(nn.Module):
    def __init__(self, channel=12, pro=0.2):
        super(PG_DCAM, self).__init__()

        self.gat1 = LGA(channel, 64)
        self.gat2 = LGA(64 + channel, 128)
        self.gat3 = LGA(128 + 64 + channel, 256)

        self.main_layers1 = nn.Sequential(
            nn.Linear(channel, 64),
            nn.ELU(),
            nn.Dropout(pro),
            nn.Linear(64, 128),
            nn.ELU(), #new
            nn.Dropout(pro),
            nn.Linear(128, 256),
            nn.ELU(),
            nn.Dropout(pro)
        )
        self.pe = PositionalEncoding(256, dropout=0.1)
        self.pe2 = PositionalEncoding(512, dropout=0.1)
        self.attention1 = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.attention2 = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True)
        
        
        self.templ = nn.Linear(1024, 512)
        self.main_layers2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Dropout(pro),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Dropout(pro),
            nn.Linear(128, 46)
        )

        self.fc1 = nn.Linear(59412, 2048)
        self.fc2 = nn.Linear(2048, 46)

        self.fc3 = nn.Linear(1024, 512)
        self.fc4 = nn.Linear(59412, 1024)
        self.fc5 = nn.Linear(1024, 512)
        self.fc6 = nn.Linear(4, 1)
        self.fc7 = nn.Linear(512, 1)
        self.fc8 = nn.Linear(2, 1)
        self.fc9 = nn.Linear(512, 512)

        encoder_layers = [nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=512, dropout=0.1, batch_first=True) for _ in range(46)]

        self.encoder = nn.ModuleList(encoder_layers)

        self.leakyReLU = nn.ELU()
        self.dropout = nn.Dropout(pro)

        self.weight100 = torch.nn.Parameter(torch.Tensor(1, 360, 256), requires_grad=True)
        nn.init.normal_(self.weight100)
        self.alpha = torch.nn.Parameter(torch.Tensor(1, ), requires_grad=True)
        nn.init.constant_(self.alpha, 0.5)


    def forward(self, features, edge_index, promption, hcp, task_value, target_label):
        if self.training:
            features, edge_index = features.squeeze(0), edge_index.squeeze(0)
            edge_index = edge_index.long()
            gat_x = self.leakyReLU(self.gat1(features, edge_index))
            gat_x1 = self.leakyReLU(self.gat2(torch.cat((features, gat_x), 1), edge_index))
            gat_x2 = self.leakyReLU(self.gat3(torch.cat((features, gat_x, gat_x1), 1), edge_index))
            new_gat_x = (gat_x2).view(2, -1, 256)
    
            x = (features.contiguous()).view(2, -1, 62)
            x = self.main_layers1(x)
    
            parcellation_results = torch.zeros(2, 360, 256).cuda()
            for i in range(360):
                mask = hcp == (i + 1)
                sub_x = x[:, mask, :]
                temp_parcellation1 = torch.cat(
                    (self.weight100[:, i, :].unsqueeze(0).expand(sub_x.shape[0], 1, sub_x.shape[2]), sub_x), dim=1)
                parcellation_pe = self.pe(temp_parcellation1)
                attention_out = self.attention1(parcellation_pe)
                parcellation_results[:, i, :] = attention_out[:, 0, :]

            parcellation_results_pe = self.pe(parcellation_results)
            parcellation_results1 = (self.attention2(parcellation_results_pe))
            parcellation_results2 = torch.zeros(x.shape).cuda()
            
            with torch.no_grad():
                for i in range(360):
                    idx = torch.nonzero(hcp == (i + 1)).flatten()
                    parcellation_results2[:, idx, :] = (parcellation_results1[:, i, :].unsqueeze(1)).expand(2, idx.shape[0],
                                                                                                            x.shape[2])
            global_feat = torch.max(x, 1, keepdim=True)[0]
            x = torch.cat((x, global_feat.expand(x.shape), parcellation_results2, new_gat_x), dim=2)
            x = self.dropout(self.leakyReLU(self.templ(x)))
            temp_x = self.main_layers2(x)
    
            x1 = self.leakyReLU(self.fc7(x)).squeeze()
            
            x1 = F.softmax(self.fc5(self.leakyReLU(self.fc4(x1))), dim=1)  # 1x59412->1x512
    
            promption = (torch.cat((promption[:37, :], promption[38:, :]), dim=0).unsqueeze(0)).expand(2, 46, 512)
            promption = self.leakyReLU(self.fc9(promption)) # + self.weight2
    
            new_x = torch.zeros(promption.shape).cuda()
            for kk in range(46):
                temp_x1 = torch.cat((promption[:, kk, :].unsqueeze(1), x1.unsqueeze(1)), dim=1)
                new_x[:, kk, :] = self.encoder[kk](self.pe2(temp_x1))[:, 0, :]
            x2 = F.softmax(new_x, dim=2)
            x = self.alpha * (torch.matmul(x, x2.permute(0, 2, 1).contiguous())) + (1 - self.alpha) * temp_x  # 0.25
    
            x3 = self.dropout(self.leakyReLU(self.fc1(x.transpose(1, 2).contiguous())))
            x3 = self.fc2(x3)
            x3 = x3.transpose(1, 2).contiguous()
            loss1 = nn.MSELoss()(x, task_value)
            loss2 = ContrastiveLoss_new()(x, task_value) * 1
            loss3 = nn.CrossEntropyLoss()(x3, target_label) * 0.0001
            loss = loss1 + loss2 + loss3

            return x, x3, loss, loss1, loss2, loss3
        else:
            features, edge_index = features.squeeze(0), edge_index.squeeze(0)
            edge_index = edge_index.long()
    
            gat_x = self.leakyReLU(self.gat1(features, edge_index))
            gat_x1 = self.leakyReLU(self.gat2(torch.cat((features, gat_x), 1), edge_index))
            gat_x2 = self.leakyReLU(self.gat3(torch.cat((features, gat_x, gat_x1), 1), edge_index))
    
            x = self.main_layers1(features)

            parcellation_results = torch.empty(360, 256).cuda()
            
            for i in range(360):
                mask = hcp == (i + 1)
                sub_x = x[mask, :]
                temp_parcellation1 = torch.cat((self.weight100[0, i, :].unsqueeze(0), sub_x), dim=0)
                parcellation_pe = self.pe(temp_parcellation1.unsqueeze(0))
                attention_out = self.attention1(parcellation_pe)
                parcellation_results[i, :] = attention_out[:, 0, :]
            
            parcellation_results_pe = self.pe(parcellation_results.unsqueeze(0))
            parcellation_results1 = self.attention2(parcellation_results_pe)
            parcellation_results2 = torch.empty(x.shape).cuda()
            
            with torch.no_grad():
                for i in range(360):
                    idx = torch.nonzero(hcp == (i + 1)).flatten()
                    parcellation_results2[idx, :] = parcellation_results1[:, i, :]

            global_feat = torch.max(x, 0, keepdim=True)[0]
            x = torch.cat((x, global_feat.expand(x.shape), parcellation_results2, gat_x2), dim=1)
            x = self.dropout(self.leakyReLU(self.templ(x)))
            temp_x = self.main_layers2(x)

            x1 = self.leakyReLU(self.fc7(x))
            x1 = x1.view(-1, 59412)
            
            x1 = F.softmax(self.fc5(self.leakyReLU(self.fc4(x1))), dim=1)  # 1x59412->1x512
            promption = (torch.cat((promption[:37, :], promption[38:, :]), dim=0))
            promption = self.leakyReLU(self.fc9(promption))
    
            new_x = torch.empty(promption.shape).cuda()
            for kk in range(46):
                temp_x1 = torch.cat((promption[kk, :].unsqueeze(0), x1), dim=0)
                new_x[kk, :] = self.encoder[kk](self.pe2(temp_x1.unsqueeze(0)))[:, 0, :]

            x2 = F.softmax(new_x, dim=1)
    
            x = self.alpha * (torch.matmul(x, x2.T)) + (1 - self.alpha) * temp_x
    
            x3 = self.dropout(self.leakyReLU(self.fc1(x.transpose(0, 1).contiguous())))
            x3 = self.fc2(x3)
            x3 = x3.transpose(0, 1).contiguous()
            return x.unsqueeze(0), x3.unsqueeze(0)