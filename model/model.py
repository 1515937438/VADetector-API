
import torch
from model.modules import *
import torch.nn.init as torch_init


def weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        torch_init.xavier_uniform_(m.weight)
        # m.bias.data.fill_(0.1)


class XModel(nn.Module):
    def __init__(self, cfg):
        super(XModel, self).__init__()
        self.t = cfg.t_step
        self.self_attention = XEncoder(
            d_model=cfg.feat_dim,
            hid_dim=cfg.hid_dim,
            out_dim=cfg.out_dim,
            n_heads=cfg.head_num,
            win_size=cfg.win_size,
            dropout=cfg.dropout,
            gamma=cfg.gamma,
            bias=cfg.bias,
            norm=cfg.norm
        )
        self.classifier = nn.Conv1d(cfg.out_dim, 1, self.t, padding=0)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / cfg.temp))
        self.apply(weight_init)
        self.evi_scale = nn.Parameter(torch.zeros([]))

    def forward(self, x, seq_len, t_feat=None):
        x_e, x_v = self.self_attention(x, seq_len)   

        logits_raw = F.pad(x_e, (self.t - 1, 0))
        logits_raw = self.classifier(logits_raw)        
        logits_raw = logits_raw.permute(0, 2, 1)        


        if t_feat is not None:

            v = x_v.permute(0, 2, 1)              
            v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)

            bg = t_feat[:, 0, :]                      
            fg = t_feat[:, 1, :]                       
            bg = bg / (bg.norm(dim=-1, keepdim=True) + 1e-6)
            fg = fg / (fg.norm(dim=-1, keepdim=True) + 1e-6)

            cos_bg = (v * bg.unsqueeze(1)).sum(dim=-1, keepdim=True) 
            cos_fg = (v * fg.unsqueeze(1)).sum(dim=-1, keepdim=True)

            evi = cos_fg - cos_bg                                   
            logits_raw = logits_raw + self.evi_scale * evi

        logits = torch.sigmoid(logits_raw)
        return logits, x_v
