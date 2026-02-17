
import time
from utils.utils import fixed_smooth, slide_smooth
from utils.test import *
import torch 
import numpy as np
from utils.test import cal_false_alarm

def infer_video(model, features, cfg, seq_len=None):
    """
    对单个视频特征进行推理。
    """
    model.eval()
    with torch.no_grad():
        v_input = torch.from_numpy(features).float().unsqueeze(0).cuda()
        if seq_len is None:
            seq_len = torch.tensor([features.shape[0]]).cuda()
        
        logits, _ = model(v_input, seq_len)
        logits = torch.mean(logits, 0).squeeze(-1)  # (T,)
        
        if cfg.smooth == 'fixed':
            logits = fixed_smooth(logits, cfg.kappa)
        elif cfg.smooth == 'slide':
            logits = slide_smooth(logits, cfg.kappa)
        
        logits = logits[:features.shape[0]]
    
    return logits.cpu().numpy()
    
def infer_func(model, dataloader, gt, logger, cfg):
    st = time.time()
    with torch.no_grad():
        model.eval()
        pred = torch.zeros(0).cuda()
        normal_preds = torch.zeros(0).cuda()
        normal_labels = torch.zeros(0).cuda()
        gt_tmp = torch.tensor(gt.copy(), dtype=torch.float32).cuda()

        for i, (v_input, name) in enumerate(dataloader):
            v_input = v_input.float().cuda(non_blocking=True)
            seq_len = torch.sum(torch.max(torch.abs(v_input), dim=2)[0] > 0, 1)
            logits, _ = model(v_input, seq_len)
            logits = torch.mean(logits, 0)
            logits = logits.squeeze(dim=-1)

            seq = len(logits)
            if cfg.smooth == 'fixed':
                logits = fixed_smooth(logits, cfg.kappa)
            elif cfg.smooth == 'slide':
                logits = slide_smooth(logits, cfg.kappa)
            else:
                pass
            logits = logits[:seq]

            pred = torch.cat((pred, logits))
            labels = gt_tmp[: seq_len[0]*16]
            if torch.sum(labels) == 0:
                normal_labels = torch.cat((normal_labels, labels))
                normal_preds = torch.cat((normal_preds, logits))
            gt_tmp = gt_tmp[seq_len[0]*16:]

        pred = list(pred.cpu().detach().numpy())
        far = cal_false_alarm(normal_labels, normal_preds)
        fpr, tpr, _ = roc_curve(list(gt), np.repeat(pred, 16))
        roc_auc = auc(fpr, tpr)
        pre, rec, _ = precision_recall_curve(list(gt), np.repeat(pred, 16))
        pr_auc = auc(rec, pre)

    time_elapsed = time.time() - st
    logger.info('offline AUC:{:.4f} AP:{:.4f} FAR:{:.4f} | Complete in {:.0f}m {:.0f}s\n'.format(
        roc_auc, pr_auc, far, time_elapsed // 60, time_elapsed % 60))
