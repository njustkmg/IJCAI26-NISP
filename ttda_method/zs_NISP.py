import torch
import torch.nn.parallel
import torch.nn.functional as F
import torch.nn as nn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import numpy as np
from collections import deque
import math


from .zs_clip import ZeroShotCLIP
from clip.classifier import Div_FC
from utils.utils import *

#! NISP
class zs_NISP(ZeroShotCLIP):
    def __init__(self, args, **kwargs):
        super(zs_NISP, self).__init__(args, **kwargs)

        if self.args.model.arch == "ViT-L/14":
            feat_dim = 768
        elif self.args.model.arch == "ViT-B/16":
            feat_dim = 512
        else:
            feat_dim = 1024
        self.criterion = nn.CrossEntropyLoss() 
        self.os_detector_queue = []
        self.loss_history = {'ood':[],'id':[]}

        queue_length = self.args.inference.ttda_queue_length
        self.queues = {
            'ood_detector_out_queue': deque(maxlen=queue_length),
            'unseen_mask_queue': deque(maxlen=queue_length),
            'target_queue': deque(maxlen=queue_length),
            'clip_output_queue': deque(maxlen=queue_length)
        }
        self.ttda_queue = []

    def compute_consistency_scores(self, id_detector_out, fractions=None):
        """
        计算每个样本在多个 top-percent（0.1..0.8）下的多视图一致性（Jaccard 平均），
        并返回每个样本的最小一致性作为 OOD 分数。

        参数：
            id_detector_out (Tensor): [bs, num_views, num_classes]，每个视图的 logits（或分数）。
            fractions (list or None): 要使用的 top-percent 列表（值在 (0,1]），
                                    若为 None 则使用 [0.1,0.2,...,0.8]。

        返回：
            ood_scores (Tensor): [bs]，每个样本的 OOD 分数（8 个一致性分数中的最大值）。
            all_scores (Tensor): [bs, len(fractions)]，每个样本在每个 fraction 下的一致性分数。
        """
        if fractions is None:
            fractions = [0.01 * i for i in range(5, 55, 5)]  # 0.1 .. 0.8



        assert isinstance(fractions, (list, tuple)), "fractions must be list/tuple"
        bs, num_views, num_classes = id_detector_out.shape
        device = id_detector_out.device

        # 如果视图数小于 2，无法计算视图对，直接返回零分数
        if num_views < 2:
            all_scores = torch.zeros(bs, len(fractions), device=device)
            ood_scores = all_scores.min(dim=1).values
            return ood_scores, all_scores

        # 先对类别维度进行 argsort（降序），以便取任意 top-k
        # sorted_idxs: [bs, num_views, num_classes]
        sorted_idxs = id_detector_out.argsort(dim=-1, descending=True)

        all_scores = torch.zeros(bs, len(fractions), device=device, dtype=torch.float32)

        for idx_f, frac in enumerate(fractions):
            # 计算对应的 k（至少 1）
            k = max(1, int(math.ceil(frac * num_classes)))

            # topk indices: [bs, num_views, k]
            topk_idxs = sorted_idxs[:, :, :k]  # long tensor

            # 平均 Jaccard（除以视图对数）
            scores_k = pair_sum / float(num_pairs)  # [bs]
            all_scores[:, idx_f] = scores_k

        # 对 8 个 fraction 取最小值作为 OOD 分数（最小一致性 => 更像 OOD）
        ood_scores = all_scores.max(dim=1).values  # [bs]

        return ood_scores


    def get_unseen_mask(self, clip_output, image, image_feature_raw, step, target):
        # print(clip_output.shape)
        # exit()
        unseen_mask0 = super().get_unseen_mask(clip_output, image, image_feature_raw, step, target) 
        unseen_labels = torch.where((target > 999), 1, 0) #ood_tag
        # print(unseen_labels[:10])
        correct1 = (unseen_mask0 == unseen_labels)    # shape [bs]
        clean_idx = correct1.nonzero(as_tuple=True)[0] # clean_tag 的索引
        noisy_idx = (~correct1).nonzero(as_tuple=True)[0]
        
        self.model.eval()
        self.id_net.train()

        with torch.enable_grad():   
            if self.args.inference.batch_size == 1:
                ood_detector_out = self.ood_net(image_feature_raw)
                self.ttda_queue.extend(ood_detector_out)
                self.queues['ood_detector_out_queue'].append(ood_detector_out)
                self.queues['unseen_mask_queue'].append(unseen_mask)
                self.queues['target_queue'].append(target)
                self.queues['clip_output_queue'].append(clip_output)
                if step != 0 and step % self.args.inference.ttda_queue_length == 0:                    
                    batch_ood_detector_out = torch.stack(list(self.queues['ood_detector_out_queue']), dim=0).squeeze(1)
                    batch_unseen_mask = torch.stack(list(self.queues['unseen_mask_queue']), dim=0).squeeze(1)
                    batch_target = torch.stack(list(self.queues['target_queue']), dim=0).squeeze(1)
                    batch_clip = torch.stack(list(self.queues['clip_output_queue']), dim=0).squeeze(1)
                    
                    self.update_detector(batch_ood_detector_out, batch_unseen_mask, batch_target, step, batch_clip)
            else:
                # 1) 正常跑一遍 id_net 得到输出
                id_detector_out = self.id_net(image_feature_raw)  # [bs, num_views, num_classes]
                if step < self.args.update_batch:
                    self.update_LC(step, id_detector_out, unseen_mask0, target, clip_output)

        if self.args.inference.batch_size == 1:
            ttda_queue_length = self.args.inference.ttda_queue_length
        else:
            ttda_queue_length = self.args.inference.batch_size

        if step * self.args.inference.batch_size > self.args.inference.using_ttda_step * ttda_queue_length:

            conf = self.compute_consistency_scores(id_detector_out) #, topk=int(self.args.class_num*self.args.topk))
            oodscore = -conf
            self.os_detector_queue.extend(oodscore.detach().cpu().tolist())
            self.os_detector_queue = self.os_detector_queue[-self.args.inference.queue_length:]
            if self.args.inference.threshold_type == 'adaptive':
                ood_score0 = oodscore.cpu()
                best_threshold2 = compute_gmm_multi_threshold_posterior(ood_score0,n_components=self.args.N_C2)
                best_threshold = best_threshold2
            else:
                best_threshold = oodscore.mean() 

            unseen_mask = (oodscore > best_threshold)
            
            # clean 子集上的准确率

            return unseen_mask, conf
        
        return unseen_mask0 #用于计算error
    
    def update_LC(self, step, id_detector_out, unseen_mask, target, clip_output=None, consistency_margin=1):
        """
        id_detector_out: [bs, num_views, num_heads, class_num]
        unseen_mask: BoolTensor [bs]
        clip_output: logits from CLIP, [bs, class_num]
        """
         # NOTE that we don't use ID/OOD samples' target here, we just use Gaussian noise samples' target
#         # Artificially added Gaussian noise samples: target = -1000, we can obtain the target of these samples
        unseen_mask[target == -1000] = True

        bs, num_views, class_num = id_detector_out.shape

        # [num_views, bs, num_heads, class_num]
        out = id_detector_out.permute(1, 0, 2)

        logit = F.softmax(clip_output, dim=1)
        unseen_mask = unseen_mask.bool()
        select_ood_indices = torch.where(unseen_mask)[0]
        select_id_indices = torch.where(~unseen_mask)[0]

        # ID 一致性 loss
        loss_id_cons = 0.
        for i in range(num_views):
            for j in range(i + 1, num_views):
                loss_id_cons += F.mse_loss(out[i][select_id_indices],
                                        out[j][select_id_indices]) #(N,D)->(1,)
        loss_id_cons *= (2.0 / (num_views * (num_views - 1)))
        
        # OOD 差异性 loss (hinge 推远)
        loss_ood_cons = 0.

        print(f"[LOSS] ID_Cons={loss_id_cons:.4f}, OOD_Cons={loss_ood_cons:.4f}")

        loss =  self.args.w_id * loss_id_cons + self.args.w_ood * loss_ood_cons

        self.id_optimizer.zero_grad()
        loss.backward()
        self.id_optimizer.step()