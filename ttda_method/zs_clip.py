import torch
import torch.nn.parallel
import torch.nn.functional as F
import torch.nn as nn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torch.backends.cudnn as cudnn
import numpy as np
from copy import deepcopy

from utils.utils import *
from clip.get_model import get_model
from data.dataset_class_names import get_classnames


class ZeroShotCLIP:
    def __init__(self, args):
        self.args = args
        self.model = get_model(self.args)
        self.model_state = None
            
        for param in self.model.parameters():  # initially turn off requires_grad for all
            param.requires_grad = False

        print("=> Model created: visual backbone {}".format(self.args.model.arch))
        
        if not torch.cuda.is_available():
            print('using CPU, this will be slow')
        else:
            assert self.args.gpu is not None
            torch.cuda.set_device(args.gpu)
            self.model = self.model.cuda(args.gpu)

        print('=> Using native Torch AMP. Training in mixed precision.')

        cudnn.benchmark = True

        classnames = get_classnames(self.args.data.test_set)
        print(f'=> loaded {self.args.data.test_set} classname')

        # self.model.reset_classnames(classnames, self.args.model.arch)

        self.os_training_queue = []
        self.os_inference_queue = []

    def setup(self, images, target):
        self.model.eval()

    import numpy as np
    import matplotlib.pyplot as plt

    def plot_ood_score_distribution(self,ood_score, bins=50, save_path=None):
        """
        绘制 ood_score 分布的直方图。

        参数：
            ood_score (torch.Tensor): 形状 [N] 的 OOD 分数张量。
            bins (int): 直方图的箱数，默认 50。
            save_path (str or None): 如果不为 None，则保存为对应路径的图片。
        """
        # 1. 把 PyTorch Tensor 转成 NumPy 数组
        scores_np = ood_score.detach().cpu().numpy()

        # 2. 绘制直方图
        plt.figure(figsize=(6, 4))
        plt.hist(scores_np, bins=bins, density=True, alpha=0.7, color='skyblue', edgecolor='gray')
        plt.title("OOD Score Distribution")
        plt.xlabel("OOD Score")
        plt.ylabel("Density")
        plt.grid(True, linestyle='--', alpha=0.5)

        # 3. 如果用户指定了保存路径，则保存
        if save_path is not None:
            plt.tight_layout()
            plt.savefig(save_path, dpi=200)
        plt.show()


    @torch.no_grad()
    def get_unseen_mask(self, clip_output, image, image_feature_raw, step, target):
        assert clip_output.dim() == 2
        logits = F.softmax(clip_output, dim=1)
        ood_score, index = logits.max(1) # [bs] 
        # print(index[:10])
        # print(ood_score[:10])
        ood_score = 1 - ood_score
        self.os_inference_queue.extend(ood_score.detach().cpu().tolist())
        self.os_inference_queue = self.os_inference_queue[-self.args.inference.queue_length:]
        
        if self.args.inference.threshold_type == 'adaptive':
            if self.args.method == "ZS-NTTA":
                threshold_range = np.arange(0, 1, 0.01)
                criterias = [compute_os_variance(np.array(self.os_inference_queue), th) for th in threshold_range]
                best_threshold1 = threshold_range[np.argmin(criterias)]
                best_threshold = best_threshold1 
            elif self.args.method == "zs_NISP":

                ood_score0 = ood_score.cpu()
                best_threshold2 = compute_gmm_multi_threshold_posterior(ood_score0,n_components=self.args.N_C1)
                best_threshold = best_threshold2

            else:
                if self.args.describe == 'OS':
                    threshold_range = np.arange(0, 1, 0.01)
                    criterias = [compute_os_variance(np.array(self.os_inference_queue), th) for th in threshold_range]
                    best_threshold1 = threshold_range[np.argmin(criterias)]
                    best_threshold = best_threshold1 
                else:
                    ood_score0 = ood_score.cpu()
                    best_threshold2 = compute_gmm_multi_threshold_posterior(ood_score0,n_components=self.args.N_C1)
                    best_threshold = best_threshold2
                    # best_threshold = ood_score0.mean()
                
        else:
            best_threshold = self.args.inference.fixed_threshold

        unseen_mask = (ood_score > best_threshold)

        return unseen_mask

    @torch.no_grad()
    def get_output(self, image):
        output, image_feature_raw = self.model(image)
        
        return output, image_feature_raw