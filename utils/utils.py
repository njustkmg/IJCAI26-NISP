import os
import time
import random

from PIL import Image
import numpy as np

import shutil
from enum import Enum

import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import wandb
import seaborn as sns
from matplotlib import pyplot as plt
import sklearn.metrics as sk
import pickle


def save_pkl(file_name, data):
    with open(file_name, 'wb') as file:
        pickle.dump(data, file)


def plot_distribution(args, id_scores, ood_scores, file_name):
    visualization_path = f"{args.logs.visualization}/{args.logs.experiment_group}/{args.data.test_set}/{args.method}"
    os.makedirs(visualization_path, exist_ok=True)
    sns.set(style="white", palette="muted")
    palette = ['#A8BAE3', '#55AB83']
    sns_plt = sns.displot({"ID":id_scores, "OOD": ood_scores}, label="id", kind = "kde", 
                          palette=palette, fill=True, alpha=0.8, linewidth=3, legend=False)
    
    plt.legend().set_visible(False)

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(3)

    plt.savefig(os.path.join(visualization_path, f'{file_name}.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(visualization_path, f'{file_name}.png'), bbox_inches='tight')
    

def fpr_and_fdr_at_recall(y_true, y_score, recall_level=0.95, pos_label=None):
    classes = np.unique(y_true)
    if (pos_label is None and
            not (np.array_equal(classes, [0, 1]) or
                     np.array_equal(classes, [-1, 1]) or
                     np.array_equal(classes, [0]) or
                     np.array_equal(classes, [-1]) or
                     np.array_equal(classes, [1]))):
        raise ValueError("Data is not binary and pos_label is not specified")
    elif pos_label is None:
        pos_label = 1.

    y_true = (y_true == pos_label)

    # sort scores and corresponding truth values
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]

    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    # accumulate the true positives with decreasing threshold
    tps = stable_cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps # add one because of zero-based indexing
    thresholds = y_score[threshold_idxs]

    recall = tps / tps[-1]
    last_ind = tps.searchsorted(tps[-1])
    sl = slice(last_ind, None, -1)
    recall, fps, tps, thresholds = np.r_[recall[sl], 1], np.r_[fps[sl], 0], np.r_[tps[sl], 0], thresholds[sl]
    cutoff = np.argmin(np.abs(recall - recall_level))

    return fps[cutoff] / (np.sum(np.logical_not(y_true)))


def stable_cumsum(arr, rtol=1e-05, atol=1e-08):
    """Use high precision for cumsum and check that final value matches sum
    Parameters
    ----------
    arr : array-like
        To be cumulatively summed as flat
    rtol : float
        Relative tolerance, see ``np.allclose``
    atol : float
        Absolute tolerance, see ``np.allclose``
    """
    out = np.cumsum(arr, dtype=np.float64)
    expected = np.sum(arr, dtype=np.float64)
    if not np.allclose(out[-1], expected, rtol=rtol, atol=atol):
        raise RuntimeError('cumsum was found to be unstable: '
                           'its last element does not correspond to sum')
    return out


def get_measures(_pos, _neg, recall_level=0.95):
    pos = np.array(_pos[:]).reshape((-1, 1))
    neg = np.array(_neg[:]).reshape((-1, 1))
    examples = np.squeeze(np.vstack((pos, neg)))
    labels = np.zeros(len(examples), dtype=np.int32)
    labels[:len(pos)] += 1

    auroc = sk.roc_auc_score(labels, examples)
    aupr = sk.average_precision_score(labels, examples)
    fpr = fpr_and_fdr_at_recall(labels, examples, recall_level)

    return auroc, aupr, fpr


def wandb_init(args):
    save_dir = f"./{args.logs.path}/{args.logs.experiment_group}/{args.method}/"

    os.makedirs(save_dir, exist_ok=True)

    wandb.init(
        project=args.logs.project,
        group=args.logs.experiment_group,
        name=f"{args.logs.experiment_group}_{args.logs.experiment_id}",
        mode='offline',
        tags=[args.logs.experiment_group, args.method],
        dir=save_dir
    )
    wandb.config.update(vars(args))

def get_optimizer(config, params, lr):
    """Returns a flax optimizer object based on `config`."""
    if config.optim.optimizer == "Adam":
        optimizer = torch.optim.Adam(
            params,
            lr=lr,
            betas=(config.optim.beta1, 0.999),
            weight_decay=config.optim.weight_decay,
        )
    elif config.optim.optimizer == "SGD":
        optimizer = torch.optim.SGD(
            params, 
            lr=lr,
            momentum=config.optim.momentum,
            weight_decay=config.optim.weight_decay,
            nesterov=True
        )
    elif config.optim.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(
            params, 
            lr=lr,
        )
    else:
        raise NotImplementedError(
            f"Optimizer {config.optim.optimizer} not supported yet!"
        )

    return optimizer


def inv_lr_scheduler(param_lr, optimizer, iter_num, gamma=10,
                     power=0.75, init_lr=0.001,weight_decay=0.0005,
                     max_iter=10000):
    """Decay learning rate by a factor of 0.1 every lr_decay_epoch epochs."""
    gamma = 10.0
    lr = init_lr * (1 + gamma * min(1.0, iter_num / max_iter)) ** (-power)
    i = 0
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_lr[i]
        i += 1
    return lr


def select_confident_samples(logits, top):
    batch_entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
    idx = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * top)]
    return logits[idx], idx


def select_out_data_with_indices(output, unseen_mask, top):
    out_indices = torch.nonzero(unseen_mask).flatten()
    in_indices = torch.nonzero(~unseen_mask).flatten()

    out_data = output[unseen_mask]
    in_data = output[~unseen_mask]

    top_out_idx = torch.argsort(out_data, descending=False)[:int(out_data.shape[0] * top)]
    top_in_idx = torch.argsort(in_data, descending=True)[:int(in_data.shape[0] * top)]

    select_ood_indices = out_indices[top_out_idx]
    select_id_indices = in_indices[top_in_idx]

    return select_id_indices, select_ood_indices


def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

import numpy as np
import matplotlib.pyplot as plt

def plot_ood_score_distribution(ood_score, bins=50, save_path=None):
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

def avg_entropy(outputs):
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True)
    avg_logits = logits.logsumexp(dim=0) - np.log(logits.shape[0])
    min_real = torch.finfo(avg_logits.dtype).min
    avg_logits = torch.clamp(avg_logits, min=min_real)
    return -(avg_logits * torch.exp(avg_logits)).sum(dim=-1)

import numpy as np
import torch
from scipy.optimize import minimize, brentq


def compute_os_variance(os, th):
    """
    This function is borrowed from OWTTT (ICCV23): https://github.com/Yushu-Li/OWTTT
    Calculate the area of a rectangle.

    Parameters:
        os : OOD score queue.
        th : Given threshold to separate weak and strong OOD samples.

    Returns:
        float: Weighted variance at the given threshold th.
    """
    
    thresholded_os = np.zeros(os.shape)
    thresholded_os[os >= th] = 1

    # compute weights
    nb_pixels = os.size
    nb_pixels1 = np.count_nonzero(thresholded_os)
    weight1 = nb_pixels1 / nb_pixels
    weight0 = 1 - weight1

    # if one the classes is empty, eg all pixels are below or above the threshold, that threshold will not be considered
    # in the search for the best threshold
    if weight1 == 0 or weight0 == 0:
        return np.inf

    # find all pixels belonging to each class
    val_pixels1 = os[thresholded_os == 1]
    val_pixels0 = os[thresholded_os == 0]

    # compute variance of these classes
    var0 = np.var(val_pixels0) if len(val_pixels0) > 0 else 0
    var1 = np.var(val_pixels1) if len(val_pixels1) > 0 else 0

    return weight0 * var0 + weight1 * var1


# #! bmgmm+切点
from sklearn.mixture import BayesianGaussianMixture
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
import numpy as np
def compute_gmm_multi_threshold_posterior(scores,
                                          n_components=14,
                                          random_state=0,
                                          msp_dim=0,
                                          weight_threshold=1e-3):
    """
    多元 Bayesian GMM + 用所有维度的 (mean, var) 聚类组件，再在 msp_dim 上找阈值

    参数
    ----
    scores : array-like
        - 一维: shape [N]，退化为原来的 1D 情况；
        - 多维: shape [N, D]，在 D 维特征上拟合 GMM，
          其中第 msp_dim 维视为“要阈值化”的分数（例如 OOD 分数或 MSP）。
    n_components : int
        Bayesian GMM 的“最大组件数”（上限），实际有效组件数量由模型自动决定。
    random_state : int
        随机种子。
    msp_dim : int
        指定哪一维作为要阈值化的一维。
    weight_threshold : float
        判定“有效组件”的权重下限，小于该值的组件视为无效并忽略。

    返回
    ----
    th : float
        在第 msp_dim 维上的阈值。
    """

    X = np.asarray(scores)
    if X.ndim == 1:
        X = X.reshape(-1, 1)  # 兼容原来一维情况

    n_samples, n_feats = X.shape
    D = X.shape[1]
    if n_samples == 0:
        raise ValueError("scores 为空")
    
    v = float(np.var(X) + 1e-12)

    # 最大组件数不能超过样本数
    max_components = min(n_components, n_samples)

    # 1. 在多维特征上拟合 Bayesian GMM（Dirichlet Process，上限为 max_components）
    gmm = BayesianGaussianMixture(
        n_components=max_components,
        covariance_type='diag',
        weight_concentration_prior_type='dirichlet_distribution',
        weight_concentration_prior=0.5,
        mean_prior=np.array([float(X.mean())]),
        mean_precision_prior=1e-7,         # 放松均值先验
        degrees_of_freedom_prior=5.0,
        covariance_prior=np.array([v * 0.1]),  # 方差先验 = 数据方差 * 0.1
        n_init=8,
        max_iter=2000,
        tol=1e-4,
        init_params="kmeans",
        reg_covar=1e-6,
        random_state=random_state
    )
    gmm.fit(X)

    # 2. 组件级特征：用所有维度的 (mean, var) 做 KMeans 聚类（只在有效组件上）
    comp_means_all = gmm.means_           # [K_max, D]
    comp_covs_all  = gmm.covariances_     # [K_max, D, D]

    comp_means = comp_means_all[active_idx]     # [K_eff, D]
    comp_covs  = comp_covs_all[active_idx]      # [K_eff, D, D]
    K_eff = comp_means.shape[0]

    # 取各个组件在每一维上的方差（协方差矩阵对角）
    comp_vars_diag = np.stack(
        [np.diag(cov) for cov in comp_covs], axis=0
    )  # [K_eff, D]

    kmeans = KMeans(
        n_clusters=2,
        n_init="auto",
        random_state=random_state
    ).fit(comp_feats)
    labels_eff = kmeans.labels_  # [K_eff]，是有效组件上的标签

    # 3. 决定哪一簇是 ID / OOD：
    #    这里仍然假设：在 msp_dim 维度上，均值更大的簇整体更像 ID。
    comp_msp_means = comp_means[:, msp_dim]  # 只看有效组件

    # 兜底：极端情况下某一组为空，就按 MSP 均值排序硬切半
    if len(id_comps) == 0 or len(ood_comps) == 0:
        full_comp_msp_means = comp_means_all[:, msp_dim]
        sorted_idx  = np.argsort(full_comp_msp_means)
        split_point = max_components // 2
        ood_comps   = sorted_idx[:split_point]
        id_comps    = sorted_idx[split_point:]

    # 4. 对每个样本算“属于 ID 组件的后验概率”
    post = gmm.predict_proba(X)  # [N, K_max]
    p_id = post[:, id_comps].sum(axis=1)  # [N]

    # prefix sums：用来高效计算“用某个阈值二分时的期望错分数”
    cum_p_id = np.cumsum(p_id_sorted)
    cum_one_minus_p_id = np.cumsum(1.0 - p_id_sorted)
    total_one_minus_p_id = cum_one_minus_p_id[-1]

    # 在每个切分点 k（位于 msp_sorted[k] 与 msp_sorted[k+1] 之间）：
    # 左边预测 OOD，右边预测 ID
    #   左边错分 = sum_{i<=k} p_id[i]
    #   右边错分 = sum_{i>k} (1 - p_id[i])
    #   总错分 = 左 + 右
    best_k = np.argmin(mis)

    # 最优阈值取相邻两个点中间
    th = float(0.5 * (msp_sorted[best_k] + msp_sorted[best_k + 1]))
    return th

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = (False)


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
        

def load_model_weight(load_path, model, device, args):
    if os.path.isfile(load_path):
        print("=> loading checkpoint '{}'".format(load_path))
        checkpoint = torch.load(load_path, map_location=device)
        state_dict = checkpoint['state_dict']
        # Ignore fixed token vectors
        if "token_prefix" in state_dict:
            del state_dict["token_prefix"]

        if "token_suffix" in state_dict:
            del state_dict["token_suffix"]

        args.start_epoch = checkpoint['epoch']
        try:
            best_acc1 = checkpoint['best_acc1']
        except:
            best_acc1 = torch.tensor(0)
        if device != 'cpu':
            # best_acc1 may be from a checkpoint from a different GPU
            best_acc1 = best_acc1.to(device)
        try:
            model.load_state_dict(state_dict)
        except:
            model.prompt_generator.load_state_dict(state_dict, strict=False)
        print("=> loaded checkpoint '{}' (epoch {})".format(load_path, checkpoint['epoch']))
        del checkpoint
        torch.cuda.empty_cache()
    else:
        print("=> no checkpoint found at '{}'".format(load_path))


def validate(val_loader, model, criterion, args, output_mask=None):
    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1, top5],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            if args.gpu is not None:
                images = images.cuda(args.gpu, non_blocking=True)
            if torch.cuda.is_available():
                target = target.cuda(args.gpu, non_blocking=True)

            # compute output
            with torch.cuda.amp.autocast():
                output = model(images)
                if output_mask:
                    output = output[:, output_mask]
                loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)
        progress.display_summary()

    return top1.avg
