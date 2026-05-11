import os
import sys
import torch
import torch.nn as nn
import random
import torchvision
import numpy as np
from PIL import Image
import torch.utils.data
from torchvision import datasets
from torchvision.transforms import ToPILImage
import pickle

from clip import load, tokenize
from clip.custom_clip import DOWNLOAD_ROOT, TextEncoder

from .bird200 import Cub2011
from .food101 import Food101
from .car196 import StanfordCars
from .pet37 import OxfordIIITPet
from .imagenet10 import ImageNet10
from .imagenet20 import ImageNet20


from .imagenet_prompts import imagenet_templates
from .dataset_class_names import get_classnames


ID_to_DIRNAME={
    'I': 'imagenet',
    'I10': 'ImageNet10/val',
    'I20': 'ImageNet20/val',
    'A': 'imagenet-adversarial/imagenet-a',
    'K': 'imagenet-sketch/sketch',
    'R': 'imagenet-rendition/imagenet-r',
    'V': 'imagenetv2-matched-frequency-format-val',
    
    # noisy datasets below
    'SVHN': "ImageNet_OOD_dataset/svhn",
    'LSUN': 'ImageNet_OOD_dataset/LSUN',
    'Texture': 'ImageNet_OOD_dataset/dtd/images',
    'Places': 'ImageNet_OOD_dataset/Places',
    'iNaturalist': 'ImageNet_OOD_dataset/iNaturalist',
    'SUN': 'ImageNet_OOD_dataset/SUN',
    'ninco': 'ImageNet_OOD_dataset/ninco',
    'ssb_hard': 'ImageNet_OOD_dataset/ssb_hard',
}


class CIFAR10(datasets.CIFAR10):
    def __init__(self, *args, is_carry_index=False, **kwargs):
        self.is_carry_index = is_carry_index
        super().__init__(*args, **kwargs)
        return
    
    def __getitem__(self, index: int):
        image, target = super().__getitem__(index)
        if self.is_carry_index:
            if type(image) == list:
                image.append(index)
            else:
                image = [image, index]
        return image, target


class CIFAR100(datasets.CIFAR100):
    def __init__(self, *args, is_carry_index=False, **kwargs):
        self.is_carry_index = is_carry_index
        super().__init__(*args, **kwargs)
        return
    
    def __getitem__(self, index: int):
        image, target = super().__getitem__(index)
        if self.is_carry_index:
            if type(image) == list:
                image.append(index)
            else:
                image = [image, index]
        return image, target


class NoiseDataset(torch.utils.data.Dataset):
    def __init__(self, transform, data_size, fixed_target=-1000, ratio=1, is_carry_index=False, noise_type='gaussian'):
        self.noise_type = noise_type
        self.number = int(data_size * ratio) # 50000
        self.fixed_target = fixed_target
        self.transform = transform
        self.is_carry_index = is_carry_index
        self.to_pil = ToPILImage()

    def __getitem__(self, index:int):
        if self.noise_type == 'gaussian':
            image = torch.randn(3, 224, 224)
        elif self.noise_type  == 'uniform':
            image = torch.rand(3, 224, 224)
        elif self.noise_type == 'salt_and_pepper':
            image = self._salt_and_pepper_noise(torch.zeros(3, 224, 224))
        elif self.noise_type == 'poisson':
            image = self._poisson_noise(torch.ones(3, 224, 224))
        else:
            raise NotImplementedError
        target = self.fixed_target
        if self.transform is not None:
            image = (image - image.min()) / (image.max() - image.min()) * 255
            image = image.byte()
            image = self.to_pil(image)
            image = self.transform(image)
        if self.is_carry_index:
            if type(image) == list:
                    image.append(index)
            else:
                image = [image, index]

        return image, target

    def _salt_and_pepper_noise(self, image):
        prob = 0.05
        rnd = torch.rand(image.shape)
        salt = (rnd < prob/2).float()
        pepper = ((rnd >= prob/2) & (rnd < prob)).float()
        image = image * ((~salt.bool()) & (~pepper.bool())).float() + salt * 255
        return image
    
    def _poisson_noise(self, image):
        # Scale the image by the noise parameter
        noise_param = 1.0
        scaled_image = image * noise_param
        # Generate Poisson noise
        noisy_image = torch.poisson(scaled_image)
        # Normalize back to the original range
        noisy_image = noisy_image / noise_param
        return noisy_image
    
    def __len__(self):
        return self.number


class FixedOODTargetDataset(torch.utils.data.Dataset):
    """A dataset wrapper that sets a fixed target value for all samples."""
    def __init__(self, dataset, fixed_target):
        self.dataset = dataset
        self.fixed_target = fixed_target

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, _ = self.dataset[idx]  # Ignore original target
        return data, self.fixed_target  # Return data with fixed target


class ResampleDataset(torch.utils.data.Dataset):
    """Resample dataset at specified indices."""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def get_resampled_indices(dataset, size):
    n = len(dataset)
    if size <= n:
        indices = torch.randperm(n)[:size].tolist()
    else:
        repeat_indices = (size // n) * list(range(n))
        remainder_indices = torch.randperm(n)[:size % n].tolist()
        indices = repeat_indices + remainder_indices
    return indices

import os
import csv
import torchvision.datasets as datasets

def save_imagefolder_mapping_to_csv(dataset, dataset_name, output_root_dir):
    """
    辅助函数：检查数据集是否为 ImageFolder，并将其 (纯文件名, 类别索引) 映射保存为 CSV。
    """
    # 检查数据集是否具有 'samples' 或 'imgs' 属性 (ImageFolder 的特征)
    samples_attr = None
    if hasattr(dataset, 'samples'):
        samples_attr = dataset.samples
    elif hasattr(dataset, 'imgs'):
        samples_attr = dataset.imgs
        
    if samples_attr is None:
        # 如果不是 ImageFolder 结构，跳过
        return

    # 定义 CSV 输出路径
    csv_output_dir = os.path.join('', "dataset_mappings_csv_filename_only")
    os.makedirs(csv_output_dir, exist_ok=True)
    csv_filename = os.path.join(csv_output_dir, f"{dataset_name}_filename_mapping.csv")
    
    print(f"[Processing] Generating filename-only CSV for '{dataset_name}' -> {csv_filename} ...")
    print("⚠️ Warning: Ensure filenames are unique across all class folders, otherwise this CSV will be ambiguous later.")
    
    try:
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            # 写入表头：修改为 filename
            writer.writerow(['filename', 'class_index']) 
            
            # 遍历 samples，它是一个 list of (full_path, index) tuples
            for full_path, label_idx in samples_attr:
                # 【核心修改点】使用 os.path.basename 只提取文件名
                # 例如: 将 /data/imagenet/val/n01440764/ILSVRC2012_val_00000293.JPEG
                # 转换为 ILSVRC2012_val_00000293.JPEG
                filename_only = os.path.basename(full_path)
                writer.writerow([filename_only, label_idx])
                
        print("[Done] CSV generation complete.")
        
        # (可选) 保持生成 synset 映射不变，这仍然很有用
        if hasattr(dataset, 'class_to_idx'):
            synset_filename = os.path.join(csv_output_dir, f"{dataset_name}_synset_mapping.csv")
            with open(synset_filename, mode='w', newline='', encoding='utf-8') as file:
                 writer = csv.writer(file)
                 writer.writerow(['folder_name_synset', 'class_index'])
                 for class_name, idx in dataset.class_to_idx.items():
                     writer.writerow([class_name, idx])
            # print(f"[Done] Synset mapping generated at {synset_filename}")

    except Exception as e:
        print(f"[Error] Failed to generate CSV for {dataset_name}: {e}")

def load_id_dataset(set_id, args, transform, corrupt_transform):        
    # NOTE: Since the dataset size of bird200, car196 and pet37 are limited, we use both the training and the test dataset.
    dataset_loaders = {
        'CIFAR-10': lambda: datasets.CIFAR10(root=args.data.path, transform=transform, download=True, train=False),
        'CIFAR-100': lambda: datasets.CIFAR100(root=args.data.path, transform=transform, download=True, train=False),
        'bird200': lambda: Cub2011(root=args.data.path, transform=transform),
        'car196': lambda: StanfordCars(root=args.data.path, download=False, transform=transform),
        'food101': lambda: Food101(root=args.data.path, split="test", download=True, transform=transform),
        'pet37': lambda: OxfordIIITPet(root=args.data.path, splits=["test"], download=True, transform=transform),
    }

    if set_id in ['I', 'A', 'K', 'R', 'V']:
        id_testdir = os.path.join(args.data.path, ID_to_DIRNAME[set_id])
        if set_id == 'I':
            id_testdir = os.path.join(id_testdir, 'val')
        return datasets.ImageFolder(id_testdir, transform=transform)

    if set_id in dataset_loaders:
        return dataset_loaders[set_id]()
    
    raise ValueError(f"No dataset loader defined for set_id: {set_id}")
    

#!batch_prop
# from collections import defaultdict
# import random

# def build_test_data(args, transform, corrupt_transform, ttda=False):
#     try:
#         id_teset = load_id_dataset(args.data.test_set, args, transform, corrupt_transform)
#     except ValueError as e:
#         print(e)

#     # ✨ 从每个类中抽取 10 张样本组成 id_test
#     class_to_indices = defaultdict(list)
#     for idx in range(len(id_teset)):
#         _, label = id_teset[idx]
#         class_to_indices[label].append(idx)

#     num = 20
#     sampled_indices = []
#     for label, indices in class_to_indices.items():
#         if len(indices) > num:
#             sampled_indices.extend(random.sample(indices, num))
#         else:
#             sampled_indices.extend(indices)  # 若不足10张则全选

#     from torch.utils.data import Subset
#     id_test_subset = Subset(id_teset, sampled_indices)

#     print(f"Original ID dataset size: {len(id_teset)}")
#     print(f"Sampled ID test size (10 per class): {len(id_test_subset)}")

#     # 继续处理 OOD 数据集
#     if args.data.OOD_set == 'None':
#         teset = id_test_subset
#     else:
#         if args.data.OOD_set =='SVHN':
#             ood_raw_teset = datasets.SVHN(root=os.path.join(args.data.path, "svhn"), split="test", 
#                                        download=True, transform=transform)
#         elif args.data.OOD_set =='CIFAR-100':
#             ood_raw_teset = load_id_dataset('CIFAR-100', args, transform, corrupt_transform)
#         elif args.data.OOD_set in ['LSUN', 'Texture', 'Places', 'iNaturalist', 'SUN', 'ssb_hard', 'ninco']: 
#             ood_testdir = os.path.join(args.data.path, ID_to_DIRNAME[args.data.OOD_set])
#             ood_raw_teset = datasets.ImageFolder(ood_testdir, transform=transform)

#         else:
#             raise ValueError(f"Noise dataset {args.data.OOD_set} not recognized.")

#         ood_teset = FixedOODTargetDataset(dataset=ood_raw_teset, fixed_target=args.class_num)
#         print(len(ood_teset))

#         noisy_idx_dir = f'data/noisy_data_idx/{args.data.OOD_ratio}'
#         os.makedirs(noisy_idx_dir, exist_ok=True)
#         noisy_idx_dir_pkl = f'{noisy_idx_dir}/{args.data.test_set}_{args.data.OOD_set}.pkl'
#         if os.path.exists(noisy_idx_dir_pkl):
#             with open(noisy_idx_dir_pkl, "rb") as f:
#                 resampled_indices = pickle.load(f)
#         else:
#             assert args.method == 'ZS-CLIP'
#             resampled_indices = get_resampled_indices(ood_teset, int(len(id_teset) * args.data.OOD_ratio))
#             with open(noisy_idx_dir_pkl, 'wb') as f:
#                 pickle.dump(resampled_indices, f)

#         # teset = InterleavePadTailDataset(id_test_subset, ood_teset, batch_size_per_type=128)
#         teset = torch.utils.data.ConcatDataset([id_test_subset, ood_teset])
#         # print(len(teset))
#         # exit()
#     return teset


#!ori
def build_test_data(args, transform, corrupt_transform, ttda=False):
    # load ID dataset below
    try:
        id_teset = load_id_dataset(args.data.test_set, args, transform, corrupt_transform)
        # id_teset.visualize_random_samples_per_class(samples_per_class=1, seed=42)

    except ValueError as e:
        print(e)
    
    id_size = len(id_teset)
    print(id_size)
    # load noisy dataset below
    if args.data.OOD_set == 'None': # clean data stream
        teset = id_teset
    else: # noisy data stream
        # if args.data.OOD_set =='SVHN':
        #     root=os.path.join(args.data.path, "ImageNet_OOD_dataset/svhn")
        #     ood_raw_teset = datasets.SVHN(root=root, split="test", 
        #                                download=False, transform=transform)
        if args.data.OOD_set in ['CIFAR-100', 'I20', 'I10']:
            ood_raw_teset = load_id_dataset(args.data.OOD_set, args, transform, corrupt_transform)
        elif args.data.OOD_set in ['SVHN', 'LSUN', 'Texture', 'Places', 'iNaturalist', 'SUN', 'ssb_hard', 'ninco']: 
            ood_testdir = os.path.join(args.data.path, ID_to_DIRNAME[args.data.OOD_set])
            ood_raw_teset = datasets.ImageFolder(ood_testdir, transform=transform)

        else:
            raise ValueError(f"Noise dataset {args.data.OOD_set} not recognized.")

        ood_teset = FixedOODTargetDataset(dataset=ood_raw_teset, fixed_target=args.class_num)
        print(len(ood_teset))
        # noisy_idx_dir = f'data/noisy_data_idx/{args.data.OOD_ratio}'
        # os.makedirs(noisy_idx_dir, exist_ok=True)
        # noisy_idx_dir_pkl = f'{noisy_idx_dir}/{args.data.test_set}_{args.data.OOD_set}.pkl'
        # if os.path.exists(noisy_idx_dir_pkl):
        #     with open(noisy_idx_dir_pkl, "rb") as f:
        #         resampled_indices = pickle.load(f)
        # else:
            # assert args.method == 'ZS-CLIP' # only support ZS-CLIP to create noisy_idx_dir_pkl to ensure consistency
            # resampled_indices = get_resampled_indices(ood_teset, int(id_size * args.data.OOD_ratio))
            # with open(noisy_idx_dir_pkl, 'wb') as f:
            #     pickle.dump(resampled_indices, f)
        # ood_teset = ResampleDataset(ood_teset, resampled_indices)
        print(len(ood_teset))

        if args.method in ['ZS-NTTA',"zs_NISP"]:
            # 0.125 -> 8, 0.25 -> 4, 0.5 -> 2, 1.0 -> 1
            noise_size = (len(id_teset) + len(ood_teset)) * args.inference.gaussian_rate
            # if args.inference.gaussian_rate != 0.125:
            #     assert args.logs.experiment_group == "ablation_gaussian_rate"
            combined_teset = torch.utils.data.ConcatDataset([id_teset, ood_teset])
            noise_data = NoiseDataset(transform=transform, data_size=noise_size, fixed_target=-1000, is_carry_index=False, noise_type=args.inference.inject_noise_type)
            teset = torch.utils.data.ConcatDataset([combined_teset, noise_data])
            
        else:
            # teset = InterleavePadTailDataset(id_teset, ood_teset, batch_size_per_type=128)
            teset = torch.utils.data.ConcatDataset([id_teset, ood_teset])
        
    return teset

