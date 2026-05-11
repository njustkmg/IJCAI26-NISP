import os
import pathlib
from typing import Callable, Optional, Any, Tuple, List
import random
import math
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from torchvision.datasets.utils import download_and_extract_archive, download_url, verify_str_arg
from torchvision.datasets.vision import VisionDataset


class StanfordCars(VisionDataset):
    """
    Stanford Cars dataset loader that reads images from a directory structure:

        root/
            train/
                <class_name_1>/
                    img1.jpg
                    img2.jpg
                <class_name_2>/
                    ...
            test/
                <class_name_1>/
                <class_name_2>/
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        use_mat: bool = False,  # 保留一个开关：若你以后想回退到 mat 文件可以打开
    ) -> None:

        super().__init__(root, transform=transform, target_transform=target_transform)
        root = os.path.expanduser(root)
        self._base_folder = pathlib.Path(root) / "car196"
        # print(self._base_folder)
        self._train_dir = self._base_folder / "train"
        self._test_dir = self._base_folder / "test"
        self._use_mat = use_mat

        if download:
            self.download()

        # If user still wants to use the original MAT devkit, fall back to previous behavior
        if self._use_mat:
            # keep old mat-based behavior (you can re-enable if needed)
            try:
                import scipy.io as sio
            except ImportError:
                raise RuntimeError("Scipy is required for MAT-based loading: pip install scipy")

            devkit = self._base_folder / "devkit"
            train_annotations_mat_path = devkit / "cars_train_annos.mat"
            test_annotations_mat_path = self._base_folder / "cars_test_annos_withlabels.mat"

            if not self._check_exists():
                raise RuntimeError("MAT devkit not found. Set use_mat=False to read from train/test folders.")

            # load via mat (same logic as before but safer conversions could be applied)
            train_ann = sio.loadmat(train_annotations_mat_path, squeeze_me=True)["annotations"]
            test_ann = sio.loadmat(test_annotations_mat_path, squeeze_me=True)["annotations"]

            # helper to normalize different element formats
            def get_field(a, key):
                if isinstance(a, dict):
                    return a[key]
                if hasattr(a, key):
                    return getattr(a, key)
                # assume tuple with known ordering
                field_order = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "class", "fname"]
                idx = field_order.index(key)
                return a[idx]

            def normalize_ann_list(ann):
                if isinstance(ann, (list, tuple)):
                    return list(ann)
                return list(ann.tolist())

            train_list = normalize_ann_list(train_ann)
            test_list = normalize_ann_list(test_ann)

            samples: List[Tuple[str, int]] = []
            for a in train_list:
                fname = str(get_field(a, "fname"))
                cls0 = int(get_field(a, "class")) - 1
                samples.append((str(self._base_folder / "car_ims" / fname), cls0))
            for a in test_list:
                fname = str(get_field(a, "fname"))
                cls0 = int(get_field(a, "class")) - 1
                samples.append((str(self._base_folder / "car_ims" / fname), cls0))

            # classes from devkit
            raw_names = sio.loadmat(str(devkit / "cars_meta.mat"), squeeze_me=True)["class_names"]
            try:
                classes = [str(x) for x in raw_names.tolist()]
            except Exception:
                classes = [str(x) for x in raw_names]

            self._samples = samples
            self.classes = classes
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            self.class_names_str = self.classes
            return

        # ====== New folder-based loading (no .mat) ======
        if not self._check_exists():
            raise RuntimeError("Dataset folders not found. Expected 'train' and 'test' subfolders under root.")

        # scan train & test directories, collect class names (subfolder names)
        def scan_classes_and_files(base_dir: pathlib.Path):
            classes = []
            samples = []
            if not base_dir.exists():
                return classes, samples
            # only immediate subdirectories are class names
            for child in sorted(base_dir.iterdir()):
                if child.is_dir():
                    cls_name = child.name
                    classes.append(cls_name)
                    # gather image files in this subdir
                    # consider common image extensions
                    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                        for p in child.glob(ext):
                            samples.append((str(p), cls_name))
            return classes, samples

        train_classes, train_samples = scan_classes_and_files(self._train_dir)
        test_classes, test_samples = scan_classes_and_files(self._test_dir)

        # unify class names from train+test (sorted for deterministic order)
        all_class_names = sorted(set(train_classes) | set(test_classes))
        if len(all_class_names) == 0:
            raise RuntimeError(f"No class subfolders found under {self._train_dir} or {self._test_dir}")

        # create mapping
        self.classes = list(all_class_names)
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.class_names_str = self.classes

        # convert samples list to (img_path, class_idx)
        combined_samples: List[Tuple[str, int]] = []
        for img_path, cls_name in train_samples + test_samples:
            if cls_name not in self.class_to_idx:
                # should not happen, but skip if it does
                continue
            combined_samples.append((img_path, self.class_to_idx[cls_name]))

        # optional: sort samples by path for determinism
        combined_samples.sort(key=lambda x: x[0])

        self._samples = combined_samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        """Returns pil_image and class_id for given index"""
        image_path, target = self._samples[idx]
        try:
            pil_image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            # 如果找不到文件，则给文件名部分补一个 0，再试一次
            dirpath, filename = os.path.split(image_path)
            name, ext = os.path.splitext(filename)
            new_name = '0' + name + ext
            new_path = os.path.join(dirpath, new_name)
            pil_image = Image.open(new_path).convert("RGB")

        if self.transform is not None:
            pil_image = self.transform(pil_image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return pil_image, target


    def download(self) -> None:
        # When using folder-based loading, we do not attempt to download.
        # Keep original behavior for use_mat=True, but warn when user calls download.
        if self._use_mat:
            # original download logic would be here (left unchanged)
            pass
        else:
            print("download() called but dataset is expected to already exist in folder structure. "
                  "This loader does not auto-download images when using folder-based mode.")


    def _check_exists(self) -> bool:
        # For folder-based loading we require at least one of train/test folders and they contain subfolders
        if self._use_mat:
            # old mat-based checks would be placed here if needed
            devkit_path = self._base_folder / "devkit"
            train_annos_path = devkit_path / "cars_train_annos.mat"
            test_annos_path = self._base_folder / "cars_test_annos_withlabels.mat"
            cars_train_base_path = self._base_folder / "car_ims"
            return all([
                devkit_path.is_dir(),
                train_annos_path.exists(),
                test_annos_path.exists(),
                cars_train_base_path.is_dir(),
            ])

        # folder-based
        train_ok = self._train_dir.is_dir() and any(self._train_dir.iterdir())
        test_ok = self._test_dir.is_dir() and any(self._test_dir.iterdir())
        return train_ok or test_ok

    def visualize_random_samples_per_class(
        self,
        samples_per_class: int = 5,           # 这里表示要展示的前 N 个样本（按索引顺序）
        classes: Optional[list] = None,       # 保留参数以兼容旧调用，但在本方法中不使用
        figsize: Tuple[int, int] = (15, 4),
        save_path: Optional[str] = 'fig.png',
        seed: int = 0,                        # 保留参数但不使用
    ) -> None:
        """
       可视化 dataset 中按索引顺序的前 samples_per_class 个样本（用于快速检查前 N 张）。
        """
        n_show = min(samples_per_class, len(self._samples))
        if n_show == 0:
            print("Dataset 中没有样本可展示。")
            return

        fig, axes = plt.subplots(1, n_show, figsize=figsize)
        if n_show == 1:
            axes = [axes]

        for i in range(n_show):
            img_path, target = self._samples[i]
            try:
                pil_image = Image.open(img_path).convert("RGB")
            except FileNotFoundError:
                dirpath, filename = os.path.split(img_path)
                name, ext = os.path.splitext(filename)
                new_name = '0' + name + ext
                new_path = os.path.join(dirpath, new_name)
                pil_image = Image.open(new_path).convert("RGB")

            ax = axes[i]
            ax.imshow(pil_image)
            ax.axis("off")
            cls_name = self.classes[target] if (0 <= target < len(self.classes)) else str(target)
            ax.set_title(f"idx:{i}  [{target}] {cls_name}", fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"已保存到: {save_path}")
        plt.show()
    
        import os
        from pathlib import Path

        root = Path("../OOD_Related/datasets/car196")

        train_dir = root / "train"
        test_dir = root / "test"

        # 读取所有类别名（文件夹名）
        train_classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        test_classes = sorted([d.name for d in test_dir.iterdir() if d.is_dir()])

        # 合并并去重
        all_classes = sorted(list(set(train_classes + test_classes)))

        print(all_classes)


# import os
# import pathlib
# from typing import Callable, Optional, Any, Tuple
# import random
# import math
# import numpy as np
# import matplotlib.pyplot as plt

# from PIL import Image

# from torchvision.datasets.utils import download_and_extract_archive, download_url, verify_str_arg
# from torchvision.datasets.vision import VisionDataset


# class StanfordCars(VisionDataset):
#     """`Stanford Cars <https://ai.stanford.edu/~jkrause/cars/car_dataset.html>`_ Dataset

#     The Cars dataset contains 16,185 images of 196 classes of cars. The data is
#     split into 8,144 training images and 8,041 testing images, where each class
#     has been split roughly in a 50-50 split

#     .. note::

#         This class needs `scipy <https://docs.scipy.org/doc/>`_ to load target files from `.mat` format.

#     Args:
#         root (string): Root directory of dataset
#         split (string, optional): The dataset split, supports ``"train"`` (default) or ``"test"``.
#         transform (callable, optional): A function/transform that  takes in an PIL image
#             and returns a transformed version. E.g, ``transforms.RandomCrop``
#         target_transform (callable, optional): A function/transform that takes in the
#             target and transforms it.
#         download (bool, optional): If True, downloads the dataset from the internet and
#             puts it in root directory. If dataset is already downloaded, it is not
#             downloaded again."""

#     def __init__(
#         self,
#         root: str,
#         # split: str = "train",
#         transform: Optional[Callable] = None,
#         target_transform: Optional[Callable] = None,
#         download: bool = False,
#     ) -> None:

#         try:
#             import scipy.io as sio
#         except ImportError:
#             raise RuntimeError("Scipy is not found. This dataset needs to have scipy installed: pip install scipy")

#         super().__init__(root, transform=transform, target_transform=target_transform)
#         root = os.path.expanduser(root)

#         # NOTE: Since the dataset size of car196 is limited, we use both the training and the test dataset.
#         self._base_folder = pathlib.Path(root) / "car196"
#         devkit = self._base_folder / "devkit"

#         # load training and test dataset here
#         train_annotations_mat_path = devkit / "cars_train_annos.mat"
#         test_annotations_mat_path = self._base_folder / "cars_test_annos_withlabels.mat"
#         cars_train_base_path = self._base_folder / "car_ims"
#         cars_test_base_path = self._base_folder / "car_ims"

#         if download:
#             self.download()

#         if not self._check_exists():
#             raise RuntimeError("Dataset not found. You can use download=True to download it")

#         train_samples = [
#             (
#                 str(cars_train_base_path / annotation["fname"]),
#                 annotation["class"] - 1,
#             )
#             for annotation in sio.loadmat(train_annotations_mat_path, squeeze_me=True)["annotations"]
#         ]
#         test_samples = [
#             (
#                 str(cars_test_base_path / annotation["fname"]),
#                 annotation["class"] - 1,
#             )
#             for annotation in sio.loadmat(test_annotations_mat_path, squeeze_me=True)["annotations"]
#         ]
#         self._samples = train_samples + test_samples

#         self.classes = sio.loadmat(str(devkit / "cars_meta.mat"), squeeze_me=True)["class_names"].tolist()
#         self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
#         self.class_names_str = self.classes

#     def __len__(self) -> int:
#         return len(self._samples)

#     def __getitem__(self, idx: int) -> Tuple[Any, Any]:
#         """Returns pil_image and class_id for given index"""
#         image_path, target = self._samples[idx]
#         try:
#             pil_image = Image.open(image_path).convert("RGB")
#         except FileNotFoundError:
#             # 如果找不到文件，则给文件名部分补一个 0，再试一次
#             dirpath, filename = os.path.split(image_path)
#             name, ext = os.path.splitext(filename)
#             # 在名字前面补一个 '0'
#             new_name = '0' + name + ext
#             new_path = os.path.join(dirpath, new_name)
#             pil_image = Image.open(new_path).convert("RGB")

#         if self.transform is not None:
#             pil_image = self.transform(pil_image)
#         if self.target_transform is not None:
#             target = self.target_transform(target)
#         return pil_image, target


#     def download(self) -> None:
#         if self._check_exists():
#             return

#         download_and_extract_archive(
#             url="https://ai.stanford.edu/~jkrause/cars/car_devkit.tgz",
#             download_root=str(self._base_folder),
#             md5="c3b158d763b6e2245038c8ad08e45376",
#         )
#         if self._split == "train":
#             download_and_extract_archive(
#                 url="https://ai.stanford.edu/~jkrause/car196/cars_train.tgz",
#                 download_root=str(self._base_folder),
#                 md5="065e5b463ae28d29e77c1b4b166cfe61",
#             )
#         else:
#             download_and_extract_archive(
#                 url="https://ai.stanford.edu/~jkrause/car196/cars_test.tgz",
#                 download_root=str(self._base_folder),
#                 md5="4ce7ebf6a94d07f1952d94dd34c4d501",
#             )
#             download_url(
#                 url="https://ai.stanford.edu/~jkrause/car196/cars_test_annos_withlabels.mat",
#                 root=str(self._base_folder),
#                 md5="b0a2b23655a3edd16d84508592a98d10",
#             )

#     def _check_exists(self) -> bool:
#         devkit_path = self._base_folder / "devkit"
#         train_annos_path = devkit_path / "cars_train_annos.mat"
#         test_annos_path = self._base_folder / "cars_test_annos_withlabels.mat"
#         cars_train_base_path = self._base_folder / "car_ims"
#         cars_test_base_path = self._base_folder / "car_ims"

#         return all([
#             devkit_path.is_dir(),
#             train_annos_path.exists(),
#             test_annos_path.exists(),
#             cars_train_base_path.is_dir(),
#             cars_test_base_path.is_dir(),
#         ])

#     def visualize_random_samples_per_class(
#         self,
#         samples_per_class: int = 5,           # 这里表示要展示的前 N 个样本
#         classes: Optional[list] = None,       # 保留参数以兼容旧调用，但在本方法中不使用
#         figsize: Tuple[int, int] = (15, 4),
#         save_path: Optional[str] = 'fig.png',
#         seed: int = 0,                        # 保留参数但不使用
#     ) -> None:
#         """
#        （已修改）直接可视化 dataset 中按索引顺序的前 samples_per_class 个样本。
#         保留原签名以兼容调用，但不再按类别抽样。
#         """
#         # 要展示的样本数（如果数据少于请求数，则取最小值）
#         n_show = min(samples_per_class, len(self._samples))
#         if n_show == 0:
#             print("Dataset 中没有样本可展示。")
#             return

#         # 一行 n_show 列的网格
#         fig, axes = plt.subplots(1, n_show, figsize=figsize)
#         # 标准化 axes 为可迭代列表
#         if n_show == 1:
#             axes = [axes]

#         for i in range(n_show):
#             img_path, target = self._samples[i]
#             # 尝试打开图像（与 __getitem__ 的容错逻辑一致）
#             try:
#                 pil_image = Image.open(img_path).convert("RGB")
#             except FileNotFoundError:
#                 dirpath, filename = os.path.split(img_path)
#                 name, ext = os.path.splitext(filename)
#                 new_name = '0' + name + ext
#                 new_path = os.path.join(dirpath, new_name)
#                 pil_image = Image.open(new_path).convert("RGB")

#             ax = axes[i]
#             ax.imshow(pil_image)
#             ax.axis("off")
#             # 显示标签索引与类别名字
#             cls_name = self.classes[target] if (0 <= target < len(self.classes)) else str(target)
#             ax.set_title(f"idx:{i}  [{target}] {cls_name}", fontsize=9)

#         plt.tight_layout()
#         if save_path:
#             plt.savefig(save_path, dpi=200, bbox_inches="tight")
#             print(f"已保存到: {save_path}")
#         plt.show()