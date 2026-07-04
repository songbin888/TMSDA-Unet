import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset


def _is_fives_root(root):
    return (
        os.path.exists(os.path.join(root, "train", "Original")) and
        os.path.exists(os.path.join(root, "train", "Ground truth")) and
        os.path.exists(os.path.join(root, "test", "Original")) and
        os.path.exists(os.path.join(root, "test", "Ground truth"))
    )


def _is_drive_style_root(root):
    return (
        os.path.exists(os.path.join(root, "train", "images")) and
        os.path.exists(os.path.join(root, "train", "annotations")) and
        os.path.exists(os.path.join(root, "test", "images")) and
        os.path.exists(os.path.join(root, "test", "annotations"))
    )


def _make_centerline(mask):
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return mask.astype(np.uint8)

    vessel = mask.astype(bool)
    if not vessel.any():
        return mask.astype(np.uint8)

    distance = ndi.distance_transform_edt(vessel)
    local_max = distance == ndi.maximum_filter(distance, size=3)
    centerline = local_max & vessel
    return centerline.astype(np.uint8)


class DriveDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None, include_aux: bool = False):
        super(DriveDataset, self).__init__()
        self.flag = "train" if train else "test"
        self.include_aux = include_aux
        self.dataset_type = "fives" if _is_fives_root(root) else "drive"

        if self.dataset_type == "fives":
            drive_root = root
            raw_root = ""
            raw_flag = self.flag
            data_root = os.path.join(root, self.flag)
            img_dir = os.path.join(data_root, "Original")
            gt_dir = os.path.join(data_root, "Ground truth")
        else:
            drive_root = root if (
                os.path.basename(os.path.normpath(root)).lower() == "drive" or
                _is_drive_style_root(root)
            ) else os.path.join(root, "DRIVE")
            raw_flag = "training" if train else "test"
            raw_root = os.path.join(drive_root, "raw", raw_flag)
            data_root = raw_root if os.path.exists(raw_root) else os.path.join(drive_root, self.flag)
            img_dir = os.path.join(data_root, "images")
            gt_dir = os.path.join(data_root, "annotations")

        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        img_names = sorted([i for i in os.listdir(img_dir) if i.endswith((".tif", ".jpg", ".png"))])
        self.img_list = [os.path.join(img_dir, i) for i in img_names]
        if self.dataset_type == "fives":
            self.manual = [os.path.join(gt_dir, i) for i in img_names]
        elif os.path.exists(os.path.join(data_root, "1st_manual")):
            self.manual = [os.path.join(data_root, "1st_manual", i.split("_")[0] + "_manual1.gif")
                           for i in img_names]
        else:
            self.manual = [os.path.join(gt_dir, os.path.splitext(i)[0] + ".png")
                           for i in img_names]
        # check files
        for i in self.manual:
            if os.path.exists(i) is False:
                raise FileNotFoundError(f"file {i} does not exists.")

        centerline_root = os.path.join(data_root, "centerlines")
        if not os.path.exists(centerline_root):
            centerline_root = os.path.join(drive_root, self.flag, "centerlines")
        if os.path.exists(centerline_root):
            self.centerline = []
            for i in img_names:
                exact_path = os.path.join(centerline_root, os.path.splitext(i)[0] + ".png")
                drive_path = os.path.join(centerline_root, os.path.splitext(i)[0].split("_")[0] + ".png")
                self.centerline.append(exact_path if os.path.exists(exact_path) else drive_path)
            self.centerline = [i if os.path.exists(i) else None for i in self.centerline]
        else:
            self.centerline = [None for _ in img_names]

        mask_flag = raw_flag if raw_root and os.path.exists(raw_root) else self.flag
        self.roi_mask = [os.path.join(data_root, "mask", i.split("_")[0] + f"_{mask_flag}_mask.gif")
                         for i in img_names] if self.dataset_type == "drive" else [None for _ in img_names]
        # check files
        self.roi_mask = [i if i is not None and os.path.exists(i) else None for i in self.roi_mask]

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx]).convert('RGB')
        manual = Image.open(self.manual[idx]).convert('L')
        manual = (np.array(manual) > 0).astype(np.uint8)
        if self.roi_mask[idx] is not None:
            roi_mask = Image.open(self.roi_mask[idx]).convert('L')
            roi_mask = 255 - np.array(roi_mask)
        else:
            roi_mask = np.zeros_like(manual)
        mask = np.clip(manual + roi_mask, a_min=0, a_max=255).astype(np.uint8)

        # 这里转回PIL的原因是，transforms中是对PIL数据进行处理
        mask = Image.fromarray(mask)
        target = mask

        if self.include_aux:
            centerline = np.zeros_like(np.array(mask))
            if self.centerline[idx] is not None:
                centerline = np.array(Image.open(self.centerline[idx]).convert('L')) / 255
                centerline = np.clip(centerline, a_min=0, a_max=1)
            elif self.dataset_type == "fives":
                centerline = _make_centerline(np.array(mask))
            target = {
                "mask": mask,
                "centerline": Image.fromarray(centerline.astype(np.uint8)),
            }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.img_list)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        if isinstance(targets[0], dict):
            batched_targets = {}
            for key in targets[0]:
                fill_value = 255 if key == "mask" else 0
                batched_targets[key] = cat_list([target[key] for target in targets], fill_value=fill_value)
        else:
            batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs
