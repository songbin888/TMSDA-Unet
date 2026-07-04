import numpy as np
import random

import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F


def _is_size_pair(size):
    return isinstance(size, (tuple, list)) and len(size) == 2


def _to_hw_size(size):
    if _is_size_pair(size):
        width, height = size
        return int(height), int(width)
    value = int(size)
    return value, value


def _to_wh_size(size):
    if _is_size_pair(size):
        width, height = size
        return int(width), int(height)
    value = int(size)
    return value, value


def _map_target(target, fn):
    if isinstance(target, dict):
        return {name: fn(value) for name, value in target.items()}
    return fn(target)


def pad_if_smaller(img, size, fill=0):
    target_w, target_h = _to_wh_size(size)
    ow, oh = img.size
    if ow < target_w or oh < target_h:
        padh = target_h - oh if oh < target_h else 0
        padw = target_w - ow if ow < target_w else 0
        img = F.pad(img, (0, 0, padw, padh), fill=fill)
    return img


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class RandomResize(object):
    def __init__(self, min_size, max_size=None):
        self.min_size = min_size
        if max_size is None:
            max_size = min_size
        self.max_size = max_size

    def __call__(self, image, target):
        if _is_size_pair(self.min_size) or _is_size_pair(self.max_size):
            min_w, min_h = _to_wh_size(self.min_size)
            max_w, max_h = _to_wh_size(self.max_size)
            size = (random.randint(min_h, max_h), random.randint(min_w, max_w))
        else:
            size = random.randint(self.min_size, self.max_size)
        # 这里size传入的是int类型，所以是将图像的最小边长缩放到size大小
        image = F.resize(image, size)
        # 这里的interpolation注意下，在torchvision(0.9.0)以后才有InterpolationMode.NEAREST
        # 如果是之前的版本需要使用PIL.images.NEAREST
        target = _map_target(target, lambda t: F.resize(t, size, interpolation=T.InterpolationMode.NEAREST))
        return image, target


class RandomHorizontalFlip(object):
    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, image, target):
        if random.random() < self.flip_prob:
            image = F.hflip(image)
            target = _map_target(target, F.hflip)
        return image, target


class RandomVerticalFlip(object):
    def __init__(self, flip_prob):
        self.flip_prob = flip_prob

    def __call__(self, image, target):
        if random.random() < self.flip_prob:
            image = F.vflip(image)
            target = _map_target(target, F.vflip)
        return image, target


class RandomCrop(object):
    def __init__(self, size):
        self.size = _to_hw_size(size)
        self.pad_size = _to_wh_size(size)

    def __call__(self, image, target):
        image = pad_if_smaller(image, self.pad_size)
        target = _map_target(target, lambda t: pad_if_smaller(t, self.pad_size, fill=255))
        crop_params = T.RandomCrop.get_params(image, self.size)
        image = F.crop(image, *crop_params)
        target = _map_target(target, lambda t: F.crop(t, *crop_params))
        return image, target


class CenterCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, image, target):
        image = F.center_crop(image, self.size)
        target = _map_target(target, lambda t: F.center_crop(t, self.size))
        return image, target


class ToTensor(object):
    def __call__(self, image, target):
        image = F.to_tensor(image)
        target = _map_target(target, lambda t: torch.as_tensor(np.array(t), dtype=torch.int64))
        return image, target


class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, target

class Resize(object):
    def __init__(self, size):
        self.size = _to_hw_size(size) if _is_size_pair(size) else size

    def __call__(self, image, target):

        # 这里size传入的是int类型，所以是将图像的最小边长缩放到size大小
        image = F.resize(image, self.size)
        # 这里的interpolation注意下，在torchvision(0.9.0)以后才有InterpolationMode.NEAREST
        # 如果是之前的版本需要使用PIL.images.NEAREST
        target = _map_target(target, lambda t: F.resize(t, self.size, interpolation=T.InterpolationMode.NEAREST))
        return image, target
