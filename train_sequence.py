import argparse
import copy
import datetime
import importlib.util
import os
import sys
import time
from types import SimpleNamespace

import torch
from torch import nn

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from my_dataset import DriveDataset
try:
    from src.Hvmunet import H_vmunet
except ImportError:
    H_vmunet = None
from src.TMSDA_Unet import TMSDA_Unet
from src.AttU_Net import AttU_Net
try:
    from src.ATTUkan import AttUKAN
except ImportError:
    AttUKAN = None
try:
    from src.dsfm_unet import DSFM_Net
except ImportError:
    DSFM_Net = None
try:
    from src.transunet import CONFIGS as TRANSUNET_CONFIGS
    from src.transunet import VisionTransformer as TransUNet
    TRANSUNET_IMPORT_ERROR = None
except ImportError as exc:
    TRANSUNET_CONFIGS = None
    TransUNet = None
    TRANSUNET_IMPORT_ERROR = exc
try:
    from src.mkunet import MK_UNet
except ImportError:
    MK_UNet = None
try:
    from src.PMFSNet import PMFSNet
except ImportError:
    PMFSNet = None

try:
    from src.SwinUnet import SwinUnet
    SWINUNET_IMPORT_ERROR = None
except ImportError as exc:
    SwinUnet = None
    SWINUNET_IMPORT_ERROR = exc

def create_swin_unet_config(
    img_size=480,
    in_chans=3,
    patch_size=4,
    embed_dim=96,
    depths=(2, 2, 2, 2),
    depths_decoder=(2, 2, 2, 1),
    num_heads=(3, 6, 12, 24),
    window_size=5,
    mlp_ratio=4.0,
    drop_rate=0.0,
    drop_path_rate=0.2,
    use_checkpoint=False,
    pretrained_ckpt="./pretrained_ckpt/swin_tiny_patch4_window7_224.pth",
    final_upsample="expand_first",
):
    return SimpleNamespace(
        DATA=SimpleNamespace(IMG_SIZE=img_size),
        MODEL=SimpleNamespace(
            DROP_RATE=drop_rate,
            DROP_PATH_RATE=drop_path_rate,
            PRETRAIN_CKPT=pretrained_ckpt,
            SWIN=SimpleNamespace(
                PATCH_SIZE=patch_size,
                IN_CHANS=in_chans,
                EMBED_DIM=embed_dim,
                DEPTHS=list(depths),
                DECODER_DEPTHS=list(depths_decoder),
                NUM_HEADS=list(num_heads),
                WINDOW_SIZE=window_size,
                FINAL_UPSAMPLE=final_upsample,
                MLP_RATIO=mlp_ratio,
                QKV_BIAS=True,
                QK_SCALE=None,
                APE=False,
                PATCH_NORM=True,
            ),
        ),
        TRAIN=SimpleNamespace(USE_CHECKPOINT=use_checkpoint),
    )


def load_swin_unet_class():
    global SwinUnet
    if SwinUnet is not None:
        return SwinUnet

    legacy_path = os.path.join(SRC_DIR, "swin-unet.py")
    if not os.path.isfile(legacy_path):
        return None
    spec = importlib.util.spec_from_file_location("legacy_swin_unet", legacy_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    SwinUnet = module.SwinUnet
    return SwinUnet
try:
    from src.EFEAVM_UNet import EFEAVM_UNet
except ImportError:
    EFEAVM_UNet = None
try:
    from src.UNet_v2 import UNetV2
except ImportError:
    UNetV2 = None
try:
    from src.CMUNeXt import CMUNeXt
except ImportError:
    CMUNeXt = None
try:
    from src.MDFANet import MDFANet
except ImportError:
    MDFANet = None
try:
    from src.ema_unet import EMAUNet
except ImportError:
    EMAUNet = None
try:
    from src.ACHENet import ACHENet
except ImportError:
    ACHENet = None

from src.unet import UNet
import transforms as T
from train_utils import create_lr_scheduler, evaluate, train_one_epoch
from train_utils.attukan_train_and_eval import (
    evaluate_attukan,
    train_attukan_one_epoch,
)
from train_utils.dsfm_train_and_eval import (
    evaluate_dsfm,
    train_dsfm_one_epoch,
)


MODEL_IMAGE_SIZE = 512


class OutputAdapter(nn.Module):
    def __init__(self, model, binary_probability=False, binary_logits=False):
        super().__init__()
        self.model = model
        self.binary_probability = binary_probability
        self.binary_logits = binary_logits

    def forward(self, x):
        return self._to_output_dict(self.model(x))

    def _to_output_dict(self, output):
        if isinstance(output, dict):
            return output
        if isinstance(output, (list, tuple)):
            return {
                "out" if index == 0 else f"out{index}": self._to_logits(value)
                for index, value in enumerate(output)
            }
        return {"out": self._to_logits(output)}

    def _to_logits(self, output):
        if output.dim() == 4 and output.shape[1] == 1 and self.binary_probability:
            foreground = torch.logit(output.clamp(1e-6, 1 - 1e-6))
            return torch.cat([torch.zeros_like(foreground), foreground], dim=1)
        if output.dim() == 4 and output.shape[1] == 1 and self.binary_logits:
            return torch.cat([-output, output], dim=1)
        return output




def adapt_output(model, binary_probability=False, binary_logits=False):
    return OutputAdapter(model, binary_probability=binary_probability, binary_logits=binary_logits)


def create_transunet(num_classes):
    if TransUNet is None or TRANSUNET_CONFIGS is None:
        return None
    config = copy.deepcopy(TRANSUNET_CONFIGS["R50-ViT-B_16"])
    config.n_classes = num_classes
    config.n_skip = 3
    config.skip_channels = [512, 256, 64, 16]
    # 关键：根据输入大小动态设置 ViT token grid
    grid_size = MODEL_IMAGE_SIZE // 16
    config.patches.grid = (grid_size, grid_size)

    return TransUNet(config, img_size=MODEL_IMAGE_SIZE, num_classes=num_classes)


MODEL_REGISTRY = {
    "unet": {
        "display": "UNet",
        "factory": lambda num_classes: UNet(n_channels=3, n_classes=num_classes),
    },
    "pmfsnet": {
        "display": "PMFSNet",
        "factory": lambda num_classes: None if PMFSNet is None else PMFSNet(in_channels=3, num_classes=num_classes),
    },
    "tmsda_unet": {
        "display": "TMSDA_Unet",
        "factory": lambda num_classes: TMSDA_Unet(in_channels=3, num_classes=num_classes, base_c=32),
    },
    "tmsdaunet": {
        "display": "TMSDA_Unet",
        "factory": lambda num_classes: TMSDA_Unet(in_channels=3, num_classes=num_classes, base_c=32),
    },
    "attu_net": {
        "display": "AttU_Net",
        "factory": lambda num_classes: AttU_Net(img_ch=3, output_ch=num_classes),
    },
    "attunet": {
        "display": "AttU_Net",
        "factory": lambda num_classes: AttU_Net(img_ch=3, output_ch=num_classes),
    },
    "attukan": {
        "display": "AttUKAN",
        "training": "attukan",
        "factory": lambda _num_classes: None if AttUKAN is None else AttUKAN(
            in_chans=3,
            num_classes=1,
            img_size=MODEL_IMAGE_SIZE,
        ),
    },
    "dsfm_net": {
        "display": "DSFM_Net",
        "training": "dsfm",
        "factory": lambda _num_classes: None if DSFM_Net is None else DSFM_Net(channels=3, classes=1),
    },
    "dsfmnet": {
        "display": "DSFM_Net",
        "training": "dsfm",
        "factory": lambda _num_classes: None if DSFM_Net is None else DSFM_Net(channels=3, classes=1),
    },
    "transunet": {
        "display": "TransUNet",
        "factory": create_transunet,
    },
    "swinunet": {
        "display": "SwinUnet",
        "factory": lambda num_classes: (
            None
            if load_swin_unet_class() is None
            else adapt_output(
                load_swin_unet_class()(
                    create_swin_unet_config(
                        img_size=MODEL_IMAGE_SIZE,
                        in_chans=3,
                        # image size=480：5，image size=512：8
                        window_size=8,
                    ),
                    img_size=MODEL_IMAGE_SIZE,
                    num_classes=num_classes,
                )
            )
        ),
    },
    "efeavm_unet": {
        "display": "EFEAVM_UNet",
        "factory": lambda num_classes: None if EFEAVM_UNet is None else adapt_output(EFEAVM_UNet(num_classes=num_classes, input_channels=3)),
    },
    "efeavmunet": {
        "display": "EFEAVM_UNet",
        "factory": lambda num_classes: None if EFEAVM_UNet is None else adapt_output(EFEAVM_UNet(num_classes=num_classes, input_channels=3)),
    },
    "unet_v2": {
        "display": "UNet_v2",
        "factory": lambda num_classes: None if UNetV2 is None else adapt_output(UNetV2(channel=32, n_classes=num_classes, deep_supervision=False, pretrained_path=None)),
    },
    "unetv2": {
        "display": "UNet_v2",
        "factory": lambda num_classes: None if UNetV2 is None else adapt_output(UNetV2(channel=32, n_classes=num_classes, deep_supervision=False, pretrained_path=None)),
    },
    "cmunext": {
        "display": "CMUNeXt",
        "factory": lambda num_classes: None if CMUNeXt is None else adapt_output(CMUNeXt(input_channel=3, num_classes=num_classes)),
    },
    "mdfanet": {
        "display": "MDFANet",
        "factory": lambda num_classes: None if MDFANet is None else MDFANet(n_class=num_classes, input_size=(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)),
    },
    "ema_unet": {
        "display": "EMA_UNet",
        "factory": lambda num_classes: None if EMAUNet is None else EMAUNet(input_channels=3, num_classes=num_classes),
    },
    "achenet": {
        "display": "ACHENet",
        "factory": lambda num_classes: None if ACHENet is None else ACHENet(n_channels=3, n_classes=num_classes),
    },
    "mkunet": {
        "display": "MK_UNet",
        "factory": lambda num_classes: None if MK_UNet is None else MK_UNet(in_channels=3, num_classes=num_classes),
    },
    "mk_unet": {
        "display": "MK_UNet",
        "factory": lambda num_classes: None if MK_UNet is None else MK_UNet(in_channels=3, num_classes=num_classes),
    },
    "h_vmunet": {
        "display": "H_vmunet",
        "factory": lambda num_classes: None if H_vmunet is None else H_vmunet(input_channels=3, num_classes=num_classes),
    },
}


def create_model(model_name, num_classes):
    try:
        model = MODEL_REGISTRY[model_name]["factory"](num_classes)
        if model is None:
            if model_name == "transunet" and TRANSUNET_IMPORT_ERROR is not None:
                raise ValueError(
                    "Model transunet is unavailable because its optional imports failed: "
                    f"{type(TRANSUNET_IMPORT_ERROR).__name__}: {TRANSUNET_IMPORT_ERROR}"
                )
            if model_name == "swinunet" and SWINUNET_IMPORT_ERROR is not None:
                raise ValueError(
                    "Model swinunet is unavailable because its optional imports failed: "
                    f"{type(SWINUNET_IMPORT_ERROR).__name__}: {SWINUNET_IMPORT_ERROR}"
                )
            raise ValueError(f"Model {model_name} is unavailable because its optional imports failed.")
        return model
    except KeyError as exc:
        available = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unsupported model: {model_name}. Available models: {available}") from exc


def get_training_functions(model_name):
    training_kind = MODEL_REGISTRY[model_name].get("training", "standard")
    if training_kind == "attukan":
        return train_attukan_one_epoch, evaluate_attukan
    if training_kind == "dsfm":
        return train_dsfm_one_epoch, evaluate_dsfm
    return train_one_epoch, evaluate


def create_optimizer(model_name, parameters, lr, weight_decay):
    training_kind = MODEL_REGISTRY[model_name].get("training", "standard")
    optimizer_class = (
        torch.optim.Adam
        if training_kind in {"attukan", "dsfm"}
        else torch.optim.AdamW
    )
    return optimizer_class(parameters, lr=lr, weight_decay=weight_decay)


def _parse_size_values(values):
    if values is None:
        return None
    if isinstance(values, int):
        return values
    tokens = values if isinstance(values, (list, tuple)) else [values]
    if len(tokens) == 1:
        token = str(tokens[0]).lower().replace(",", "x")
        parts = [part for part in token.split("x") if part]
    elif len(tokens) == 2:
        parts = [str(token) for token in tokens]
    else:
        raise ValueError("expected one size or width height")

    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError("expected one size or width height")


def _scale_size(size, factor):
    if isinstance(size, (tuple, list)):
        width, height = size
        return int(factor * width), int(factor * height)
    return int(factor * size)


def _size_is_positive(size):
    if isinstance(size, (tuple, list)):
        return size[0] > 0 and size[1] > 0
    return size > 0


def get_sequence_transform(train, base_size, crop_size, mean, std, keep_original_size=False):
    if train:
        transforms = []
        if not keep_original_size:
            min_size = _scale_size(base_size, 0.7)
            max_size = _scale_size(base_size, 1.3)
            transforms.extend([
                T.RandomResize(min_size, max_size),
                T.RandomCrop(crop_size),
            ])
        transforms.extend([
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        return T.Compose(transforms)
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def model_needs_centerline(model_name):
    return model_name in {
        "tmsda_unet",
        "tmsdaunet",
    }



def create_loaders(args, crop_size, mean, std, include_aux=False):
    if include_aux:
        print("Using Auxiliary Data")
    keep_original_size = getattr(args, "keep_original_size", False)
    eval_transform = get_sequence_transform(
        train=False,
        base_size=args.base_size,
        crop_size=crop_size,
        mean=mean,
        std=std,
        keep_original_size=keep_original_size,
    )
    if _size_is_positive(args.eval_size) and not keep_original_size:
        eval_transform = T.Compose([
            T.Resize(args.eval_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])


    train_dataset = DriveDataset(
        args.data_path,
        train=True,
        include_aux=include_aux,
        transforms=get_sequence_transform(
            train=True,
            base_size=args.base_size,
            crop_size=crop_size,
            mean=mean,
            std=std,
            keep_original_size=keep_original_size,
        ),
    )
    val_dataset = DriveDataset(
        args.data_path,
        train=False,
        include_aux=include_aux,
        transforms=eval_transform,
    )
    if args.max_train_samples > 0:
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(args.max_train_samples, len(train_dataset))))
    if args.max_val_samples > 0:
        val_dataset = torch.utils.data.Subset(val_dataset, range(min(args.max_val_samples, len(val_dataset))))

    if args.workers >= 0:
        num_workers = args.workers
    else:
        num_workers = min([os.cpu_count(), args.batch_size if args.batch_size > 1 else 0, 8])
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": DriveDataset.collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        **loader_kwargs,
    )
    return train_loader, val_loader


def load_checkpoint(args, model_name, model, optimizer, lr_scheduler, scaler):
    resume_path = args.resume_map.get(model_name, "")
    if not resume_path:
        return args.start_epoch

    checkpoint = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint["epoch"] + 1


def train_model(model_name, args, train_loader, val_loader, device, num_classes):
    display_name = MODEL_REGISTRY[model_name]["display"]
    model = create_model(model_name, num_classes=num_classes).to(device)
    if args.epochs <= args.start_epoch:
        print(f"===== Skip training {display_name}: epochs ({args.epochs}) <= start_epoch ({args.start_epoch}) =====")
        return

    optimizer = create_optimizer(
        model_name,
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(device.type) if args.amp and device.type == "cuda" else None
    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=True)
    start_epoch = load_checkpoint(args, model_name, model, optimizer, lr_scheduler, scaler)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)
    run_name = f"results{timestamp}_{display_name}_{args.dataset_name}"
    results_file = os.path.join(results_dir, f"{run_name}.txt")
    best_dice = 0.0

    print(f"\n===== Start training {display_name} =====")
    start_time = time.time()
    train_epoch_fn, evaluate_fn = get_training_functions(model_name)
    for epoch in range(start_epoch, args.epochs):
        training_kind = MODEL_REGISTRY[model_name].get("training", "standard")
        if training_kind in {"attukan", "dsfm"}:
            mean_loss, lr = train_epoch_fn(
                model,
                optimizer,
                train_loader,
                device,
                epoch,
                lr_scheduler=lr_scheduler,
                print_freq=args.print_freq,
                scaler=scaler,
            )
        else:
            mean_loss, lr = train_epoch_fn(
                model,
                optimizer,
                train_loader,
                device,
                epoch,
                num_classes,
                lr_scheduler=lr_scheduler,
                print_freq=args.print_freq,
                scaler=scaler,
                foreground_weight=args.foreground_weight,
                centerline_loss_weight=args.centerline_loss_weight,
            )

        confmat, dice = evaluate_fn(model, val_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        print(f"{display_name} dice coefficient: {dice:.4f}")

        with open(results_file, "a") as f:
            train_info = format_training_info(
                display_name=display_name,
                epoch=epoch,
                mean_loss=mean_loss,
                lr=lr,
                dice=dice,
                centerline_loss_weight=args.centerline_loss_weight,
            )
            f.write(train_info + val_info + "\n\n")

        if args.save_best:
            if best_dice < dice:
                best_dice = dice
            else:
                continue

        save_file = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "epoch": epoch,
            "args": args,
            "model_name": display_name,
        }
        if scaler is not None:
            save_file["scaler"] = scaler.state_dict()

        save_name = f"{run_name}.pth" if args.save_best else f"{run_name}_model_{epoch}.pth"
        torch.save(save_file, os.path.join(args.output_dir, save_name))

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"===== Finished {display_name}, training time {total_time} =====")


def format_training_info(display_name, epoch, mean_loss, lr, dice, centerline_loss_weight):
    return (
        f"[model: {display_name}]\n"
        f"[epoch: {epoch}]\n"
        f"train_loss: {mean_loss:.4f}\n"
        f"lr: {lr:.4f}\n"
        f"dice coefficient: {dice:.4f}\n"
        f"centerline_loss_weight: {centerline_loss_weight}\n"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train multiple DRIVE segmentation models sequentially")
    parser.add_argument("--data-path", default="/mnt/data1/alg/HMX/code/AMSUnet/DRIVE", help="DRIVE root or project root")
    parser.add_argument("--output-dir", default="save_weights", help="directory for checkpoints")
    parser.add_argument("--results-dir", default="results_compare", help="directory for training result txt files")
    parser.add_argument("--num-classes", default=1, type=int, help="classes excluding background")
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch-size", default=2, type=int)
    parser.add_argument("--epochs", default=300, type=int, metavar="N")
    parser.add_argument("--lr", default=0.002, type=float)
    parser.add_argument("--wd", "--weight-decay", default=5e-5, type=float, dest="weight_decay")
    parser.add_argument("--foreground-weight", default=None, type=float, help="cross-entropy weight for vessel foreground")
    parser.add_argument("--centerline-loss-weight", default=0.3, type=float, help="auxiliary loss weight for centerline supervision")
    parser.add_argument("--print-freq", default=50, type=int)
    parser.add_argument(
        "--crop-size",
        default=["480"],
        nargs="+",
        help="training crop size: SIZE, WIDTH HEIGHT, or WIDTHxHEIGHT",
    )

    parser.add_argument(
        "--base-size",
        default=["565"],
        nargs="+",
        help="base size for random resize: SIZE, WIDTH HEIGHT, or WIDTHxHEIGHT",
    )

    parser.add_argument(
        "--eval-size",
        default=["480"],
        nargs="+",
        help="validation resize size: SIZE, WIDTH HEIGHT, WIDTHxHEIGHT, or 0 to keep original size",
    )
    parser.add_argument(
        "--keep-original-size",
        default=False,
        action="store_true",
        help="disable train resize/crop and validation resize; keep image file dimensions",
    )
    parser.add_argument("--max-train-samples", default=0, type=int, help="debug only: limit training samples")
    parser.add_argument("--max-val-samples", default=0, type=int, help="debug only: limit validation samples")
    parser.add_argument("--workers", default=-0, type=int, help="dataloader workers; -1 keeps the automatic setting")
    parser.add_argument("--prefetch-factor", default=2, type=int, help="batches prefetched by each dataloader worker")
    parser.add_argument("--start-epoch", default=0, type=int)
    parser.add_argument("--save-best", default=True, type=bool)
    parser.add_argument("--amp", default=False, type=bool)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            # "tmsda_unet",
            # "unet",
            "swinunet",
            # "pmfsnet",
            # "attu_net",
            # "attukan",
            # "dsfm_net",
            # "transunet",
            # "h_vmunet",
            # "efeavm_unet",
            # "unet_v2",
            # "cmunext",
            # "mdfanet",
            # "ema_unet",
            # "achenet",
            # "mkunet",
        ],
        choices=tuple(MODEL_REGISTRY),
        help="models to train sequentially",
    )
    parser.add_argument("--resume-unet", default="", help="resume checkpoint for UNet")
    parser.add_argument("--resume-tmsda-unet", default="", help="resume checkpoint for TMSDA_Unet")
    parser.add_argument("--resume-pmfsnet", default="", help="resume checkpoint for PMFSNet")
    parser.add_argument("--resume-attu-net", default="", help="resume checkpoint for AttU_Net")
    parser.add_argument("--resume-attukan", default="", help="resume checkpoint for AttUKAN")
    parser.add_argument("--resume-dsfm-net", default="", help="resume checkpoint for DSFM_Net")
    parser.add_argument("--resume-transunet", default="", help="resume checkpoint for TransUNet")
    parser.add_argument("--resume-swinunet", default="", help="resume checkpoint for SwinUnet")
    parser.add_argument("--resume-efeavm-unet", default="", help="resume checkpoint for EFEAVM_UNet")
    parser.add_argument("--resume-unet-v2", default="", help="resume checkpoint for UNet_v2")
    parser.add_argument("--resume-cmunext", default="", help="resume checkpoint for CMUNeXt")
    parser.add_argument("--resume-mdfanet", default="", help="resume checkpoint for MDFANet")
    parser.add_argument("--resume-ema-unet", default="", help="resume checkpoint for EMA_UNet")
    parser.add_argument("--resume-achenet", default="", help="resume checkpoint for ACHENet")
    parser.add_argument("--resume-mkunet", default="", help="resume checkpoint for MK_UNet")
    parser.add_argument("--resume-h-vmunet", default="", help="resume checkpoint for H_vmunet")
    args = parser.parse_args()
    try:
        args.crop_size = _parse_size_values(args.crop_size)
        args.base_size = _parse_size_values(args.base_size)
        args.eval_size = _parse_size_values(args.eval_size)
    except ValueError as exc:
        parser.error(str(exc))
    if not os.path.isabs(args.results_dir):
        args.results_dir = os.path.join(SCRIPT_DIR, args.results_dir)
    args.resume_map = {
        "tmsda_unet": args.resume_tmsda_unet,
        "tmsdaunet": args.resume_tmsda_unet,
        "unet": args.resume_unet,
        "pmfsnet": args.resume_pmfsnet,
        "attu_net": args.resume_attu_net,
        "attunet": args.resume_attu_net,
        "attukan": args.resume_attukan,
        "dsfm_net": args.resume_dsfm_net,
        "dsfmnet": args.resume_dsfm_net,
        "transunet": args.resume_transunet,
        "swinunet": args.resume_swinunet,
        "efeavm_unet": args.resume_efeavm_unet,
        "efeavmunet": args.resume_efeavm_unet,
        "unet_v2": args.resume_unet_v2,
        "unetv2": args.resume_unet_v2,
        "cmunext": args.resume_cmunext,
        "mdfanet": args.resume_mdfanet,
        "ema_unet": args.resume_ema_unet,
        "achenet": args.resume_achenet,
        "mkunet": args.resume_mkunet,
        "mk_unet": args.resume_mkunet,
        "h_vmunet": args.resume_h_vmunet,
    }
    args.dataset_name = os.path.basename(os.path.normpath(args.data_path)) or "DRIVE"
    dataset_name_lower = args.dataset_name.lower()
    if args.base_size is None:
        args.base_size = 512 if dataset_name_lower == "fives_512" else 2048 if dataset_name_lower == "fives" else 565
    if args.foreground_weight is None:
        args.foreground_weight = 1.0 if dataset_name_lower.startswith("fives") else 1.0
    return args


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    num_classes = args.num_classes + 1

    crop_size = args.crop_size
    if args.dataset_name.lower() == "fives_512":
        mean = (0.338, 0.153, 0.064)
        std = (0.241, 0.124, 0.055)
    elif args.dataset_name.lower() == "drive":
        mean = (0.709, 0.381, 0.224)
        std = (0.127, 0.079, 0.043)
    elif args.dataset_name.lower() == "hrf_480":
        mean = (0.642, 0.203, 0.106)
        std = (0.300, 0.113, 0.061)
    elif args.dataset_name.lower() == "rite":
        mean = (0.497, 0.270, 0.162)
        std = (0.339, 0.185, 0.105)
    elif args.dataset_name.lower() == "hrf_new_480":
        mean = (0.621, 0.200, 0.102)
        std = (0.294, 0.111, 0.060)
    for model_name in args.models:
        train_loader, val_loader = create_loaders(
            args,
            crop_size,
            mean,
            std,
            include_aux=model_needs_centerline(model_name),
        )
        train_model(model_name, args, train_loader, val_loader, device, num_classes)


if __name__ == "__main__":
    main(parse_args())
