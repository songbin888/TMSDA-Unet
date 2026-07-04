import math

import torch
from torch import nn
import torch.nn.functional as F

import train_utils.distributed_utils as utils
from .dice_coefficient_loss import dice_loss, build_target


def _primary_target(target):
    return target["mask"] if isinstance(target, dict) else target


def _move_target_to_device(target, device):
    if isinstance(target, dict):
        return {name: value.to(device) for name, value in target.items()}
    return target.to(device)


def _binary_soft_dice_loss(logits, target, valid_mask=None, eps=1e-6):
    prob = torch.sigmoid(logits)
    target = target.float()
    if valid_mask is not None:
        prob = prob * valid_mask
        target = target * valid_mask
    inter = torch.sum(prob * target, dim=(1, 2, 3))
    union = torch.sum(prob, dim=(1, 2, 3)) + torch.sum(target, dim=(1, 2, 3))
    return 1 - torch.mean((2 * inter + eps) / (union + eps))


def _binary_aux_loss(logits, target, valid_mask=None):
    target = target.float()
    if valid_mask is None:
        bce = F.binary_cross_entropy_with_logits(logits, target)
    else:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    return bce + _binary_soft_dice_loss(logits, target, valid_mask)


def _foreground_dice_loss(logits, target, ignore_index=255):
    valid_mask = torch.ne(target, ignore_index).unsqueeze(1).float()
    fg_target = torch.where(torch.eq(target, ignore_index), torch.zeros_like(target), target).float().unsqueeze(1)
    fg_prob = torch.softmax(logits, dim=1)[:, 1:2]
    fg_prob = fg_prob * valid_mask
    fg_target = fg_target * valid_mask
    inter = torch.sum(fg_prob * fg_target, dim=(1, 2, 3))
    union = torch.sum(fg_prob, dim=(1, 2, 3)) + torch.sum(fg_target, dim=(1, 2, 3))
    return 1 - torch.mean((2 * inter + 1e-6) / (union + 1e-6))


def _make_boundary_target(target, ignore_index=255):
    valid = torch.ne(target, ignore_index).unsqueeze(1).float()
    mask = torch.where(torch.eq(target, ignore_index), torch.zeros_like(target), target).float().unsqueeze(1)
    dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    eroded = 1 - F.max_pool2d(1 - mask, kernel_size=3, stride=1, padding=1)
    boundary = (dilated - eroded).clamp_(0, 1) * valid
    return boundary, valid


def criterion(
    inputs,
    target,
    loss_weight=None,
    num_classes: int = 2,
    dice: bool = True,
    ignore_index: int = -100,
    centerline_loss_weight: float = 0.3,
):
    losses = {}
    seg_target = _primary_target(target)
    for name, x in inputs.items():
        if not name.startswith("out"):
            continue
        loss = nn.functional.cross_entropy(x, seg_target, ignore_index=ignore_index, weight=loss_weight)
        if dice is True:
            if num_classes == 2:
                loss += _foreground_dice_loss(x, seg_target, ignore_index=ignore_index)
            else:
                dice_target = build_target(seg_target, num_classes, ignore_index)
                loss += dice_loss(x, dice_target, multiclass=True, ignore_index=ignore_index)
        losses[name] = loss

    if "boundary" in inputs:
        boundary_target, valid_mask = _make_boundary_target(seg_target, ignore_index=ignore_index)
        losses["boundary"] = 0.3 * _binary_aux_loss(inputs["boundary"], boundary_target, valid_mask)

    if "centerline" in inputs and isinstance(target, dict) and "centerline" in target:
        centerline_target = target["centerline"].float().unsqueeze(1)
        valid_mask = torch.ne(seg_target, ignore_index).unsqueeze(1).float()
        centerline_target = centerline_target * valid_mask
        losses["centerline"] = centerline_loss_weight * _binary_aux_loss(
            inputs["centerline"],
            centerline_target,
            valid_mask,
        )

    if set(losses) == {"out"}:
        return losses["out"]

    if "out" in losses:
        total = losses["out"]
    else:
        out_losses = [loss for name, loss in losses.items() if name.startswith("out")]
        total = sum(out_losses) / len(out_losses)

    for name, loss in losses.items():
        if not name.startswith("out"):
            total = total + loss
    return total


def evaluate(model, data_loader, device, num_classes):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"
    with torch.no_grad():
        for image, target in metric_logger.log_every(data_loader, 100, header):
            image, target = image.to(device), _move_target_to_device(target, device)
            seg_target = _primary_target(target)
            output = model(image)
            if "out" in output:
                output = output["out"]
            else:
                output = output["out4"]

            confmat.update(seg_target.flatten(), output.argmax(1).flatten())
            dice.update(output, seg_target)

        confmat.reduce_from_all_processes()
        dice.reduce_from_all_processes()

    return confmat, dice.value.item()


def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes,
                    lr_scheduler, print_freq=10, scaler=None, foreground_weight=1.0,
                    centerline_loss_weight=0.3):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)

    if num_classes == 2:
        loss_weight = torch.as_tensor([1.0, foreground_weight], device=device)
    else:
        loss_weight = None

    for image, target in metric_logger.log_every(data_loader, print_freq, header):
        image, target = image.to(device), _move_target_to_device(target, device)
        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            output = model(image)
            loss = criterion(
                output,
                target,
                loss_weight,
                num_classes=num_classes,
                ignore_index=255,
                centerline_loss_weight=centerline_loss_weight,
            )

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        lr_scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(loss=loss.item(), lr=lr)

    return metric_logger.meters["loss"].global_avg, lr


def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
