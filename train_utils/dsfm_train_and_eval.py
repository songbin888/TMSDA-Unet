import torch
import torch.nn.functional as F

import train_utils.distributed_utils as utils


def _primary_target(target):
    return target["mask"] if isinstance(target, dict) else target


def _move_target_to_device(target, device):
    if isinstance(target, torch.Tensor):
        return target.to(device)
    if isinstance(target, dict):
        return {
            name: _move_target_to_device(value, device)
            for name, value in target.items()
        }
    if isinstance(target, list):
        return [_move_target_to_device(value, device) for value in target]
    if isinstance(target, tuple):
        return tuple(_move_target_to_device(value, device) for value in target)
    return target


def _log_batches(metric_logger, data_loader, print_freq, header):
    try:
        len(data_loader)
    except TypeError:
        return data_loader
    return metric_logger.log_every(data_loader, print_freq, header)


def unpack_dsfm_output(output):
    if not isinstance(output, (tuple, list)) or len(output) != 3:
        raise ValueError(
            "DSFM-Net must return three probabilities: (final, v1, v2)."
        )
    return output[0], output[1], output[2]


def _prepare_binary_target(target, ignore_index=255):
    target = _primary_target(target)
    if target.ndim == 4 and target.shape[1] == 1:
        target = target[:, 0]
    if target.ndim != 3:
        raise ValueError("DSFM target must have shape [B, H, W] or [B, 1, H, W].")
    valid = target.ne(ignore_index).unsqueeze(1)
    cleaned = torch.where(target.eq(ignore_index), torch.zeros_like(target), target)
    binary = cleaned.ne(0).float().unsqueeze(1)
    return binary, valid


def _masked_probability_bce(probability, target, valid):
    probability = probability.float()
    epsilon = torch.finfo(probability.dtype).eps
    probability = probability.clamp(epsilon, 1.0 - epsilon)
    target = target.to(device=probability.device, dtype=probability.dtype)
    valid = valid.to(device=probability.device, dtype=probability.dtype)
    loss = F.binary_cross_entropy(probability, target, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def dsfm_loss(output, target, ignore_index=255):
    final, v1, v2 = unpack_dsfm_output(output)
    binary_target, valid = _prepare_binary_target(target, ignore_index)
    components = {
        "final": _masked_probability_bce(final, binary_target, valid),
        "v1": _masked_probability_bce(v1, binary_target, valid),
        "v2": _masked_probability_bce(v2, binary_target, valid),
    }
    return sum(components.values()), components


def _two_class_scores(probability):
    if probability.ndim != 4 or probability.shape[1] != 1:
        raise ValueError("DSFM probability must have shape [B, 1, H, W].")
    return torch.cat((1.0 - probability, probability), dim=1)


def evaluate_dsfm(model, data_loader, device, num_classes):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)
    metric_logger = utils.MetricLogger(delimiter="  ")
    batch_count = 0

    with torch.no_grad():
        for image, target in _log_batches(metric_logger, data_loader, 100, "Test:"):
            batch_count += 1
            image = image.to(device)
            target = _move_target_to_device(target, device)
            seg_target = _primary_target(target)
            final, _, _ = unpack_dsfm_output(model(image))
            scores = _two_class_scores(final)
            confmat.update(seg_target.flatten(), scores.argmax(1).flatten())
            dice.update(scores, seg_target)

    if batch_count == 0:
        raise ValueError("DSFM evaluation received an empty data loader")
    confmat.reduce_from_all_processes()
    dice.reduce_from_all_processes()
    return confmat, dice.value.item()


def train_dsfm_one_epoch(
    model,
    optimizer,
    data_loader,
    device,
    epoch,
    lr_scheduler,
    print_freq=10,
    scaler=None,
):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        "lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    batch_count = 0
    lr = optimizer.param_groups[0]["lr"]

    for image, target in _log_batches(
        metric_logger, data_loader, print_freq, "Epoch: [{}]".format(epoch)
    ):
        batch_count += 1
        image = image.to(device)
        target = _move_target_to_device(target, device)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=scaler is not None,
        ):
            loss, _ = dsfm_loss(model(image), target)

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

    if batch_count == 0:
        raise ValueError("DSFM training received an empty data loader")
    return metric_logger.meters["loss"].global_avg, lr
