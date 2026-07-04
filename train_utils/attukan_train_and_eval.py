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
        return [
            _move_target_to_device(value, device)
            for value in target
        ]
    if isinstance(target, tuple):
        return tuple(
            _move_target_to_device(value, device)
            for value in target
        )
    return target


def _log_batches(metric_logger, data_loader, print_freq, header):
    try:
        len(data_loader)
    except TypeError:
        return data_loader
    return metric_logger.log_every(data_loader, print_freq, header)


def unpack_attukan_output(output):
    if not isinstance(output, (tuple, list)):
        raise ValueError(
            "AttUKAN output must be a two-item tuple or list; "
            f"received type {type(output).__name__}"
        )
    if len(output) != 2:
        raise ValueError(
            "AttUKAN output must contain two items; "
            f"received {type(output).__name__} with length {len(output)}"
        )
    return output[0], output[1]


def probability_to_two_class_scores(probability):
    if not isinstance(probability, torch.Tensor):
        raise TypeError(
            "probability must be a torch.Tensor; "
            f"received actual type {type(probability).__name__}"
        )
    if not probability.is_floating_point():
        raise TypeError(
            "probability must use a floating point dtype; "
            f"received {probability.dtype}"
        )
    if probability.ndim != 4 or probability.shape[1] != 1:
        raise ValueError(
            "probability must have shape [B, 1, H, W]; "
            f"received shape {tuple(probability.shape)}"
        )
    return torch.cat([1 - probability, probability], dim=1)


def prepare_binary_target(target, ignore_index=255):
    if isinstance(target, dict):
        target = target["mask"]
    if not isinstance(target, torch.Tensor):
        raise TypeError(
            "target must be a torch.Tensor or a dict containing 'mask'; "
            f"received actual type {type(target).__name__}"
        )
    if target.ndim == 4 and target.shape[1] == 1:
        target = target[:, 0]
    if target.ndim != 3:
        raise ValueError(
            "target must have shape [B, H, W] or [B, 1, H, W]; "
            f"received shape {tuple(target.shape)}"
        )

    valid = target.ne(ignore_index).unsqueeze(1)
    cleaned = torch.where(valid[:, 0], target, torch.zeros_like(target))
    binary = cleaned.ne(0).to(dtype=torch.float32).unsqueeze(1)
    return binary, valid


def probability_bce_loss(probability, binary_target, valid):
    probability_float = probability.float()
    epsilon = torch.finfo(probability_float.dtype).eps
    safe_probability = probability_float.clamp(
        min=epsilon,
        max=1.0 - epsilon,
    )
    target = binary_target.to(
        device=probability.device,
        dtype=probability_float.dtype,
    )
    valid_float = valid.to(
        device=probability.device,
        dtype=probability_float.dtype,
    )
    loss_map = F.binary_cross_entropy(
        safe_probability,
        target,
        reduction="none",
    )
    return (loss_map * valid_float).sum() / valid_float.sum().clamp_min(1)


def _valid_samples(valid):
    """Return which batch items contain valid pixels (PyTorch 1.13 compatible)."""
    return valid.reshape(valid.shape[0], -1).any(dim=1)


def soft_dice_loss(probability, binary_target, valid, smooth=1.0):
    probability_float = probability.float()
    valid = valid.to(device=probability.device)
    valid_float = valid.to(dtype=probability_float.dtype)
    target = binary_target.to(
        device=probability.device,
        dtype=probability_float.dtype,
    )
    prediction = probability_float * valid_float
    target = target * valid_float
    reduction_dims = (1, 2, 3)
    intersection = (prediction * target).sum(dim=reduction_dims)
    losses = 1 - (
        (2 * intersection + smooth)
        / (
            prediction.sum(dim=reduction_dims)
            + target.sum(dim=reduction_dims)
            + smooth
        )
    )
    valid_samples = _valid_samples(valid)
    if not valid_samples.any():
        return _differentiable_zero(probability_float)
    return losses[valid_samples].mean()


def soft_iou_loss(probability, binary_target, valid, eps=1e-6):
    probability_float = probability.float()
    valid = valid.to(device=probability.device)
    valid_float = valid.to(dtype=probability_float.dtype)
    target = binary_target.to(
        device=probability.device,
        dtype=probability_float.dtype,
    )
    prediction = probability_float * valid_float
    target = target * valid_float
    reduction_dims = (1, 2, 3)
    intersection = (prediction * target).sum(dim=reduction_dims)
    union = (
        prediction.sum(dim=reduction_dims)
        + target.sum(dim=reduction_dims)
        - intersection
    )
    losses = 1 - (intersection + eps) / (union + eps)
    valid_samples = _valid_samples(valid)
    if not valid_samples.any():
        return _differentiable_zero(probability_float)
    return losses[valid_samples].mean()


def _differentiable_zero(tensor):
    return torch.nan_to_num(tensor.float()).sum() * 0.0


def lpcl_loss(feature, target, valid=None, temperature=0.1):
    if valid is None:
        binary_target, valid = prepare_binary_target(target)
    else:
        if target.ndim == 3:
            binary_target = target.ne(0).to(dtype=torch.float32).unsqueeze(1)
        elif target.ndim == 4 and target.shape[1] == 1:
            binary_target = target.ne(0).to(dtype=torch.float32)
        else:
            raise ValueError(
                "LPCL target must have shape [B, H, W] or [B, 1, H, W]; "
                f"received shape {tuple(target.shape)}"
            )
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)

    feature_size = feature.shape[-2:]
    binary_target = F.interpolate(
        binary_target.to(device=feature.device, dtype=torch.float32),
        size=feature_size,
        mode="nearest",
    )
    valid = F.interpolate(
        valid.to(device=feature.device, dtype=torch.float32),
        size=feature_size,
        mode="nearest",
    ).bool()

    pixel_features = (
        feature.float()
        .permute(0, 2, 3, 1)
        .reshape(-1, feature.shape[1])
    )
    pixel_features = F.normalize(pixel_features, p=2, dim=1, eps=1e-6)
    labels = binary_target.reshape(-1)
    valid_indices = valid.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    if valid_indices.numel() < 2:
        return _differentiable_zero(feature)

    valid_features = pixel_features[valid_indices]
    valid_labels = labels[valid_indices]
    chunk_count = min(10, valid_indices.numel())
    anchor_losses = []

    for anchor_positions in torch.tensor_split(
        torch.arange(
            valid_indices.numel(),
            device=feature.device,
        ),
        chunk_count,
    ):
        anchor_features = valid_features[anchor_positions]
        logits = anchor_features @ valid_features.T / temperature
        self_mask = anchor_positions[:, None].eq(
            torch.arange(valid_indices.numel(), device=feature.device)[None, :]
        )
        candidate_mask = ~self_mask
        positive_mask = (
            valid_labels[anchor_positions, None].eq(valid_labels[None, :])
            & candidate_mask
        )
        anchors_with_positive = positive_mask.any(dim=1)
        if not anchors_with_positive.any():
            continue

        logits = logits[anchors_with_positive]
        candidate_mask = candidate_mask[anchors_with_positive]
        positive_mask = positive_mask[anchors_with_positive]
        denominator = torch.logsumexp(
            logits.masked_fill(~candidate_mask, float("-inf")),
            dim=1,
        )
        log_probability = logits - denominator[:, None]
        positive_count = positive_mask.sum(dim=1)
        losses = -(
            (log_probability * positive_mask.to(log_probability.dtype)).sum(
                dim=1
            )
            / positive_count
        )
        losses = torch.nan_to_num(
            losses,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        anchor_losses.append(losses)

    if not anchor_losses:
        return _differentiable_zero(feature)
    return torch.cat(anchor_losses).mean()


def attukan_loss(probability, cl_feature, target, ignore_index=255):
    binary_target, valid = prepare_binary_target(target, ignore_index)
    binary_target = binary_target.to(device=probability.device)
    valid = valid.to(device=probability.device)

    bce = probability_bce_loss(probability, binary_target, valid)
    dice = soft_dice_loss(probability, binary_target, valid)
    iou = soft_iou_loss(probability, binary_target, valid)
    lpcl = lpcl_loss(
        cl_feature,
        binary_target.to(device=cl_feature.device),
        valid.to(device=cl_feature.device),
    )
    total = 0.8 * bce + dice + 0.2 * iou + 0.3 * lpcl
    return total, {
        "bce": bce,
        "dice": dice,
        "iou": iou,
        "lpcl": lpcl,
    }


def evaluate_attukan(model, data_loader, device, num_classes):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"
    batch_count = 0

    with torch.no_grad():
        for image, target in _log_batches(
            metric_logger, data_loader, 100, header
        ):
            batch_count += 1
            image = image.to(device)
            target = _move_target_to_device(target, device)
            seg_target = _primary_target(target)
            probability, _ = unpack_attukan_output(model(image))
            scores = probability_to_two_class_scores(probability)

            confmat.update(
                seg_target.flatten(),
                scores.argmax(1).flatten(),
            )
            dice.update(scores, seg_target)

        if batch_count == 0:
            raise ValueError("evaluation received an empty data loader")

        confmat.reduce_from_all_processes()
        dice.reduce_from_all_processes()

    return confmat, dice.value.item()


def train_attukan_one_epoch(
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
        "lr",
        utils.SmoothedValue(window_size=1, fmt="{value:.6f}"),
    )
    header = "Epoch: [{}]".format(epoch)
    batch_count = 0

    for image, target in _log_batches(
        metric_logger, data_loader, print_freq, header
    ):
        batch_count += 1
        image = image.to(device)
        target = _move_target_to_device(target, device)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=scaler is not None,
        ):
            probability, cl_feature = unpack_attukan_output(model(image))
            loss, _ = attukan_loss(probability, cl_feature, target)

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
        raise ValueError("training received an empty data loader")

    return metric_logger.meters["loss"].global_avg, lr
