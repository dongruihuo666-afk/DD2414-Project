"""Stop an extended supervised run using complete validation epochs."""

import math


PARENT_EPOCHS = 5
HISTORICAL_TRAINER = 'a31f9039f9fe3e265a503a1ffdedc03b71e361a0'


def stop_decision(validations, *, minimum_epochs, patience, min_delta, epoch_limit,
                  validation_samples):
    if not PARENT_EPOCHS < minimum_epochs <= epoch_limit or patience < 1 or not 0 < min_delta <= 1:
        raise ValueError('Invalid supervised early-stopping settings')
    if not validations:
        return None
    epochs = sorted(map(int, validations))
    if epochs != list(range(1, len(epochs) + 1)) or len(epochs) > epoch_limit:
        raise ValueError('Validation epoch history is incomplete or exceeds the configured limit')
    scores = []
    for epoch in epochs:
        row = validations[str(epoch)]
        score = row['vehicle_iou']
        if row['samples'] != validation_samples or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Early stopping requires full validation and finite Vehicle IoU')
        scores.append(score)
    if len(scores) < PARENT_EPOCHS:
        raise ValueError('Supervised parent validation history is incomplete')
    reference = max(scores[:PARENT_EPOCHS])
    stale_epochs = 0
    for score in scores[PARENT_EPOCHS:]:
        if score - reference >= min_delta:
            reference = score
            stale_epochs = 0
        else:
            stale_epochs += 1
    best_epoch = max(epochs, key=lambda epoch: scores[epoch - 1])
    reason = None
    if epochs[-1] >= minimum_epochs and stale_epochs >= patience:
        reason = 'validation_iou_plateau'
    elif epochs[-1] >= epoch_limit:
        reason = 'epoch_limit'
    return dict(validated_epoch=epochs[-1], best_epoch=best_epoch, best_vehicle_iou=scores[best_epoch - 1],
                significant_reference_iou=reference, epochs_without_significant_improvement=stale_epochs,
                stop_reason=reason)


def check_parent(payload, config, semantic_options):
    """Check the archived run matches the continued experiment before restoring."""
    original = payload['run_config']
    runtime_fields = {'epochs', 'run_dir', 'manifest', 'data_root', 'finetune_parent',
                      'finetune_parent_sha256', 'early_stop_min_epochs', 'early_stop_patience',
                      'early_stop_min_delta'}
    if any(original[key] != config[key] for key in semantic_options if key not in runtime_fields):
        raise ValueError('Parent supervised arguments differ from the continuation')
    if (original['source_code_commit'] != HISTORICAL_TRAINER or original['epochs'] != PARENT_EPOCHS
            or original['manifest_sha256'] != config['manifest_sha256']
            or original['bevcar_sha256'] != config['bevcar_sha256']
            or original['dino_weight_sha256'] != config['dino_weight_sha256']):
        raise ValueError('Unexpected supervised parent provenance')
    progress = payload['progress']
    sampler = payload['sampler']
    if (progress['epoch'] != PARENT_EPOCHS or sampler['epoch'] != PARENT_EPOCHS or sampler['position']
            or progress['update'] != PARENT_EPOCHS * math.ceil(config['train_samples'] / config['batch_size'])
            or progress['samples_seen'] != PARENT_EPOCHS * config['train_samples']
            or len(progress['validations']) != PARENT_EPOCHS):
        raise ValueError('Expected all five supervised epochs and validation metrics in the checkpoint')
    stop_decision(progress['validations'], minimum_epochs=config['early_stop_min_epochs'],
                  patience=config['early_stop_patience'], min_delta=config['early_stop_min_delta'],
                  epoch_limit=config['epochs'], validation_samples=config['val_samples'])
    return original
