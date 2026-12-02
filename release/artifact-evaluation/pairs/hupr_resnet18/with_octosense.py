"""HuPR mmWave ResNet-18 pose with OctoSense: dataset -> transform -> dataloader/model -> train."""

import os
import tempfile
from pathlib import Path

from _hupr_octosense import prepare_splits
from _neutral import harness

import octosense as octo

T = octo.transforms


args, cfg = harness.setup("hupr_resnet18")
split = cfg["split"]

model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
initial_state_sha256 = harness.load_initial_state(
    model, args.initial_state, seed=cfg["seed"], prefix=cfg["state_dict_prefix"]
)
transform = T.compose(
    [
        T.AmplitudePhase(),
        T.AutoAlign(
            model.get_input_contract(),
            axis_map={
                "channel": ("elevation", "view", "feature"),
                "height": "range",
                "width": "azimuth",
            },
            value="identity",
        ),
    ]
)
cache = tempfile.TemporaryDirectory(
    prefix="hupr-with-", dir=os.environ.get("OCTOSENSE_LOCAL_CACHE_DIR")
)
splits = prepare_splits(
    args.dataset_path,
    split,
    transform,
    tuple(cfg["input_shape"]),
    Path(cache.name),
    os.environ.get("OCTOSENSE_HUPR_MAP_ARCHIVE"),
)
loaders = octo.dataloaders.build(
    splits,
    transform=None,
    batch_size=cfg["batch_size"],
    seed=cfg["seed"],
    num_workers=args.num_workers,
    drop_last=cfg["drop_last"],
)
run = octo.pipelines.train(
    model,
    loaders,
    device=args.device,
    epochs=cfg["epochs"],
    optimizer=cfg["optimizer"],
    lr=cfg["lr"],
    weight_decay=cfg["weight_decay"],
    optimizer_params=cfg["optimizer_params"],
    loss=cfg["loss"],
    loss_params=cfg["loss_params"],
    scheduler=cfg["scheduler"],
    scheduler_params=cfg["scheduler_params"],
    early_stopping=cfg["early_stopping"],
    checkpoint=cfg["checkpoint"],
    **args.colab_train_options,
)
harness.record_octosense_run(args, cfg, run, initial_state_sha256=initial_state_sha256)

cache.cleanup()
