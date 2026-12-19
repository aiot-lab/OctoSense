"""HuPR mmWave UniTS pose with OctoSense: dataset -> transform -> dataloader/model -> train."""

import octosense as octo
from _neutral import harness
from octosense.transforms.modalities.radar import HuPRRadarMap

T = octo.transforms
args, cfg = harness.setup("hupr_units")
split = cfg["split"]

splits = octo.datasets.load(
    "hupr",
    modalities=["mmwave"],
    variant=split["variant"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
).split(split["scheme"])
model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
transform = T.compose(
    [
        HuPRRadarMap(),
        T.AmplitudePhase(),
        T.Rearrange("range azimuth elevation view feature -> (range azimuth) elevation view feature"),
        T.AutoAlign(
            model.get_input_contract(),
            time_axis="range_azimuth",
            flatten_axes=("elevation", "view", "feature"),
            value="identity",
        ),
    ]
)
loaders = octo.dataloaders.build(
    splits,
    transform=transform,
    batch_size=cfg["batch_size"],
    seed=cfg["seed"],
    num_workers=args.num_workers,
    drop_last=cfg["drop_last"],
)
run = octo.benchmarks.train(
    model,
    loaders,
    device=args.device,
    epochs=cfg["epochs"],
    optimizer=cfg["optimizer"],
    lr=cfg["lr"],
    weight_decay=cfg["weight_decay"],
    optimizer_params=cfg["optimizer_params"],
    loss=cfg["loss"],
    scheduler=cfg["scheduler"],
    scheduler_params=cfg["scheduler_params"],
    early_stopping=cfg["early_stopping"],
    checkpoint=cfg["checkpoint"],
)
harness.record_octosense_run(args, cfg, run)
