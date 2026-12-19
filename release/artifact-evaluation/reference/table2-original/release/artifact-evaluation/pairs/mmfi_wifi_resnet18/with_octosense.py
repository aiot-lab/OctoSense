"""MM-Fi Wi-Fi ResNet-18 with OctoSense: dataset -> transform -> dataloader/model -> train."""

import octosense as octo
from _neutral import harness

T = octo.transforms
args, cfg = harness.setup("mmfi_wifi_resnet18")
split = cfg["split"]

splits = octo.datasets.load(
    "mmfi",
    modalities=["wifi"],
    variant=split["variant"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
).split(split["scheme"])
model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
transform = T.compose(
    [
        T.AutoAlign(
            model.get_input_contract(),
            channel_axes=("rx",),
            height_axis="subc",
            width_axis="time",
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
    loss_params=cfg["loss_params"],
    scheduler=cfg["scheduler"],
    scheduler_params=cfg["scheduler_params"],
    early_stopping=cfg["early_stopping"],
    checkpoint=cfg["checkpoint"],
)
harness.record_octosense_run(args, cfg, run)
