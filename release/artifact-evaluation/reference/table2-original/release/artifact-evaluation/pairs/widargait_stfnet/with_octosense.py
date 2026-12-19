"""WiFi Gait (WidarGait) STFNet with OctoSense: dataset -> transform -> dataloader/model -> train."""

import octosense as octo
from _neutral import harness

T = octo.transforms
args, cfg = harness.setup("widargait_stfnet")
split = cfg["split"]

splits = octo.datasets.load(
    "widargait",
    modalities=["wifi"],
    variant=split["variant"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
).split(split["scheme"])
model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
transform = T.compose(
    [
        T.SubcarrierL1Normalize(subc_axis="subc"),
        T.AdjacentRxConjugate(rx_axis="rx"),
        T.ButterworthFilter(
            axis_name="time",
            cutoff_hz=60.0,
            sample_rate=1000.0,
            order=6,
            btype="low",
            passes=2,
        ),
        T.AmplitudePhase(),
        T.CenterCropOrTailPad(axis_name="time", target_length=3000),
        T.AutoAlign(
            model.get_input_contract(),
            time_axis="time",
            flatten_axes=("subc", "feature", "rx", "tx"),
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
