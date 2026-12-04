"""WiFi Gait (WidarGait) UniTS with OctoSense: dataset -> transform -> dataloader/model -> train."""

from _neutral import harness
from _neutral.t4_subset import subset_views

import octosense as octo

T = octo.transforms
args, cfg = harness.setup("widargait_units")
split = cfg["split"]

splits = octo.datasets.load(
    "widargait",
    modalities=["wifi"],
    variant=split["variant"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
).split(split["scheme"])
splits = subset_views(splits, cfg["dataset"], cfg["seed"])
model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
initial_state_sha256 = harness.load_initial_state(
    model, args.initial_state, seed=cfg["seed"], prefix=cfg["state_dict_prefix"]
)
transform = T.compose(
    [
        T.AssumeNominalRate(axis_name="time", rate_hz=1000.0),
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
            axis_map={"time": "time", "feature": ("subc", "feature", "rx", "tx")},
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
