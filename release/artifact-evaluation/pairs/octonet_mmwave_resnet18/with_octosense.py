"""OctoNet mmWave ResNet-18 with OctoSense: dataset -> transform -> dataloader/model -> train."""

from _neutral import harness
from _neutral.t4_subset import subset_views

import octosense as octo
from octosense.transforms.modalities.radar import PointCloudClamp

T = octo.transforms
args, cfg = harness.setup("octonet_mmwave_resnet18")
split = cfg["split"]

splits = octo.datasets.load(
    "octonet",
    modalities=["mmwave"],
    variant=split["variant"],
    sensor=split["sensor"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
    options={
        "allow_unsafe_pickle": True,
        "subject_id_column": "user_id",
        "users": split["users"],
        "activities": split["activities"],
        "node_ids": split["node_ids"],
    },
).split(split["scheme"])
splits = subset_views(splits, cfg["dataset"], cfg["seed"])
model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
initial_state_sha256 = harness.load_initial_state(
    model, args.initial_state, seed=cfg["seed"], prefix=cfg["state_dict_prefix"]
)
transform = T.compose(
    [
        T.PrefixPadOrCrop(axis_name="time", target_length=split["target_time"]),
        T.PrefixPadOrCrop(axis_name="point", target_length=split["target_points"]),
        PointCloudClamp(bounds=((-5.0, 5.0), (0.0, 3.0), (-5.0, 5.0), (-2.0, 2.0))),
        T.AutoAlign(
            model.get_input_contract(),
            axis_map={"channel": ("node", "feature"), "height": "time", "width": "point"},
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
