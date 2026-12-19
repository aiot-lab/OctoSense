"""HuPR mmWave ResNet-18 pose with OctoSense: dataset -> transform -> dataloader/model -> train."""

import os
import tempfile

from _neutral import harness
from _neutral.hupr_captures import iter_hupr_captures
from _neutral.t4_subset import hupr_capture_ids, hupr_frame_indices

import octosense as octo
from octosense.datasets.builtin.hupr.radar_maps import cache_radar_maps
from octosense.transforms.modalities.radar import HuPRRadarMap

T = octo.transforms


args, cfg = harness.setup("hupr_resnet18")
split = cfg["split"]

model = octo.models.load(cfg["with_model"]["id"], **cfg["with_model"]["overrides"])
initial_state_sha256 = harness.load_initial_state(
    model, args.initial_state, seed=cfg["seed"], prefix=cfg["state_dict_prefix"]
)
if split["representation"] == "raw_adc":
    options = {}
    preprocessing = [HuPRRadarMap()]
elif split["representation"] == "radar_map":
    cohort = hupr_capture_ids(split["file_indexes"])
    options = {"index_captures": [i for ids in cohort.values() for i in ids]}
    preprocessing = []
else:
    raise ValueError("Expected HuPR raw_adc or radar_map")

transform = T.compose(
    [
        *preprocessing,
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
signals = octo.datasets.load(
    "hupr",
    modalities=["mmwave"],
    variant=split["variant"],
    representation=split["representation"],
    task=split["task"],
    path=args.dataset_path,
    options=options,
)
rows = signals.metadata_rows(naming="source")
positions = hupr_frame_indices(
    [row["sample_id"] for row in rows],
    [row["scene_id"] for row in rows],
    None,
    split["file_indexes"],
    split["seed"],
)
if len(positions) != len(signals):
    signals = signals.select(positions)

cache = None
if split["representation"] == "radar_map":
    required = {rows[i]["scene_id"] for i in positions}
    archive = os.environ.get("OCTOSENSE_HUPR_MAP_ARCHIVE")
    cache = tempfile.TemporaryDirectory(
        prefix="hupr-with-", dir=os.environ.get("OCTOSENSE_LOCAL_CACHE_DIR")
    )
    with iter_hupr_captures(args.dataset_path, archive, required_ids=required) as captures:
        signals = cache_radar_maps(
            signals,
            cache.name,
            captures=captures,
            transform=transform,
            source_archive=archive,
            progress=lambda capture, done, total: print(
                f"Prepared HuPR capture {capture} ({done}/{total} frames)", flush=True
            ),
        )
    transform = None

splits = signals.split(split["scheme"])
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

if cache:
    signals.dataset.close()
    cache.cleanup()
