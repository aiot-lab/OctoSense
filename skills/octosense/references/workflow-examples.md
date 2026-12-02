# Work with components

1. Decode recordings with `octo.io.readers.load(reader_id).read(path)`, or load a `DatasetView` using `octo.datasets.load(dataset_id, task=task, path=data_root)`.
2. Inspect `metadata_rows()`, modality availability and overlap. Apply `view.split(scheme)` for a declared protocol, or `view.split_by_sample_ids(mapping)` for ordered IDs. Use `view.get_split(name)` to read an existing source partition.
3. Construct the model and compose transforms. With `AutoAlign`, map each target axis to its source axis or ordered source-axis group. Check values and model layout before training.
4. Pass named loaders and the model to `octo.pipelines.train`. Read the returned metrics or verify a persisted run with `octo.benchmarks.verify_run`.

## Load, prepare, and train

```python
import torch
import octosense as octo

view = octo.datasets.load("octonet", sensor="fmcw", variant="tutorial", task="activity")
splits = view.split("tutorial")
torch.manual_seed(41)
model = octo.models.load("resnet18", in_channels=20, num_classes=len(view.get_label_mapping()))
preset = octo.transforms.load("octonet/mmwave-pointcloud")
transform = octo.transforms.compose([
    *preset.transforms,
    octo.transforms.AutoAlign(
        model,
        axis_map={"channel": "channel", "height": "time", "width": "point"},
    ),
])
loaders = octo.dataloaders.build(splits, transform=transform, batch_size=2, seed=41)
run = octo.pipelines.train(
    model, loaders, device="cpu", epochs=1, checkpoint="final", output_dir="runs/octonet",
)
print(run["metrics"])
print(run["split_manifest"])
```

This example uses the public OctoNet teaching subset. Other datasets have their own selectors, supported modes and split policies. Derive the class count from the label mapping and input dimensions from the selected processing and model contract.

## Apply trained weights

The model passed to `train` holds the selected weights on return. Use it directly with the same input processing.

```python
signals = [splits["test"][index][0] for index in range(2)]
scores = octo.pipelines.infer(signals, model=model, transform=transform, batch_size=2)
```

Use `DatasetView.save_spec` and `datasets.load_spec` to replay a selected source view, and `datasets.save` to store the selected signals. Use `specs.dump_yaml` and `specs.load_yaml` for declarative settings. Keep these records alongside any checkpoint needed by a later process.
