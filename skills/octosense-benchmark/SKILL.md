---
name: octosense-benchmark
description: "Train and evaluate initialized PyTorch models with explicit split loaders, then inspect run results."
---

# OctoSense benchmark

Use a view's declared split or specify its members by sample ID. Build the model and processing before training. For the public OctoNet teaching subset, the following runs one CPU epoch:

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
verified = octo.benchmarks.verify_run(run["manifest_path"])
```

Use a fresh run directory for each persisted run. Omit `output_dir` for in-memory results. Read individual split counts and scores from `run["metrics"]`, timing from `run["timing"]` and ordered sample IDs from `run["split_manifest"]["splits"][name]["sample_ids"]`. With native PyTorch loaders, sample IDs may be unavailable. Keep experiment seed, actual membership, weights policy and preprocessing in the comparison record.

`checkpoint="best"` selects the minimum validation loss and needs a scoreable `val` split, as does early stopping. For pose training with `loss="bone_loss"`, pass the protocol's bones in `loss_params`. Use the checkpoint named in `verified["run_manifest"]["artifact_paths"]["checkpoint"]` to restore weights.

For inference, pass an initialized or restored model, a compatible transform and the inputs to `octo.pipelines.infer(inputs, model=model, transform=transform, batch_size=2)`. Use the installed CLI `octosense export-spec --spec <path>` to inspect normalized YAML or JSON benchmark configuration.
