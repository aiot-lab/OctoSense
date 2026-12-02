# Construct registered models

Seed PyTorch before constructing the model. Pass required dimensions as model-specific keyword arguments. An explicit `weights_id` selects registered weights.

```python
import octosense as octo

model = octo.models.load("resnet18", in_channels=3, num_classes=6)
contract = model.get_input_contract()
```

Use `models.defer` to inspect the `ModelInputContract` without constructing a network:

```python
contract = octo.models.defer("resnet18", in_channels=3, num_classes=6).get_input_contract()
```

A registered model describes the intended axes, layout, value kind and required sizes. For a model that expects BCHW, explicitly bind the sample axes before handing the result to the model:

```python
align = octo.transforms.AutoAlign(
    model,
    axis_map={"channel": ("tx", "rx"), "height": "time", "width": "subc"},
    value="magnitude",
)
```

Here the input axes are `time, subc, tx, rx` and the channel size is the product of TX and RX sizes. Check the actual dimensions before construction. Choose representation and time resizing for the task. If processing already produced real signed data, preserve it with `value="identity"`.

Other registered examples:

```python
rfnet = octo.models.load("rfnet", input_shape=(256, 90), num_classes=6)
mlp = octo.models.load("mlp", num_classes=6, adaptive_shape=(20, 13, 17))
pose = octo.models.load("resnet18", in_channels=16, target_schema={"joints": (14, 2)})
```

A custom PyTorch model can be passed directly to `pipelines.train` or `pipelines.infer`. Supply configured loaders and a transform compatible with that model's actual inputs.
