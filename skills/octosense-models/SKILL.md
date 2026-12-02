---
name: octosense-models
description: "Required contract for registered model construction, input contracts and execution."
---
# Models contract

```python
import octosense as octo
model = octo.models.load(model_id, in_channels=channels, num_classes=classes, weights_id=None)
contract = model.get_input_contract()
```

Provide required dimensions to construct a module. Use models.defer to inspect a contract without allocating weights.
Inspect contract.axes, fixed_sizes and layout; validate the returned transform axes
and sizes before passing the actual tensor. The ResNet wrapper delegates forward
to its torchvision model; it does not automatically align axes. Use the returned
module for ordinary .to(device), .train(), .eval(), parameters() and forward calls.
None weights means no pretrained weights. Seed before construction for reproducibility.
ResNet constructs stock torchvision, then replaces input convolution, then classifier;
its state_dict keys have a model. prefix. Do not infer initialization equivalence
from architecture alone. AutoAlign may project values: preserve signed normalized
inputs explicitly instead of applying an implicit magnitude conversion.
[Loading models and using contracts](references/model-loading.md).
