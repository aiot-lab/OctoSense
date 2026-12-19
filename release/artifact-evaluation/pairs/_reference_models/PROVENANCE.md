# Reference Model Provenance (`pairs/_reference_models/`)

The `without_octosense` scripts and the [initial-state generator](../_neutral/make_initial_state.py) use these standalone PyTorch models. The models do not import `octosense` or `demo.*`. Each baseline installs an [import guard](../_neutral/forbid_octosense.py) that blocks OctoSense imports.

## Module Inventory

| Module | Architecture / Factory | Upstream Source & Commit | License / Attribution Notes |
| --- | --- | --- | --- |
| `resnet18.py` | `ResNet18` / `build_resnet18` | Torchvision ResNet-18 topology (`BasicBlock`, `[2, 2, 2, 2]`), aligned with `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) and `OctoNet` (`450d39bdfe362525a3b0bdd41da8444c91b0023e`) stem/head replacement order | Torchvision ResNet-18 structure (BSD-3-Clause); standalone pure-PyTorch implementation |
| `rfcrate_stfnet.py` | `STFNet` / `STFNetClassifier` / `build_stfnet_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/stfnet.py`, adapted from Shuheng-Li `UniTS` / `STFNets` | Standalone `torch` + `torchcomplex` implementation |
| `rfcrate_rfnet.py` | `RFCRATERFNet` / `build_rfnet_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/rfnet.py`, adapted from RF-Net / `dual.py` | Standalone pure-PyTorch implementation |
| `rfcrate_units.py` | `UniTS` / `build_units_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/units.py`, adapted from Shuheng-Li `UniTS-Sensory-Time-Series-Classification` | Standalone pure-PyTorch implementation |
| `hupr_pose_models.py` | `build_hupr_resnet18` / `build_hupr_stfnet` / `build_hupr_rfnet_fixed` / `build_hupr_units` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) HuPR pose configurations (`HuPR_resnet18.yaml`, `HuPR_stfnet.yaml`, `HuPR_rfnet.yaml`, `HuPR_Units.yaml`) | Standalone pure-PyTorch implementations |
| `xrf55_resnet1d.py` | `XRF55BasicBlock` / `XRF55ResNet1D` / `build_xrf55_resnet1d` | `XRF55-repo@aiotgroup` (`6cf95821e45277ee97c55e9c68d67bc7e33962ad`) [`model/resnet1d.py`](https://github.com/aiotgroup/XRF55-repo/blob/6cf95821e45277ee97c55e9c68d67bc7e33962ad/model/resnet1d.py) (`resnet18`) | [MIT license](https://github.com/aiotgroup/XRF55-repo/blob/6cf95821e45277ee97c55e9c68d67bc7e33962ad/LICENSE), © 2024 aiotgroup, standalone pure-PyTorch implementation |

<details>
<summary>MIT license for xrf55_resnet1d.py</summary>

```text
MIT License

Copyright (c) 2024 aiotgroup

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
