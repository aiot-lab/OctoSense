# Reference Model Provenance (`pairs/_reference_models/`)

This directory holds standalone PyTorch reference implementations used exclusively by the `without_octosense` arms and the neutral initial-state generator (`pairs/_neutral/make_initial_state.py`). Every module here is strictly isolated from `octosense` and `demo.*` (enforced by `tests/artifact_evaluation/test_pair_purity.py`).

## Authorship & Redistribution Approval

- **RF-CRATE / RF-CRATE-V2 upstream code** (`RF-CRATE-V2@Zhang-xie`, commit `eba3d961e01d4945f17da3e5bb620b60fb269ea6`; `RF-CRATE@aiot-lab`, commit `8713663`): Zhang Xie is a co-author of the OctoSense system and paper. Direct bundling of the upstream reference model architectures inside `pairs/_reference_models/` for Artifact Evaluation reproduction is explicitly approved by the authors (2026-11-28).
- Third-party model foundations (e.g., torchvision ResNet-18, STFNets, UniTS, RF-Net, XRF55 ResNet1D) retain their original upstream attribution below.

## Module Inventory

| Module | Architecture / Factory | Upstream Source & Commit | License / Attribution Notes |
| --- | --- | --- | --- |
| `resnet18.py` | `ResNet18` / `build_resnet18` | Torchvision ResNet-18 topology (`BasicBlock`, `[2, 2, 2, 2]`), aligned with `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) and `OctoNet` (`450d39bdfe362525a3b0bdd41da8444c91b0023e`) stem/head replacement order | Torchvision ResNet-18 structure (BSD-3-Clause); standalone pure-PyTorch implementation |
| `rfcrate_stfnet.py` | `STFNet` / `STFNetClassifier` / `build_stfnet_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/stfnet.py`, adapted from Shuheng-Li `UniTS` / `STFNets` | Bundled with OctoSense co-author approval (Zhang Xie); standalone `torch` + `torchcomplex` implementation |
| `rfcrate_rfnet.py` | `RFCRATERFNet` / `build_rfnet_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/rfnet.py`, adapted from RF-Net / `dual.py` | Bundled with OctoSense co-author approval (Zhang Xie); standalone pure-PyTorch implementation |
| `rfcrate_units.py` | `UniTS` / `build_units_classifier` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) `Models/units.py`, adapted from Shuheng-Li `UniTS-Sensory-Time-Series-Classification` | Bundled with OctoSense co-author approval (Zhang Xie); standalone pure-PyTorch implementation |
| `hupr_pose_models.py` | `build_hupr_resnet18` / `build_hupr_stfnet` / `build_hupr_rfnet_fixed` / `build_hupr_units` | `RF-CRATE-V2@Zhang-xie` (`eba3d961e01d4945f17da3e5bb620b60fb269ea6`) HuPR pose configurations (`HuPR_resnet18.yaml`, `HuPR_stfnet.yaml`, `HuPR_rfnet.yaml`, `HuPR_Units.yaml`) | Bundled with OctoSense co-author approval (Zhang Xie); standalone pure-PyTorch implementations |
| `xrf55_resnet1d.py` | `XRF55BasicBlock` / `XRF55ResNet1D` / `build_xrf55_resnet1d` | `XRF55-repo@aiotgroup` (`6cf95821e45277ee97c55e9c68d67bc7e33962ad`) `model/resnet1d.py` (`resnet18`) | [MIT license](https://github.com/aiotgroup/XRF55-repo/blob/6cf95821e45277ee97c55e9c68d67bc7e33962ad/LICENSE), © 2024 aiotgroup, standalone pure-PyTorch implementation |
