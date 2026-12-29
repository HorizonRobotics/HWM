# Notice

HWM

Copyright 2026 Beijing Horizon Information Technology Co., Ltd.

Except for third-party materials, the contents of this repository are licensed
under the [Apache License 2.0](LICENSE). Third-party materials retain their own
copyright notices and terms. For separately distributed model weights,
datasets, simulators and robot assets, consult the terms of each release.

## Third-party notices

### Component index

The links below lead to the applicable license texts. Benchmark paths are
relative to `examples/benchmarks/`. Software licenses do not automatically
cover the robot assets used by a benchmark.

| Component | Copyright holder or distributor | HWM use | License |
| --- | --- | --- | --- |
| Qwen3.5-2B and Qwen3.5-2B-Base | Alibaba Cloud | Vision-language model lineage | [Apache 2.0](#model-component-licenses) |
| RynnBrain1.1-2B | Alibaba DAMO Academy | Encoder and planner initialization | [Apache 2.0](#model-component-licenses) |
| Wan2.2-TI2V-5B | Wan-AI | Frozen video autoencoder | [Apache 2.0](#model-component-licenses) |
| Flash Linear Attention | Songlin Yang, Yu Zhang and Zhiyuan Li (see version-specific credits) | `hwm/models/dit/blocks.py` | [MIT](#flash-linear-attention) |
| FastWAM | The FastWAM Authors | DiT reference for `hwm/models/dit/` | [MIT](#fastwam-and-vpp2) |
| VPP2 | The FastWAM Authors | `robodojo/dataset.py` | [MIT](#fastwam-and-vpp2) |
| Bench2Dex | Bench2Dex contributors | `bench2dex/eval.py` | [MIT](#bench2dex) (code) |
| RoboDojo | RoboDojo Contributors | `robodojo/ik.py` | [MIT](#robodojo) |
| DexJoCo / Allegro | Dexjoco contributors / SimLab | `dexjoco/eval.py` and `dexjoco/assets/allegro_*.urdf` | [MIT](#dexjoco) / [BSD-2-Clause](#simlab-allegro) |
| HandsOn / Wuji Hand 1 | HandsOn contributors / Wuji Technology | `handson/assets/wuji_*.urdf` and `aperture.json` | [MIT](#handson) / [MIT](#wuji-technology) |
| RoboTwin | Tianxing Chen (陈天行) | `robotwin/assets/aloha.urdf` and `kinematics.json` | [MIT](#robotwin) (software only) |
| Mind2Act World | Mind2Act World Contributors | `mind2act/assets/x5-link6.json` | [MIT](#mind2act-world) (software only) |

### Model components

Upstream component licenses do not, by themselves, determine the license
of a complete HWM checkpoint. Consult the relevant model release for
terms that apply to its weights.

#### Vision-language encoder and planner

The HWM team initialized the HWM-0 understanding branch from
[RynnBrain1.1-2B](https://huggingface.co/Alibaba-DAMO-Academy/RynnBrain1.1-2B)
by Alibaba DAMO Academy. RynnBrain1.1-2B builds on the Qwen team's
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), which in turn builds on
[Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base).
These upstream models are licensed under [Apache 2.0](#model-component-licenses).
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/LICENSE):
Copyright 2026 Alibaba Cloud.

As described in [Section 3.3 of the HWM-0 Technical Report](https://arxiv.org/html/2612.24933#S3.SS3),
the HWM team fine-tuned the vision-language model on embodied tasks.
HWM-0 also adapted the tokenizer and resized the token embeddings. The
resulting encoder provides frozen features for video and action prediction.
The standard RoboDojo recipe further trains a separate planner to predict
subtasks from visual history and adds projections from six planner layers
to the video branch.

#### Video autoencoder

The frozen video autoencoder (VAE) in the standard HWM-0 benchmark models
comes from the Wan team's
[Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635/vae),
released under the [Apache License 2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/b8fff7315c768468a5333511427288870b2e9635/README.md).
See the [model component licenses](#model-component-licenses) below.

### Model code

- **Flash Linear Attention (FLA):** The explicit gated path in
  `hwm/models/dit/blocks.py` adapts
  [GatedDeltaNet.forward](https://github.com/fla-org/flash-linear-attention/blob/v0.3.2/fla/layers/gated_deltanet.py#L267)
  (Copyright (c) 2023-2025, Songlin Yang, Yu Zhang).
  See the [FLA licenses](#flash-linear-attention).
- **FastWAM:** The DiT implementation in `hwm/models/dit/` (`attention.py`,
  `blocks.py` and `dit.py`) draws on the
  [Wan video DiT reference](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/wan_video_dit.py).
  See the [FastWAM and VPP2 license](#fastwam-and-vpp2).

### Benchmark examples in the source repository

Each `assets/` path below is relative to its benchmark directory.

- **Bench2Dex:** The asset path wrapper in `examples/benchmarks/bench2dex/eval.py`
  follows the recursive traversal in
  [Bench2Dex's resolve_sample_paths](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/build/generalization.py#L1074).
  See the [Bench2Dex MIT license](#bench2dex) (`assets/LICENSE.bench2dex`).
  The [robot assets](https://huggingface.co/datasets/Bench2Dex/Assets/tree/bf65215f844d1fca30750e4cc70d7266650abf0a)
  are distributed separately. The Bench2Dex code license does not establish
  rights to use or redistribute those assets.
- **RoboDojo:** The critical-phase sampling logic in
  `examples/benchmarks/robodojo/dataset.py` is adapted from
  [VPP2](https://github.com/roboterax/video-prediction-policy-2/blob/ed398648fac3a0d7fb1e1eb9179db9d71cf326de/src/vpp2/datasets/lerobot/critical_phase_sampling.py).
  See the [FastWAM and VPP2 license](#fastwam-and-vpp2) below.
  For evaluation, `examples/benchmarks/robodojo/ik.py` adapts the target pose
  transformation and solver invocation from
  [RoboDojo's solve_ik_to_joint](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/env/planner_manager/curobo_planner.py#L339).
  HWM adds candidate selection, joint limits and trajectory checks.
  See the [RoboDojo MIT license](#robodojo).
- **DexJoCo:** The two Allegro URDFs contain kinematic excerpts from
  [DexJoCo's Panda/Allegro models](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco/sim/envs/xmls).
  The `click_mouse` startup target and 30-step alignment in
  `examples/benchmarks/dexjoco/eval.py` follow the
  [official DexJoCo evaluation client](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py#L312).
  See the [DexJoCo MIT license](#dexjoco) (`assets/LICENSE.dexjoco`)
  and [SimLab's BSD-2-Clause license for Allegro](#simlab-allegro) (`assets/LICENSE.wonik_allegro`).
- **HandsOn:** The Wuji URDFs and aperture data use the Wuji Hand 1
  [descriptions adapted by HandsOn](https://github.com/TsinghuaC3I/HandsOn/blob/be2b59aad016869e8cede1f485d64e3c2d191685/handson/handson/assets/robots/wuji1/SOURCE.json).
  See the [HandsOn MIT license and notice](#handson) (`assets/LICENSE.handson`)
  and [Wuji Technology MIT license](#wuji-technology) (`assets/LICENSE.wuji-description`).
- **RoboTwin:** `examples/benchmarks/robotwin/assets/aloha.urdf` is a
  kinematics-only extract of the
  [HWM-0-RoboTwin robot description](https://huggingface.co/HorizonRobotics/HWM-0-RoboTwin/blob/048ff8e5c46e958fca1e6d93554d0869bca75978/robot/aloha.urdf).
  The arm joint indices, end links and base-to-camera calibration in
  `assets/kinematics.json` come from the `robotwin` section of that release's
  [config.json](https://huggingface.co/HorizonRobotics/HWM-0-RoboTwin/blob/048ff8e5c46e958fca1e6d93554d0869bca75978/config.json).
  Neither HWM's Apache license nor the [RoboTwin software license](#robotwin)
  grants additional rights to these robot assets.
- **Mind2Act:** `examples/benchmarks/mind2act/assets/x5-link6.json` contains
  kinematic parameters for the ARX X5 arm. See the
  [Mind2Act X5 source and asset notices](https://github.com/Mind2Act-Benchmark/Mind2Act_World/blob/04f838e8d90ae08c55eab45d7b219b707a7d2895/THIRD_PARTY.md).
  The [Mind2Act World MIT license](#mind2act-world) covers the project's own
  contributions. The upstream X5 snapshot grants no additional redistribution
  rights.

## Third-party license texts

These texts apply to the components identified above. References to a
repository or file within a quoted license or notice refer to the upstream
project.

### Flash Linear Attention

[FLA v0.3.2](https://github.com/fla-org/flash-linear-attention/blob/v0.3.2/LICENSE), the reference for the gated path:

```text
MIT License

Copyright (c) 2023-2025 Songlin Yang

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

[FLA v0.5.1](https://github.com/fla-org/flash-linear-attention/blob/v0.5.1/LICENSE), the separately installed runtime library:

```text
MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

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

### FastWAM and VPP2

```text
MIT License

Copyright (c) 2026 The FastWAM Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

Except for third-party code and files that retain their original license
headers, this repository is released under the MIT License.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Bench2Dex

```text
MIT License

Copyright (c) 2026 Bench2Dex contributors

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

### RoboDojo

[RoboDojo software license](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/LICENSE):

```text
MIT License

Copyright (c) 2026 RoboDojo Contributors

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

### DexJoCo

```text
MIT License

Copyright (c) 2026 Dexjoco contributors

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

### SimLab Allegro

```text
Copyright (c) 2016, SimLab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### HandsOn

```text
MIT License

Copyright (c) 2026 HandsOn contributors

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

From the [HandsOn NOTICE](https://github.com/TsinghuaC3I/HandsOn/blob/be2b59aad016869e8cede1f485d64e3c2d191685/NOTICE) (applicable excerpts):

```text
HandsOn
======

Copyright (c) 2026 HandsOn contributors.  Released under the MIT License; see
LICENSE.

Robot descriptions
  Third-party arm and hand descriptions retain their own licenses and notices.
  Exact models, pinned source repositories, modifications and known provenance
  gaps are documented in docs/robot-assets.md and per-model SOURCE.json files
  under handson/handson/assets/robots/. Citation entries are in
  docs/robot-assets.bib. These assets are not relicensed by the repository MIT
  license.
```

### Wuji Technology

```text
MIT License

Copyright (c) 2025 Wuji Technology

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

### Mind2Act World

```text
MIT License

Copyright (c) 2026 Mind2Act World Contributors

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

From [Mind2Act World’s source and dependency notices](https://github.com/Mind2Act-Benchmark/Mind2Act_World/blob/04f838e8d90ae08c55eab45d7b219b707a7d2895/THIRD_PARTY.md) (X5 excerpt):

```text
The shared X5 profile and reduced initializer/command conventions derive from
source_id `legacy-main-ff484f2-x5-official`: commit
`ff484f26cfefe267b9b769b52b479d945fb742f4`, `engine/mind2act_env/robots/`,
including the `profiles/official_uniform` profile and shared `x5_runtime.py`.
The neighbouring compatibility loaders and task dispatch wrappers were excluded.
Original maintainer: Mind2Act benchmark contributors. Underlying official X5
code revision: `726e9aabfaa642203722eb126f5eaf0f37f3e1ad`; assets revision:
`35efbc7dedfdbeeb6e95fb749bd885d73d483e41` (profile records asset digests).
No robot assets or training trajectories are included.

The source snapshot does not provide an additional redistribution licence.
Confirm applicable permissions and retain upstream notices.
```

### RoboTwin

[RoboTwin software license](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/LICENSE):

```text
MIT License

Copyright (c) 2025 Tianxing Chen (陈天行)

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

### Model component licenses

The following Apache License, Version 2.0 applies to these upstream components:

- Qwen3.5-2B and Qwen3.5-2B-Base — Copyright 2026 Alibaba Cloud
- RynnBrain1.1-2B — as distributed by Alibaba DAMO Academy
- Wan2.2-TI2V-5B video autoencoder (VAE) — as distributed by Wan-AI

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
