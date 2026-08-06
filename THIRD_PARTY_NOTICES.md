# Third-party notices

VADetector Platform includes or interoperates with the following research and open-source work.

## PEL4VAD

The bundled checkpoint and the established anomaly-scoring objective originate from the ideas and
experimental setup described in **Learning Prompt-Enhanced Context Features for Weakly-Supervised
Video Anomaly Detection** by Yujiang Pu, Xiaoyu Wu, Lulu Yang, and Shengjin Wang.

- Project: <https://github.com/yujiangpu20/PEL4VAD>
- License in upstream repository: MIT

Version 2 of this repository replaces the upstream-style file layout and implementation with a typed,
device-agnostic service architecture. A checkpoint key translator preserves numerical compatibility.

## video_features

The `video_features/` extractor is based on the video feature extraction tooling by Vladimir Iashin
and Esa Rahtu. Consult the files and checkpoint notes in that directory and the upstream project for
their applicable terms.

- Project: <https://github.com/v-iashin/video_features>

## I3D and RAFT checkpoints

Pretrained weights under `video_features/models/**/checkpoints/` may have model- and dataset-specific
terms in addition to the surrounding source-code license. Verify those terms before redistribution or
commercial deployment.
