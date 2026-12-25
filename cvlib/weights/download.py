"""Download third-party weights from their official sources into a local cache.

Weights are never stored in the repository. The cache lives under
``$CVLIB_HOME/weights`` (default ``~/.cvlib/weights``) and every file is checked
against its SHA256.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from cvlib.home import cvlib_home


@dataclass(frozen=True)
class WeightSource:
    name: str
    url: str
    sha256: str  # full SHA-256, or the 8+ hex-digit prefix torchvision puts in its file names
    converter: str  # key in cvlib.weights.convert.CONVERTERS
    license: str


# Official checkpoints (COCO detectors and ImageNet backbones). Add an entry
# only after checking its license.
SOURCES: dict[str, WeightSource] = {
    "sam_vit_b": WeightSource(  # labelling assistant (cvlib.assist.sam), not a graph model
        "sam_vit_b",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
        "cvlib",
        "Apache-2.0",
    ),
    "dino_vits16": WeightSource(
        "dino_vits16",
        "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth",
        "1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7",
        "dino_vit",
        "Apache-2.0",
    ),
    "dino_vits8": WeightSource(
        "dino_vits8",
        "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth",
        "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e",
        "dino_vit",
        "Apache-2.0",
    ),
    "dino_vitb16": WeightSource(
        "dino_vitb16",
        "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
        "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e",
        "dino_vit",
        "Apache-2.0",
    ),
    "dinov2_vits14": WeightSource(
        "dinov2_vits14",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        "dino_vit",
        "Apache-2.0",
    ),
    "dinov2_vitb14": WeightSource(
        "dinov2_vitb14",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
        "dino_vit",
        "Apache-2.0",
    ),
    "dinov2_vits14_reg": WeightSource(
        "dinov2_vits14_reg",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
        "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",
        "dino_vit",
        "Apache-2.0",
    ),
    "dinov2_vitb14_reg": WeightSource(
        "dinov2_vitb14_reg",
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
        "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",
        "dino_vit",
        "Apache-2.0",
    ),
    "yolox_s": WeightSource(
        "yolox_s",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
        "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",
        "yolox_official",
        "Apache-2.0",
    ),
    "yolox_nano": WeightSource(
        "yolox_nano",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
        "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b",
        "yolox_official",
        "Apache-2.0",
    ),
    "yolox_tiny": WeightSource(
        "yolox_tiny",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth",
        "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",
        "yolox_official",
        "Apache-2.0",
    ),
    "yolox_m": WeightSource(
        "yolox_m",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth",
        "60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6",
        "yolox_official",
        "Apache-2.0",
    ),
    "yolox_l": WeightSource(
        "yolox_l",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth",
        "1e6b7fa6240375370b2a8a8eab9066b3cdd43fd1d0bfa8d2027fd3a51def2917",
        "yolox_official",
        "Apache-2.0",
    ),
    "yolox_x": WeightSource(
        "yolox_x",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.pth",
        "5652330b6ae860043f091b8f550a60c10e1129f416edfdb65c259be6caf355cf",
        "yolox_official",
        "Apache-2.0",
    ),
    "rtdetr_r18vd": WeightSource(
        "rtdetr_r18vd",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
        "3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "resnet18_vd_imagenet": WeightSource(
        "resnet18_vd_imagenet",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth",
        "911a745b62e173c8f4b9af513c2ea295428cf23f1bbfe9048381500f140fd720",
        "presnet_imagenet",
        "Apache-2.0",
    ),
    "rtdetr_r34vd": WeightSource(
        "rtdetr_r34vd",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r34vd_dec4_6x_coco_from_paddle.pth",
        "fb167e502ce47ad6959bfd691225c0ddf318f7c346ae419dc1ca4c218764b578",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "rtdetr_r50vd_m": WeightSource(
        "rtdetr_r50vd_m",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_m_6x_coco_from_paddle.pth",
        "0da37b37a2fbbc74dd2b6de905612800bc8a4a06aab5475899677a5b3b812589",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "rtdetr_r50vd": WeightSource(
        "rtdetr_r50vd",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth",
        "dfaafa5a3d29958a360c35f1fad553a6f287bfae9967e8ee007e65cff21ddf45",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "rtdetr_r101vd": WeightSource(
        "rtdetr_r101vd",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r101vd_6x_coco_from_paddle.pth",
        "b60c3366d5b61cdaff466b5eb081b010a3ca05f6fa2bef0ede2ba843a3f70025",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "resnet34_vd_imagenet": WeightSource(
        "resnet34_vd_imagenet",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth",
        "4354120509368b59e0ab07e3e829e08c917012e478371830ff3a09e56d353fe9",
        "presnet_imagenet",
        "Apache-2.0",
    ),
    # torchvision (BSD-3-Clause). download.pytorch.org was unreachable when these were added, so only
    # the hash prefix from the file name is checked and the conversion has not been run on the real files.
    "fcos_r50_fpn_torchvision": WeightSource(
        "fcos_r50_fpn_torchvision",
        "https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth",
        "99b0c9b7",
        "fcos_torchvision",
        "BSD-3-Clause",
    ),
    # human keypoints (COCO-17): GluonCV's SimpleBaseline models
    "simplepose_r18_coco": WeightSource(
        "simplepose_r18_coco",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/"
        "simple_pose_resnet18_v1b-f63d42ac.zip",
        "8cc4ceecf3faf715f769dd939913a02f34155e5f4f85934704ca756335ba5710",
        "simplepose_gluon",
        "Apache-2.0",
    ),
    "simplepose_r50_coco": WeightSource(
        "simplepose_r50_coco",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/"
        "simple_pose_resnet50_v1b-e2c7b1ad.zip",
        "f5f337d001e2b083f1a15dc4c765cff558d2bc9c182c60b329d27bdc7c532d16",
        "simplepose_gluon",
        "Apache-2.0",
    ),
    # torchvision ResNet-18 (BSD-3-Clause), backbone only (the 1000-class fc is dropped) for the
    # resnet18_cls classifier. download.pytorch.org was unreachable when this was added: the conversion is
    # checked against torchvision's own model with random weights (tests/test_classification.py).
    "resnet18_imagenet_tv": WeightSource(
        "resnet18_imagenet_tv",
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd",
        "torchvision_resnet",
        "BSD-3-Clause",
    ),
    "resnet50_imagenet_tv": WeightSource(
        "resnet50_imagenet_tv",
        "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "0676ba61",
        "torchvision_resnet",
        "BSD-3-Clause",
    ),
    # ResNets of "ResNet strikes back" (Wightman et al., 2021), procedure A1, from the authors' release (timm): the
    # whole ImageNet classifier; timm uses torchvision's parameter names
    "resnet18_a1_in1k": WeightSource(
        "resnet18_a1_in1k",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth",
        "d63eafa07a6e32a39d328e364f8c9f89d671444ecc7f02aa0f7eb8882af3dd29",
        "torchvision_resnet_cls",
        "Apache-2.0",
    ),
    "resnet18_a1_in1k_backbone": WeightSource(
        "resnet18_a1_in1k_backbone",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth",
        "d63eafa07a6e32a39d328e364f8c9f89d671444ecc7f02aa0f7eb8882af3dd29",
        "torchvision_resnet",
        "Apache-2.0",
    ),
    "resnet34_a1_in1k": WeightSource(
        "resnet34_a1_in1k",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet34_a1_0-46f8f793.pth",
        "46f8f7930534e471b9a139b278896db5d11d17b8ea3fcc90ad43deed9e5e27d7",
        "torchvision_resnet_cls",
        "Apache-2.0",
    ),
    "resnet34_a1_in1k_backbone": WeightSource(
        "resnet34_a1_in1k_backbone",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet34_a1_0-46f8f793.pth",
        "46f8f7930534e471b9a139b278896db5d11d17b8ea3fcc90ad43deed9e5e27d7",
        "torchvision_resnet",
        "Apache-2.0",
    ),
    "resnet50_a1_in1k": WeightSource(
        "resnet50_a1_in1k",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
        "14fe96d1f9fb311a60490082d2077e6e60427dcfe21839ddf934cce948f72b0f",
        "torchvision_resnet_cls",
        "Apache-2.0",
    ),
    "resnet50_a1_in1k_backbone": WeightSource(
        "resnet50_a1_in1k_backbone",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
        "14fe96d1f9fb311a60490082d2077e6e60427dcfe21839ddf934cce948f72b0f",
        "torchvision_resnet",
        "Apache-2.0",
    ),
    "wide_resnet50_2_imagenet_tv": WeightSource(  # the backbone of PatchCore (hash prefix from the file name)
        "wide_resnet50_2_imagenet_tv",
        "https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth",
        "95faca4d",
        "torchvision_resnet",
        "BSD-3-Clause",
    ),
    "wide_resnet50_2_racm_in1k": WeightSource(
        "wide_resnet50_2_racm_in1k",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth",
        "8234f177589d8239cc335ec7f23d69c8c7a323f9a0ba0f9df830ccb66a6f83fa",
        "torchvision_resnet",
        "Apache-2.0",
    ),
    "midas_v21_small": WeightSource(  # monocular depth, mixed-dataset training of the MiDaS paper
        "midas_v21_small",
        "https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt",
        "70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca",
        "midas_small",
        "MIT",
    ),
    "raft_things": WeightSource(  # optical flow, FlyingChairs then FlyingThings3D (mirror of the authors' file)
        "raft_things",
        "https://github.com/hmorimitsu/ptlflow/releases/download/weights1/raft-things-802bbcfd.ckpt",
        "802bbcfd4d903f57e1109f2d7ff367194672da392cfb27feb7381f6bceb86d6b",
        "raft",
        "BSD-3-Clause",
    ),
    "r2plus1d_r18_k400": WeightSource(  # video classification, Kinetics-400
        "r2plus1d_r18_k400",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/r2plus1d_resnet18_kinetics400-5a14d1f9.zip",
        "57d17782a94fe8f2c039bb2114e20673d451d6d738eacc9a44b8dc0e67f5a1f0",
        "r2plus1d_gluon",
        "Apache-2.0",
    ),
    "stcn": WeightSource(  # video object segmentation, static images then DAVIS and YouTube-VOS
        "stcn",
        "https://github.com/hkchengrex/STCN/releases/download/1.0/stcn.pth",
        "b3023459bb3c61c622d486d66f80701cdfdf0da4d113d16ec86b02146734bb12",
        "stcn",
        "MIT",
    ),
    "craft_mlt_25k": WeightSource(  # text detection, the authors' general model
        "craft_mlt_25k",
        "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip",
        "8dc6a1c703a89ed56308ef742d26ebd45c656248cbbbda6e7fe60e569f873e65",
        "craft",
        "MIT",
    ),
    "crnn_english_g2": WeightSource(  # text recognition: English, digits and punctuation
        "crnn_english_g2",
        "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip",
        "1b5eaebf1c062de6205560c97ffcfa8dc0e6f413c340e8adc5cfc57e159f61ff",
        "crnn_easyocr",
        "Apache-2.0",
    ),
    "resnet101_a1_in1k": WeightSource(
        "resnet101_a1_in1k",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet101_a1_0-cdcb52a9.pth",
        "cdcb52a9df09a641606696e5520e4fbbe8256ee4983d8b4dd1a1ef87a9b8846f",
        "torchvision_resnet_cls",
        "Apache-2.0",
    ),
    "resnet101_a1_in1k_backbone": WeightSource(
        "resnet101_a1_in1k_backbone",
        "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet101_a1_0-cdcb52a9.pth",
        "cdcb52a9df09a641606696e5520e4fbbe8256ee4983d8b4dd1a1ef87a9b8846f",
        "torchvision_resnet",
        "Apache-2.0",
    ),
    # GluonCV Mask R-CNN (He et al., 2017)
    "mask_rcnn_r50_fpn_coco": WeightSource(
        "mask_rcnn_r50_fpn_coco",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/mask_rcnn_fpn_resnet50_v1b_coco-1364d0af.zip",
        "d424bbcf37140d69f3592f6daf5e47d8d2d75c7c61245fd7e6a87f253569990c",
        "mask_rcnn_gluon",
        "Apache-2.0",
    ),
    # GluonCV semantic segmenters: DeepLabV3 (Chen et al., 2017) and FCN (Long et al., 2015) on dilated ResNets
    "deeplabv3_r101_voc": WeightSource(
        "deeplabv3_r101_voc",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/deeplab_resnet101_voc-311ed22c.zip",
        "bfd086b9f7f8ef63ff16d4663be4665eade757ce513a5dbe68b6c3591489ac87",
        "segmenter_gluon",
        "Apache-2.0",
    ),
    "deeplabv3_r50_ade20k": WeightSource(
        "deeplabv3_r50_ade20k",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/deeplab_resnet50_ade-c7789b23.zip",
        "13fe18b6108e47dbd7e66c26951864a6886741b25e25415d53ff3dc44a2c138d",
        "segmenter_gluon",
        "Apache-2.0",
    ),
    "fcn_r101_voc": WeightSource(
        "fcn_r101_voc",
        "https://apache-mxnet.s3-accelerate.dualstack.amazonaws.com/gluon/models/fcn_resnet101_voc-12c2b9b3.zip",
        "eb115d816c9374d49ae24a0ce8b1a80830f644468844d9df56b6cf32fd239636",
        "segmenter_gluon",
        "Apache-2.0",
    ),
    # MMDetection RTMDet (Apache-2.0). download.openmmlab.com was unreachable when these were added: only the
    # hash prefix from the file name is checked and the conversion has not been run on the real files.
    "rtmdet_tiny": WeightSource(
        "rtmdet_tiny",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth",
        "78e30dcc",
        "rtmdet_official",
        "Apache-2.0",
    ),
    "rtmdet_s": WeightSource(
        "rtmdet_s",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth",
        "387a891e",
        "rtmdet_official",
        "Apache-2.0",
    ),
    "rtmdet_m": WeightSource(
        "rtmdet_m",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth",
        "229f527c",
        "rtmdet_official",
        "Apache-2.0",
    ),
    "rtmdet_l": WeightSource(
        "rtmdet_l",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth",
        "5a0be7c4",
        "rtmdet_official",
        "Apache-2.0",
    ),
    "rtmdet_x": WeightSource(
        "rtmdet_x",
        "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth",
        "cc79b9ae",
        "rtmdet_official",
        "Apache-2.0",
    ),
    "resnet50_vd_imagenet": WeightSource(
        "resnet50_vd_imagenet",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth",
        "641dc59835d5228e6013ac45acb633592ec825144fb3d78055bc07699f404353",
        "presnet_imagenet",
        "Apache-2.0",
    ),
    "resnet101_vd_imagenet": WeightSource(
        "resnet101_vd_imagenet",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth",
        "3683aca21d46f3a78de3171ee8f0497a9b1b4cd139a254e81b3d5bf579a0ff78",
        "presnet_imagenet",
        "Apache-2.0",
    ),
    "dfine_n": WeightSource(
        "dfine_n",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth",
        "41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c",
        "dfine_official",
        "Apache-2.0",
    ),
    "dfine_s": WeightSource(
        "dfine_s",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_s_coco.pth",
        "48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89",
        "dfine_official",
        "Apache-2.0",
    ),
    "dfine_m": WeightSource(
        "dfine_m",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_coco.pth",
        "b44a7586bf490858c7b8bce9e44bd025cb88724df9a07a8deb3ae1c12e608195",
        "dfine_official",
        "Apache-2.0",
    ),
    "dfine_l": WeightSource(
        "dfine_l",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_coco.pth",
        "f1d76b20c06610e03fa833ac9524337635e5e74204f22f4f8721174f19303d78",
        "dfine_official",
        "Apache-2.0",
    ),
    "dfine_x": WeightSource(
        "dfine_x",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_x_coco.pth",
        "9a82252f2d0426b2c24e99905c36c33a4ea850f247c247bda76fb5f76daea123",
        "dfine_official",
        "Apache-2.0",
    ),
    "hgnetv2_b0_imagenet": WeightSource(
        "hgnetv2_b0_imagenet",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B0_stage1.pth",
        "70a372e8cbc59b34c5da2943261ecb633faf304a58e7e05461a27bd8d8b7f3d1",
        "hgnetv2_imagenet",
        "Apache-2.0",
    ),
    "hgnetv2_b2_imagenet": WeightSource(
        "hgnetv2_b2_imagenet",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B2_stage1.pth",
        "41272985db6136ac11732b246c7ea794dcc203d0a8cbc463152c840b9d9f22d1",
        "hgnetv2_imagenet",
        "Apache-2.0",
    ),
    "hgnetv2_b4_imagenet": WeightSource(
        "hgnetv2_b4_imagenet",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B4_stage1.pth",
        "a72ad8d32902c90f5fa07f642034955d0ed9149c46d4d97f0e2ec36344d24bea",
        "hgnetv2_imagenet",
        "Apache-2.0",
    ),
    "hgnetv2_b5_imagenet": WeightSource(
        "hgnetv2_b5_imagenet",
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B5_stage1.pth",
        "812d5cde50e415abfb1ea1dd27121fa4f861522a327e48033a3cea8d604b3545",
        "hgnetv2_imagenet",
        "Apache-2.0",
    ),
    "lpips_alex_backbone": WeightSource(  # for the metric LPIPS (cvlib.scene.image_metrics), not a graph model
        "lpips_alex_backbone",
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "7be5be79",
        "cvlib",
        "BSD-3-Clause",
    ),
    "lpips_vgg_backbone": WeightSource(  # for the metric LPIPS (cvlib.scene.image_metrics), not a graph model
        "lpips_vgg_backbone",
        "https://download.pytorch.org/models/vgg16-397923af.pth",
        "397923af",
        "cvlib",
        "BSD-3-Clause",
    ),
    "lpips_alex_linear": WeightSource(
        "lpips_alex_linear",
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
        "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
        "cvlib",
        "BSD-2-Clause",
    ),
    "lpips_vgg_linear": WeightSource(
        "lpips_vgg_linear",
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth",
        "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
        "cvlib",
        "BSD-2-Clause",
    ),
}


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_ok(digest: str, expected: str) -> bool:
    """Full SHA-256 match, or a prefix match for hashes taken from torchvision file names (>= 8 digits)."""
    if len(expected) < 8:
        raise ValueError(f"expected hash '{expected}' is too short")
    return digest == expected if len(expected) == 64 else digest.startswith(expected)


def fetch(name: str, cache_dir: Path | None = None) -> Path:
    """Return the local path of weight ``name``, downloading it if needed."""
    src = SOURCES[name]
    cache = cache_dir or cvlib_home() / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / Path(src.url).name
    if dest.exists() and _hash_ok(sha256sum(dest), src.sha256):
        return dest
    fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
    os.close(fd)
    try:
        try:
            with urllib.request.urlopen(src.url, timeout=60) as r, open(tmp, "wb") as f:  # seconds without an answer
                shutil.copyfileobj(r, f)
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as e:
            why = getattr(e, "reason", e)
            raise ConnectionError(f"cannot download the weights {name} from {src.url} ({why}). Without internet "
                                  f"access, download that file elsewhere and put it into {cache}") from None
        digest = sha256sum(Path(tmp))
        if not _hash_ok(digest, src.sha256):
            raise RuntimeError(f"checksum mismatch for {name}: expected {src.sha256}, got {digest}")
        try:
            os.replace(tmp, dest)
        except PermissionError:  # Windows: another process fetched the same weights and is reading them
            if not (dest.exists() and _hash_ok(sha256sum(dest), src.sha256)):
                raise
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest
