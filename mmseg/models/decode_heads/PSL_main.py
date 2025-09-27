# Copyright (c) OpenMMLab. All rights reserved.

import warnings
from abc import ABCMeta, abstractmethod
import torch
import torch.nn as nn
from mmcv.runner import BaseModule, auto_fp16, force_fp32
from mmseg.core import build_pixel_sampler
from mmseg.ops import resize
from ..builder import build_loss
from ..losses import accuracy
from einops import rearrange, repeat
from lib.models.modules.contrast import momentum_update, l2_normalize, ProjectionHead
from lib.models.modules.sinkhorn import distributed_sinkhorn
import torch.distributed as dist
from lib.models.tools.module_helper import ModuleHelper
from timm.models.layers import trunc_normal_
import torch.nn.functional as F
from abc import ABC
from mmseg.utils import (collect_env, get_device, get_root_logger,
                         setup_multi_processes)
import mctorch.nn as mnn
import numpy as np
import matplotlib.pyplot as plt
import ot

def matrix_neg_half_power(A):
    U, S, V = torch.svd(A)
    S_neg_half = torch.diag(1.0 / torch.sqrt(S))
    A_neg_half = U @ S_neg_half @ V.t()

    return A_neg_half

class PSLDecodeHead(BaseModule, metaclass=ABCMeta):

    def __init__(self,
                 in_channels,
                 channels,
                 *,
                 num_classes,
                 out_channels=None,
                 threshold=None,
                 dropout_ratio=0.1,
                 num_prototype=10,
                 is_l2_norm=True,
                 is_barycenter=False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 in_index=-1,
                 input_transform=None,
                 loss_decode=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     loss_weight=1.0),
                 ignore_index=255,
                 sampler=None,
                 align_corners=False,
                 init_cfg=dict(
                     type='Normal', std=0.01, override=dict(name='conv_seg'))):
        super(PSLDecodeHead, self).__init__(init_cfg)
        self._init_inputs(in_channels, in_index, input_transform)
        self.channels = channels
        self.dropout_ratio = dropout_ratio
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.in_index = in_index
        self.is_l2_norm = is_l2_norm
        self.is_barycenter = is_barycenter

        self.ignore_index = ignore_index
        self.align_corners = align_corners
        self.device = get_device()

        self.M = ot.utils.dist0(self.channels * 4)
        self.M /= self.M.max()

        if out_channels is None:
            if num_classes == 2:
                warnings.warn('For binary segmentation, we suggest using'
                              '`out_channels = 1` to define the output'
                              'channels of segmentor, and use `threshold`'
                              'to convert seg_logist into a prediction'
                              'applying a threshold')
            out_channels = num_classes

        if out_channels != num_classes and out_channels != 1:
            raise ValueError(
                'out_channels should be equal to num_classes,'
                'except binary segmentation set out_channels == 1 and'
                f'num_classes == 2, but got out_channels={out_channels}'
                f'and num_classes={num_classes}')

        if out_channels == 1 and threshold is None:
            threshold = 0.3
            warnings.warn('threshold is not defined for binary, and defaults'
                          'to 0.3')
        self.num_classes = num_classes
        self.out_channels = out_channels
        self.threshold = threshold

        if isinstance(loss_decode, dict):
            self.loss_decode = build_loss(loss_decode)
        elif isinstance(loss_decode, (list, tuple)):
            self.loss_decode = nn.ModuleList()
            for loss in loss_decode:
                self.loss_decode.append(build_loss(loss))
        else:
            raise TypeError(f'loss_decode must be a dict or sequence of dict,\
                but got {type(loss_decode)}')

        if sampler is not None:
            self.sampler = build_pixel_sampler(sampler, context=self)
        else:
            self.sampler = None

        self.conv_seg = nn.Conv2d(channels, self.out_channels, kernel_size=1)
        if out_channels == 1:
            self.final_projection = nn.Conv2d(num_classes, self.out_channels, kernel_size=1)
        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None
        self.fp16_enabled = False
        self.gamma = 0.999
        self.num_prototype = num_prototype
        self.use_prototype = True
        self.update_prototype = True
        self.pretrain_prototype = False
        self.num_classes = 2

        in_channels = 256
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            ModuleHelper.BNReLU(in_channels, bn_type='torchsyncbn'),
            nn.Dropout2d(0.10)
        )

        self.prototypes = nn.Parameter(torch.zeros(self.num_classes, self.num_prototype, in_channels), requires_grad=True)
        self.proj_head = ProjectionHead(in_channels, in_channels)
        self.feat_norm = nn.LayerNorm(in_channels)
        self.mask_norm = nn.LayerNorm(self.num_classes)
        trunc_normal_(self.prototypes, std=0.02)

    def orthogonal_update(self, prototype, new_mean, gamma=1e-5):
        direction = prototype - new_mean 
        projection = direction - 0.5 * torch.matmul(torch.matmul(prototype, prototype.T), direction) - 0.5 * torch.matmul(torch.matmul(prototype, direction.T), prototype)
        step1 = prototype - gamma * projection
        step2 = torch.matmul((prototype + step1), matrix_neg_half_power(torch.eye(prototype.shape[1]).to(self.device) + torch.matmul(step1.T, step1)))
        return step2
    
    def prototypes_update(self, old_proto, protos_mean, S_T):
        old_proto = rearrange(old_proto, 'n k c -> c (n k)')
        protos_mean = rearrange(protos_mean, 'n k c -> c (n k)')
        evals, Q = torch.linalg.eigh(S_T)
        evals_clamped = torch.clamp(evals, min=0)
        evals_clamped = evals_clamped + 1e-6 
        Lambda_st = torch.diag(evals_clamped) 
        Lambda_st_sqrt = torch.diag(torch.sqrt(evals_clamped))
        Lambda_st_neg_half = torch.diag(torch.pow(evals_clamped, -0.5))

        old_proto_set = Lambda_st_sqrt @ Q @ old_proto
        protos_mean_set = Lambda_st_sqrt @ Q @ protos_mean
        new_proto_set = self.orthogonal_update(old_proto_set, protos_mean_set)
        new_proto = torch.pinverse(Q) @ Lambda_st_neg_half @ new_proto_set

        new_proto = rearrange(new_proto, 'c (n k) -> n k c', n=self.num_classes, k = self.num_prototype)


        if self.is_l2_norm:
            self.prototypes = mnn.Parameter(l2_normalize(new_proto),
                                       requires_grad=False)
        else:
            self.prototypes = mnn.Parameter(new_proto,
                                       requires_grad=False)

        if dist.is_available() and dist.is_initialized():
            protos = self.prototypes.data.clone()
            dist.all_reduce(protos.div_(dist.get_world_size()))
            self.prototypes = nn.Parameter(protos, requires_grad=False)

    def prototype_learning(self, _c, out_seg, gt_seg, masks):
        pred_seg = torch.max(out_seg, 1)[1]
        mask = (gt_seg == pred_seg.view(-1))
        cosine_similarity = torch.mm(_c, self.prototypes.view(-1, self.prototypes.shape[-1]).t())
        proto_logits = cosine_similarity
        proto_target = gt_seg.clone().float()
        old_proto = self.prototypes.data.clone()
        protos = self.prototypes.data.clone()
        for k in range(self.num_classes):
            init_q = masks[..., k]
            init_q = init_q[gt_seg == k, ...]
            if init_q.shape[0] == 0:
                continue
            q, indexs = distributed_sinkhorn(init_q)
            m_k = mask[gt_seg == k]
            c_k = _c[gt_seg == k, ...]
            m_k_tile = repeat(m_k, 'n -> n tile', tile=self.num_prototype)
            m_q = q * m_k_tile  # n x self.num_prototype
            c_k_tile = repeat(m_k, 'n -> n tile', tile=c_k.shape[-1])
            c_q = c_k * c_k_tile  # n x embedding_dim
            if self.is_barycenter:
                f = self.wasserstein_barycenter(c_q, m_k, indexs) # self.num_prototype x embedding_dim
            else:
                f = m_q.transpose(0, 1) @ c_q  # self.num_prototype x embedding_dim
            n = torch.sum(m_q, dim=0)
            if torch.sum(n) > 0 and self.update_prototype is True:
                f = F.normalize(f, p=2, dim=-1) # 求 L2-norm
                protos[k, n != 0, :] = f[n != 0, :]
            proto_target[gt_seg == k] = indexs.float() + (self.num_prototype * k)

        return proto_logits, proto_target, protos

    def extra_repr(self):
        """Extra repr."""
        s = f'input_transform={self.input_transform}, ' \
            f'ignore_index={self.ignore_index}, ' \
            f'align_corners={self.align_corners}'
        return s

    def _init_inputs(self, in_channels, in_index, input_transform):
        """Check and initialize input transforms.

        The in_channels, in_index and input_transform must match.
        Specifically, when input_transform is None, only single feature map
        will be selected. So in_channels and in_index must be of type int.
        When input_transform

        Args:
            in_channels (int|Sequence[int]): Input channels.
            in_index (int|Sequence[int]): Input feature index.
            input_transform (str|None): Transformation type of input features.
                Options: 'resize_concat', 'multiple_select', None.
                'resize_concat': Multiple feature maps will be resize to the
                    same size as first one and than concat together.
                    Usually used in FCN head of HRNet.
                'multiple_select': Multiple feature maps will be bundle into
                    a list and passed into decode head.
                None: Only one select feature map is allowed.
        """

        if input_transform is not None:
            assert input_transform in ['resize_concat', 'multiple_select']
        self.input_transform = input_transform
        self.in_index = in_index
        if input_transform is not None:
            assert isinstance(in_channels, (list, tuple))
            assert isinstance(in_index, (list, tuple))
            assert len(in_channels) == len(in_index)
            if input_transform == 'resize_concat':
                self.in_channels = sum(in_channels)
            else:
                self.in_channels = in_channels
        else:
            assert isinstance(in_channels, int)
            assert isinstance(in_index, int)
            self.in_channels = in_channels

    def _transform_inputs(self, inputs):
        """Transform inputs for decoder.

        Args:
            inputs (list[Tensor]): List of multi-level img features.

        Returns:
            Tensor: The transformed inputs
        """

        if self.input_transform == 'resize_concat':
            inputs = [inputs[i] for i in self.in_index]
            upsampled_inputs = [
                resize(
                    input=x,
                    size=inputs[0].shape[2:],
                    mode='bilinear',
                    align_corners=self.align_corners) for x in inputs
            ]
            inputs = torch.cat(upsampled_inputs, dim=1)
        elif self.input_transform == 'multiple_select':
            inputs = [inputs[i] for i in self.in_index]
        else:
            inputs = inputs[self.in_index]

        return inputs

    @auto_fp16()
    @abstractmethod
    def forward(self, inputs):
        """Placeholder of forward function."""
        pass
    
    def normalization(self, input_tensor):
        mean = torch.mean(input_tensor)
        std = torch.std(input_tensor)
        input_tensor_norm = (input_tensor - mean) / std
        return input_tensor_norm
    

    def find_index(self, tensor, target_value):
        mask = torch.eq(tensor, target_value)
        indices = torch.nonzero(mask).squeeze()
        return indices
    
    def cal_S_T(self, pixel_feature, proto):
        proto_ = rearrange(proto, 'c k d -> (c k) d') 
        mean_vec = torch.mean(proto_, dim=0).unsqueeze(0)
        d_i = pixel_feature - mean_vec
        S_T = torch.matmul(d_i.t(), d_i) / (pixel_feature.shape[0] - 1)
        return S_T

    
    def BES_loss(self, pixel_feature, proto, contrast_target):
        proto_ = rearrange(proto, 'c k d -> (c k) d') 
        S_T = self.cal_S_T(pixel_feature, proto)
        S_W = torch.zeros((pixel_feature.shape[1], pixel_feature.shape[1])).to(self.device)
        for i in range(self.num_prototype * 2):
            X_i = pixel_feature[contrast_target == i]
            if X_i.shape[0] < 2:
                continue
            mean_i = proto_[i]
            d_i = X_i - mean_i
            S_i = torch.matmul(d_i.t(), d_i) / (X_i.shape[0] - 1)
            S_W += S_i
        S_W = S_W / (2 * self.num_prototype)
        S_B = S_T - S_W
        temp = torch.matmul(torch.inverse(S_W), S_B)
        evals, evecs = torch.linalg.eigh(temp)
        evals, inc_idx = torch.sort(evals) 
        evecs = evecs[:, inc_idx]
        n_components = 128
        smallest_evals = evals[:n_components]  
        smallest_evals_abs = torch.abs(smallest_evals) 
        BES_loss = 1 / smallest_evals_abs.sum()
        return BES_loss


    def feat2mask(self, feats):
        c = self.cls_head(feats)
        c = self.proj_head(c)
        _c = rearrange(c, 'b c h w -> (b h w) c')
        _c = self.feat_norm(_c)
        if self.is_l2_norm:
            _c = l2_normalize(_c)
            self.prototypes.data.copy_(l2_normalize(self.prototypes))
        masks = torch.einsum('nd,kmd->nmk', _c, self.prototypes)
        out_seg = torch.amax(masks, dim=1)
        out_seg = self.mask_norm(out_seg)
        out_seg = rearrange(out_seg, "(b h w) k -> b k h w", b=feats.shape[0], h=feats.shape[2])
        if self.out_channels == 1:
            out_seg = self.final_projection(out_seg)
        return _c, masks, out_seg


    def forward_train(self, inputs, img_metas, gt_semantic_seg, train_cfg):
        """Forward function for training.
        Args:
            inputs (list[Tensor]): List of multi-level img features.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            gt_semantic_seg (Tensor): Semantic segmentation masks
                used if the architecture supports semantic segmentation task.
            train_cfg (dict): The training config.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        feats = self(inputs)
        _c, masks, out_seg = self.feat2mask(feats)
        gt_seg = F.interpolate(gt_semantic_seg.float(), size=feats.size()[2:], mode='nearest').view(-1)
        contrast_logits, contrast_target, protos_mean = self.prototype_learning(_c, out_seg, gt_seg, masks)
        preds = {'seg': out_seg, 'logits': contrast_logits, 'target': contrast_target}
        losses = self.losses(out_seg, gt_semantic_seg)
        contrast_logits = preds['logits']
        contrast_target = preds['target']
        S_T = self.cal_S_T(_c, self.prototypes)
        BES_loss = self.BES_loss(_c, self.prototypes, contrast_target)
        self.prototypes_update(self.prototypes, protos_mean, S_T)
        losses['loss_BES'] = 0.8 * BES_loss
        return losses

    def forward_test(self, inputs, img_metas, test_cfg):
        """Forward function for testing.

        Args:
            inputs (list[Tensor]): List of multi-level img features.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            test_cfg (dict): The testing config.

        Returns:
            Tensor: Output segmentation map.
        """
        feats = self(inputs)
        _c, masks, out_seg = self.feat2mask(feats)
        return out_seg

    def cls_seg(self, feat):
        """Classify each pixel."""
        if self.dropout is not None:
            feat = self.dropout(feat)
        output = self.conv_seg(feat)
        return output

    @force_fp32(apply_to=('seg_logit', ))
    def losses(self, seg_logit, seg_label):
        """Compute segmentation loss."""
        loss = dict()
        seg_logit = resize(
            input=seg_logit,
            size=seg_label.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        if self.sampler is not None:
            seg_weight = self.sampler.sample(seg_logit, seg_label)
        else:
            seg_weight = None
        seg_label = seg_label.squeeze(1)

        if not isinstance(self.loss_decode, nn.ModuleList):
            losses_decode = [self.loss_decode]
        else:
            losses_decode = self.loss_decode
        for loss_decode in losses_decode:
            if loss_decode.loss_name not in loss:
                loss[loss_decode.loss_name] = loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)
            else:
                loss[loss_decode.loss_name] += loss_decode(
                    seg_logit,
                    seg_label,
                    weight=seg_weight,
                    ignore_index=self.ignore_index)

        loss['acc_seg'] = accuracy(
            seg_logit, seg_label, ignore_index=self.ignore_index)
        return loss