#!/usr/bin/env python3
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import time
import torch.nn as nn
import torch
import logging
from opacus.grad_sample import GradSampleModule
from utils import write_pickle, get_grads_file, read_pickle
import hashlib
import os

JOB_NAME = "collect_grads"

from utils import (
    get_device,
    exp_path_base,
    setup,
    write_pickle,
    submitit_logdir,
    get_grads_file,
    slurm_partition,
)
from datasets import (
    get_dataloaders,
    ds_dict,
)
from models import get_model, model_class_dict


def apply_dp_noise(sample_grad_list, C=1, sigma=0):
    # sample_grad_list: list of sample_wise_gradients for each parameter, where each gradient has dimensionality: batch_size x param_size
    # C: L2 norm for clipping
    # sigma: stddev of noise
    batch_size = sample_grad_list[0].shape[0]
    device = sample_grad_list[0].device
    C = torch.tensor(C, device=device)
    sample_grad_clip_list = []

    with torch.no_grad():

        for b in range(batch_size):
            # concatenate grad from each parameter into a single vector
            g_b_cat = torch.cat([g[b].view(-1) for g in sample_grad_list])

            # Compute scaling factor for "clipping"
            scaling = 1 / torch.maximum(
                torch.tensor(1.0, device=device), g_b_cat.norm() / C
            )

            # scale the gradients of all the parameters using the scaling factor
            for i, g in enumerate(sample_grad_list):
                g_b_clip = g[b] * scaling
                if b == 0:
                    sample_grad_clip_list.append([g_b_clip])
                else:
                    sample_grad_clip_list[i].append(g_b_clip)

        # Compute the sum of sample-wise clipped gradients, add noise, compute mean
        grad_list_dp = []
        for g_batch_clip in sample_grad_clip_list:
            g_sum_clip = torch.sum(torch.stack(g_batch_clip, dim=0), dim=0)
            g_dp = (g_sum_clip / batch_size) + (
                torch.randn(g_sum_clip.shape, device=device) * sigma * C
            )
            grad_list_dp.append(g_dp)

    return grad_list_dp


def get_model_params(model):
    param_list = []
    for name, param in model.named_parameters():
        if "tok_emb" not in name:
            param_list.append(param)
    return param_list

import hashlib
import os
import io
from PIL import Image
import numpy as np

import hashlib
import os
import io
from PIL import Image
import numpy as np

import os
import hashlib
import numpy as np
import torch
import PIL.Image
import io
import matplotlib.pyplot as plt

def remove_ticks(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def collect_grads(args):
    batch_size_list = [4, 8, 16, 32, 64, 128, 256]
    # === Setup ===
    exp_path = f"{exp_path_base}/{args.ds}/{args.model}/grads/{args.defense}"
    logger = setup(exp_path=exp_path, log_file="collect_grad.log")
    logger.info(
        f"Collecting gradients with {args.model} model on {args.ds} with batch_sizes:"
        f" {batch_size_list} for {args.n_batch} batches"
    )
    device = get_device()
    
    # === Model ===
    load_path=f"{exp_path_base}/{args.ds}/{args.model}/model.pt"
    dataparallel = False if (args.defense == "dp") else True
    model = get_model(
        model_name=args.model,
        ds=args.ds,
        h_dim=args.h_dim,
        load_path=load_path,
        dataparallel=dataparallel,
    )
    model_type = model.model_type
    model = model.to(device)
    if args.defense == "dp":
        model = GradSampleModule(model)
    model.train()

    # Criterion
    criterion = nn.CrossEntropyLoss()

    # === Collect grads ===
    for batch_size in batch_size_list:
        logger.info(f"\nCollecting grads with batch size: {batch_size}. The data will be taken by the dataset {args.ds}")
        dl_train, dl_test = get_dataloaders(
            args.ds,
            batch_size=batch_size,
            shuffle_test=True,
            get_test_only=False,
        )
        
        data = {"x": [], "y": [], "z": [], "grad": [], "grad_clip": [], "grad_dp": []}

        count = 0
        
        if args.use_train_set:
            dl_test = dl_train
        
        for i, (x, y) in enumerate(dl_test):
            if count == args.n_batch:
                break
            #print("\n\n", y, "\n\n")
            data["x"].append(x.numpy())
            data["y"].append(y.numpy())
            model.zero_grad()
            x, y = x.to(device), y.to(device)
            if model_type == "conv" or args.ds == "imdb":
                p, z = model(x=x, return_z=True)
                data["z"].append(z.detach().cpu().numpy())
            else:
                p = model(x)
            loss = criterion(p, y)

            if args.defense == "dp":
                loss.backward()
                sample_grad_list = [p.grad_sample.detach() for p in model.parameters()]
                grad = apply_dp_noise(sample_grad_list, args.C, args.sigma)
            else:
                model_params = [p for p in model.parameters()]
                grad = torch.autograd.grad(loss, model_params)

            grad = [g.cpu().numpy() for g in grad]
            data["grad"].append(grad)
            count += 1
        # Save data
        grads_pkl_file = get_grads_file(
            args.ds, args.model, args.defense, batch_size, args.C, args.sigma
        )
        write_pickle(data, grads_pkl_file)
        logger.info(f"Done!\nData saved in {grads_pkl_file}")
        


if __name__ == "__main__":
    logger = logging.getLogger()
    start = time.time()
    parser = argparse.ArgumentParser(description="Collect Gradients")
    parser.add_argument(
        "--ds",
        type=str,
        default="imagenet",
        help="dataset",
        choices=ds_dict.keys(),
    )
    parser.add_argument("--n_embd", type=int, default=100, help="Embedding Size")

    parser.add_argument(
        "--defense",
        type=str,
        default="nodef",
        help="Defense for gradient sharing",
        choices=["nodef", "dp"],
    )
    parser.add_argument(
        "--n_batch", type=int, default=30, help="number of batches to collect gradients"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="vgg16",
        help="model name",
        choices=model_class_dict.keys(),
    )
    parser.add_argument("--h_dim", type=int, default=256, help="hidden dim")

    parser.add_argument("--submitit", action="store_true", help="submit to queue", default=False)
    parser.add_argument("--n_cpu", type=int, default=40, help="cpus per task")
    parser.add_argument("--n_gpu", type=int, default=1, help="gpus per node")

    # DP
    parser.add_argument("--C", type=float, default=1.0, help="Clipping Norm")
    parser.add_argument("--sigma", type=float, default=0.0, help="sigmal for DP noise")

    parser.add_argument(
        "--use_train_set", action="store_true", help="Use train set for collecting gradients"
    )
    args = parser.parse_args()

    
    collect_grads(args)

    end = time.time()
    runtime = end - start

    logger.info(f"\nRuntime: {runtime:.2f} s")
