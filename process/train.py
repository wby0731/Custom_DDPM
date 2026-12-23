import time
import torch
import pathlib
import torch.utils.data
import typing as T
import numpy as np
import data.dataset as dst

import utils.help_func as ut_help

from model.unet import UNetModel
from model.utils import create_gaussian_diffusion
from data.dataset import MNIST, Cifar10
from utils.help_func import calculate_parameter_size, get_logger
from utils.resample import create_named_schedule_sampler, LossAwareSampler


def train(args: T.Any):
    dataset_name: str = args.dataset_name
    dataset_path: str | pathlib.Path = args.dataset_path

    model_param_path: str | pathlib.Path = args.model_param_path
    model_name: str = args.model_name

    model_mean_type: str = args.model_mean_type
    model_var_type: str = args.model_var_type

    diffusion_model = args.diffusion_model_name
    model_channels = args.model_channels
    num_channels_multi = [int(val) for val in args.num_channels_multi]
    diffusion_steps = args.diffusion_steps
    num_res_blocks = args.num_res_blocks
    attention_resolutions = [int(val) for val in args.attention_resolutions]
    dropout_rate = args.dropout_rate
    use_conv_sample = args.use_conv_resample
    noise_schedule: str = args.noise_schedule
    sche_sampler = args.schedule_sampler
    num_heads: int = args.num_heads

    seed: int = args.seed
    
    epoch = args.train_epoch
    batch_size = args.train_batch_size
    learning_rate = args.train_learning_rate

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if noise_schedule == "lin":
        noise_schedule = "linear"
    elif noise_schedule == "cos":
        noise_schedule = "cosine"

    if sche_sampler == "unf":
        sche_sampler = "uniform"
    elif noise_schedule == "lsm":
        sche_sampler = "loss-second-moment"

    dataset_path = pathlib.Path(dataset_path)
    if dataset_name == "MNIST":
        dataset = MNIST(dataset_path)
    elif dataset_name == "cifar-10":
        dataset = Cifar10(dataset_path)
    elif dataset_name == "EMNIST-MNIST":
        dataset = dst.EMNIST_MNIST(dataset_path)
    elif dataset_name == "EMNIST-Digits":
        dataset = dst.EMNIST_Digits(dataset_path)
    elif dataset_name == "EMNIST-Letters":
        dataset = dst.EMNIST_Letters(dataset_path)
    else:
        raise ValueError("unknown dataset")

    if model_var_type == "ln":
        out_channels = dataset.image_inform[0] * 2
    else:
        out_channels = dataset.image_inform[0]

    ut_help.set_seed(seed)
    
    if model_name == "unet":
        C, _, _ = dataset.image_inform
        net = UNetModel(
            C,
            model_channels,
            out_channels,
            num_res_blocks,
            attention_resolutions,
            dropout_rate,
            num_channels_multi,
            num_heads=num_heads,
            conv_resample=use_conv_sample,
        )
    else:
        raise ValueError("unknown model")

    model_param_size = calculate_parameter_size(net)
    model_param_file_name = f"{ut_help.model_parameter_file_name(model_name, model_param_size, dataset_name, epoch, batch_size, learning_rate)}.pth"
    print(model_param_file_name)
    
    model_param_path = pathlib.Path(model_param_path)
    if (model_param_path / model_param_file_name).exists():
        print("the diffusion model has been trained.")
        return

    if diffusion_model == "DDPM" or diffusion_model == "DDIM":
        ddpm = create_gaussian_diffusion(
            steps=diffusion_steps,
            learn_sigma=(True if model_var_type == "ln" else False),
            sigma_small=(True if model_var_type == "fs" else False),
            predict_x_start=(True if model_mean_type == "xs" else False),
            noise_schedule=noise_schedule,
        )
    else:
        raise ValueError("unknown diffusion model")

    logger = get_logger(f"{ut_help.model_parameter_file_name(model_name, model_param_size, dataset_name, epoch, batch_size, learning_rate)}")

    dataloader = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True, num_workers=8, worker_init_fn=ut_help.worker_init, generator=torch.Generator().manual_seed(seed))  # type: ignore
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate)

    schedule_sampler = create_named_schedule_sampler(sche_sampler, ddpm)

    net = net.train()
    net = net.to(device)
    for e in range(epoch):
        batch_index = 0
        start = time.time()

        for x_start, _ in dataloader:
            x_start = x_start.to(device)
            t, weights = schedule_sampler.sample(x_start.shape[0], device)

            losses = ddpm.training_losses(net, x_start, t)

            if isinstance(schedule_sampler, LossAwareSampler):
                schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach().clone()
                )

            loss = (losses["loss"] * weights).mean()

            if batch_index % 100 == 0:
                logger.info(f"batch_index: {batch_index}, loss: {loss.item():.6f}")
                
            optimizer.zero_grad()
            loss.backward()
            _ = optimizer.step()
            batch_index += 1
            
        end = time.time()
        logger.info(
            f"epoch: {e + 1}, cost time: {end - start:.4f}"
        )

    net = net.to("cpu")
    if not model_param_path.exists():
        model_param_path.mkdir(parents=True, exist_ok=True)

    torch.save(net.state_dict(), model_param_path / model_param_file_name)
