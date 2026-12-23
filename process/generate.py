import pathlib
import torch

import data.dataset as dst
import utils.help_func as ut_help

from data.dataset import MNIST, Cifar10
from model.unet import UNetModel
from utils.help_func import calculate_parameter_size
from torchvision.utils import save_image
from model.utils import create_gaussian_diffusion


def generate(args):
    dataset_name: str = args.dataset_name
    dataset_path: str | pathlib.Path = args.dataset_path

    model_mean_type: str = args.model_mean_type
    model_var_type: str = args.model_var_type
    
    model_param_path: str | pathlib.Path = args.model_param_path
    model_name: str = args.model_name
    
    diffusion_name: str = args.diffusion_model
    model_channels: int = args.model_channels
    num_channels_multi: list[int] = [int(val) for val in args.num_channels_multi]
    diffusion_steps: int = args.diffusion_steps
    num_res_blocks: int = args.num_res_blocks
    attention_resolutions: list[int] = [int(val) for val in args.attention_resolutions]
    dropout_rate: float = args.dropout_rate
    use_conv_sample: bool = args.use_conv_sample
    noise_schedule: str = args.noise_schedule
    sche_sampler: str = args.schedule_sampler
    num_heads: int = args.num_heads

    train_epoch: int = args.train_epoch
    train_batch_size: int = args.train_batch_size
    train_learning_rate: int = args.train_learning_rate
    
    gen_batch_size = args.gen_batch_size
    image_number = args.gen_image_number
    image_path = args.gen_image_path

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if dataset_name == "MNIST":
        train_dataset = MNIST(dataset_path)
        # test_dataset = MNIST(dataset_path, False)
    elif dataset_name == "EMNIST-MNIST":
        train_dataset = dst.EMNIST_MNIST(dataset_path)
    elif dataset_name == "cifar-10":
        train_dataset = Cifar10(dataset_path)
    else:
        raise ValueError("unknown dataset")

    if model_var_type == "learned":
        out_channels = train_dataset.image_inform[0] * 2
    else:
        out_channels = train_dataset.image_inform[0]

    if noise_schedule == "lin":
        noise_schedule = "linear"
    elif noise_schedule == "cos":
        noise_schedule = "cosine"
    
    if sche_sampler == "unf":
        sche_sampler = "uniform"
    elif sche_sampler == "lsm":
        sche_sampler = "loss-second-moment"    
        
    if model_name == "unet":
        C, _, _ = train_dataset.image_inform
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
    model_param_name = f"{ut_help.model_parameter_file_name(model_name, model_param_size, dataset_name, train_epoch, train_batch_size, train_learning_rate)}.pth"

    model_param_path = pathlib.Path(model_param_path)
    if (model_param_path / model_param_name).exists():
        _ = net.load_state_dict(
            torch.load(model_param_path / model_param_name)
        )
    else:
        raise FileNotFoundError(f"the model file ({model_param_name}) does not exist")

    if diffusion_name == "DDPM":
        ddpm = create_gaussian_diffusion(
            steps=diffusion_steps,
            learn_sigma=(True if model_var_type == "ln" else False),
            sigma_small=(True if model_var_type == "fs" else False),
            predict_x_start=(True if model_mean_type == "xs" else False),
            noise_schedule=noise_schedule
        )
    else:
        raise ValueError("unknown diffusion model")

    images = []

    channel, height, width = train_dataset.image_inform
    with torch.no_grad():
        net = net.to(device)
        net = net.eval()
        for b in range(0, image_number, gen_batch_size):
            bs = min(b + gen_batch_size, image_number) - b
            image_shape = [bs, channel, height, width]
            noise = torch.randn(image_shape).to(device)
            sampled_images = ddpm.p_sample_loop(net, image_shape, noise, device=device)
            images.append(sampled_images)

    images = torch.cat(images).to("cpu")

    img_path = pathlib.Path(image_path)
    img_path.mkdir(parents=True, exist_ok=True)

    save_image(
        images,
        img_path / "sample_image.png",
        normalize=True,
        value_range=(-1, 1),
    )
