import os
import re
import random
import torch
import pathlib
import logging
import logging.handlers
import numpy as np

def calculate_parameter_size(model: torch.nn.Module):
    model_size: int = 0
    for param in model.parameters():
        model_size += np.prod(param.shape).tolist()
        
    return model_size

def get_logger(name: str, log_path: str | pathlib.Path = "./logs", level: int = logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    formatter = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
    
    if isinstance(log_path, str):
        log_path = pathlib.Path(log_path)
    
    if not log_path.exists():
        log_path.mkdir(exist_ok=True, parents=True)
    
    file_handler = logging.handlers.RotatingFileHandler(log_path / f"{name}.log", maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    return logger
    
def set_seed(seed: int):
    random.seed(seed)
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def worker_init(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_id)
    random.seed(worker_seed)

def repeat_channels(x: torch.Tensor):
    return x.repeat(3, 1, 1)

def model_parameter_file_name(model_name: str, model_size: int, *args, **kwargs):
    model_param_file_name = f"{model_name}_{model_size}"
    
    for arg in args:
        arg_str = f"{arg}"
        model_param_file_name += f"_{re.sub(r'[^a-zA-Z0-9]+', '-', arg_str).strip('-')}"
    
    for _, value in kwargs.items():
        value_str = f"{value}"
        model_param_file_name += f"_{re.sub(r'[^a-zA-Z0-9]+', '-', value_str).strip('-')}"
    
    model_param_file_name = model_param_file_name.strip("_")
    return model_param_file_name