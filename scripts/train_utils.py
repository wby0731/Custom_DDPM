import copy
import torch
import functools
import blobfile as bf
from ..model.resample import UniformSampler, LossAwareSampler
from .dist_utils import device

INITIAL_LOG_LOSS_SCALE = 20.0

class TrainLoop:
    def __init__(
        self,
        *,
        model, 
        diffusion,
        data,
        batch_size,
        micro_batch,
        lr,
        ema_rate,
        log_interval,
        save_interval,
        resume_checkpoint,
        use_fp16 = False,
        fp16_scale_growth = 1e-3,
        schedule_sampler = None,
        weight_decay = 0.0,
        lr_anneal_steps = 0
    ):
        self.model = model
        self.diffusion = diffusion
        self.data = data
        self.batch_size = batch_size
        self.micro_batch = micro_batch if micro_batch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate] if isinstance(ema_rate, float) else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps
        
        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size 
        
        self.model_params = list(self.model.parameters())
        self.master_params = self.model_params
        self.log_loss_scale = INITIAL_LOG_LOSS_SCALE
        self.sync_cuda = torch.cuda.is_available()
        
        self._load_and_sync_parameters()
        if self.use_fp16:
            raise NotImplementedError("FP16 training is not implemented yet.")
        
        self.optimizer = torch.optim.AdamW(self.master_params, lr=self.lr, weight_decay=self.weight_decay)
        
        if self.resume_step:
            self._load_optimizer_state()
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.master_params) for _ in range(len(self.ema_rate))
            ]
            
        self.use_ddp = False
        self.ddp_model = self.model
    
    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            self.model.load_state_dict(torch.load(resume_checkpoint, map_location=device()))
    
    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(bf.dirname(main_checkpoint), "..", "opt_state", f"opt_{self.resume_step}.pth")
        if bf.exists(opt_checkpoint):
            self.optimizer.load_state_dict(torch.load(opt_checkpoint, map_location=device()))
            
    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.master_params)
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        
        if ema_checkpoint:
            state_dict = torch.load(ema_checkpoint, map_location=device())
            ema_params = self._state_dict_to_master_params(state_dict)
        
        return ema_params
    
    def _state_dict_to_master_params(self, state_dict):
        params = [state_dict[name] for name, _ in self.model.named_parameters()]
        if self.use_fp16:
            raise NotImplementedError("fp16 is not supported")
        else:
            return params
    
    def run_loop(self):
        while (
            not self.lr_anneal_steps or self.step + self.resume_step < self.lr_anneal_steps
        ):
            batch, cond = next(self.data)
            
    def run_step(self, batch, cond):
        self.forward_backward(batch, cond)
        if self.use_fp16:
            self.optimize_fp16()
        else:
            self.optimize_normal()
            
    def forward_backward(self, batch, cond):
        zero_grad(self.model_params)
        for i in range(0, batch.shape[0], self.micro_batch):
            micro = batch[i: i + self.micro_batch].to(device())
            micro_cond = {
                k: v[i: i + self.micro_batch].to(device()) for k, v in cond.items()
            }
            last_batch = (i + self.micro_batch) >= batch.shape[0]
            t, weights = self.schedule_sampler.sample(micro.shape[0], device())
            
            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                micro,
                t,
                model_kwargs=micro_cond
            )
            
            if last_batch or not self.use_ddp:
                losses = compute_losses()
            else:
                raise NotImplementedError("the distributed training is not implemented")
            
            if isinstance(self.schedule_sampler, LossAwareSampler):
                raise NotImplementedError("the LossAwareSampler is not implemented")
            
            loss = (losses["loss"] * weights).mean()
            if self.use_fp16:
                raise NotImplementedError("the fp16 backward is not implemented")
            else:
                loss.backward()
    
    def optimize_fp16(self):
        raise NotImplementedError("the fp16 optimization is not implemented")
    
    def optimize_normal(self):
        raise NotImplementedError()
def zero_grad(model_params):
    for param in model_params:
        if param.grad is not None:
            param.grad.detach_()
            param.grad.zero_()

def find_resume_checkpoint():
    return None
    
def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/{model_name}_{model_size}_{step}.pth
    """
    split_filename = filename.split("_")
    if len(split_filename) < 3:
        return 0
    
    step_str = split_filename[-1].split(".")[0]
    try:
        return int(step_str)
    except ValueError:
        return 0
        
def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{step}.pth"
    path = bf.join(bf.dirname(main_checkpoint), "..", "ema_state", filename)
    if bf.exists(path):
        return path
    return None