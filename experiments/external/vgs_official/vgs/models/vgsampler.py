import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
import copy
import math
from myutils.particle_utils import remove_mean
from vgs.models.modules import  double_value_wrapper

logtwopi = math.log(2 * math.pi)

class ValueGradientSampler(nn.Module):
    def __init__(self, value, n_step, sample_shape, var_schedule, var_start, var_end, alpha_method = 've', vp_var = 1.0,
                 ema=None, v_lr = 1e-4, clip_energy = None, clip_gae = None, D_effective = None,
                 is_particle_exp = False, double_value = False):
        """
        Value Gradient Sampler.

        value: nn.Module, a value network takes a point and a time step as input and returns a value.
        sample_shape: shape of the samples
        sigma: torch.Tensor, the stds of the policy
        var_schedule: str, one of 'linear', 'quad', 'sigmoid', 'constant'
        var_start: float, the initial value of sigma**2
        var_end: float, the final value of sigma**2
        alpha_method: str, one of 've' or 'vp'. 've' is for Variance Exploding and 'vp' is for Variance Preserving.
        vp_var: float, the variance for Variance Preserving method. This is used only if alpha_method is 'vp'.
        ema: float, EMA parameter for target value update: param.data = param.data * self.ema + param_on.data * (1-self.ema). EMA is not used if None.
        v_lr: float, learning rate for value network
        clip_energy: float, clip the output of the final value function. If None, no clipping. Although it clips the final value not energy, we keep the original naming for consistency.
        clip_gae: float, clip the GAE. If None, no clipping.
        D_effective: This option is for the particle system experiment where the effective dimension of the system is (n_particles-1) * n_dimensions. 
                     If None, D = np.prod(sample_shape) as usual.
        is_particle_exp: bool, whether the experiment is a particle system experiment. If True, the samples are projected to the zero mean space at each time step.
        double_value: bool, whether to use double value network to reduce the overestimation bias. Refer to https://spinningup.openai.com/en/latest/algorithms/td3.html
        """
        super().__init__()
        self.double_value = double_value
        if self.double_value:
            net1 = value
            net2 = copy.deepcopy(value)
            net2.apply(reset_all)
            check_reset(net1, net2)
            self.value = double_value_wrapper(net1, net2)
        else:
            self.value = value
        self.n_step = n_step
        self.sample_shape = sample_shape
        if D_effective is None:
            self.D = np.prod(sample_shape)
        else:
            self.D = D_effective
        var = make_beta_schedule(
            schedule=var_schedule,
            n_timesteps=n_step,
            start=var_start,
            end=var_end,
        )
        self.register_buffer('sigma', torch.sqrt(var))
        # Forward reference process: x_{t+1} = alpha_t * x_{t} + sigma_t * eps_t
        # backward process: x_t = alpha_tilda_t * x_{t+1} + sigma_tilda_t * eps_{t+1}
        if alpha_method == 've':
            self.register_buffer('init_sigma', torch.zeros(1)) # Initial is dirac delta for VE
            self.register_buffer('alpha', torch.ones(n_step))
            cum_var = torch.cumsum(var, dim=0)
            cum_var = torch.cat((torch.zeros(1).to(var.device), cum_var), dim=0)
            self.alpha_tilda = cum_var[:-1]/cum_var[1:]
            self.sigma_tilda = torch.sqrt(self.alpha_tilda * (self.sigma ** 2))
            self.terminal_var = cum_var[-1]
            print(f"Terminal variance: {self.terminal_var}")
        
        elif alpha_method == 'vp':
            self.register_buffer('init_sigma', torch.tensor(np.sqrt(vp_var))) # Initial is vp_var variance gaussian for VP
            self.register_buffer('alpha', torch.sqrt(1-self.sigma ** 2 / vp_var))
            self.alpha_tilda = self.alpha.clone()
            self.sigma_tilda = self.sigma.clone()
            self.terminal_var = torch.tensor(vp_var)
            print(f"Signal to Noise ratio: {torch.prod(self.alpha_tilda**2)/(1 - torch.prod(self.alpha_tilda**2))/vp_var}")
        
        else:
            raise ValueError(f"Unknown alpha_method: {alpha_method}. Choose from 've' or 'vp'.")

        if ema is None:
            self.ema = 0 # No EMA
        else:
            self.ema = ema
        self.value_on = copy.deepcopy(self.value) # Online-updated value network for EMA
        self.opt_v = torch.optim.Adam(self.value_on.parameters(), lr = v_lr)
        
        self.clip_energy = clip_energy
        self.clip_gae = clip_gae
        self.is_particle_exp = is_particle_exp


    def update_value(self):
        for param, param_on in zip(self.value.parameters(), self.value_on.parameters()):
            param.data = param.data * self.ema + param_on.data * (1 - self.ema)

              
    def sample(self, n_sample, device, noise_scale=1.0, final_noise = True):
        """generate samples using Value Gradient Sampler.
        Added noise_scale option for off policy learning
        """
        z = torch.randn((n_sample, *self.sample_shape)).to(device) * self.init_sigma * noise_scale
        if self.is_particle_exp:
            z = remove_mean(z, self.value.n_particles, self.value.n_dim)
        l_sample = [z.detach()]
        l_mu = []
        l_logpf = []
        l_logpb = []

        self.value.eval()
        for t in range(self.n_step):
            z_alpha = self.alpha[t]*z
            z_alpha.requires_grad_(True)
            if self.double_value:
                E_z = self.value.v1_predict(z_alpha, t+1).sum()
            else:
                E_z = self.value(z_alpha, t+1).sum()
            grad_E = grad(E_z, z_alpha)[0]
            sigma = self.sigma[t]
            step_size = (sigma ** 2)
            if t == self.n_step - 1 and not final_noise:
                sigma = torch.tensor([0.0]).to(device)
            mu =  - grad_E * step_size
            noise = torch.randn_like(z) * sigma * noise_scale
            z = z_alpha + mu + noise
            if self.is_particle_exp:
                z = remove_mean(z, self.value.n_particles, self.value.n_dim)

            logpf = -0.5 * (((z - z_alpha - mu)/sigma)**2).sum(1) - 0.5 * self.D * (logtwopi + 2 * torch.log(sigma))
            logpb = -0.5 * (((z - z_alpha)/sigma)**2).sum(1) - 0.5 * self.D * (logtwopi + 2 * torch.log(sigma))

            l_sample.append(z.detach())
            l_mu.append(mu.detach())
            l_logpf.append(logpf)
            l_logpb.append(logpb)
            if t == self.n_step - 1:
                logp0 = - 0.5 * (z**2).sum(dim=-1) / self.terminal_var - 0.5 * self.D * (logtwopi + torch.log(self.terminal_var))
        d_sample = {'sample': z, 'l_sample': l_sample, 'l_mu': l_mu, 'noise_scale': noise_scale, 'l_logpf': l_logpf, 'l_logpb': l_logpb, 'logp0': logp0}
        return d_sample

    def sample_reverse(self, energy_samples):
        """ Sample in the reverse direction for evaluation. This is used for the log partition function estimation.
        """
        l_logpf = []
        l_logpb = []
        l_mu = []
        z_reverse= energy_samples
        if self.is_particle_exp:
            z_reverse = remove_mean(z_reverse, self.value.n_particles, self.value.n_dim)
        l_sample_reverse = [z_reverse.detach()]

        for t_reverse in range(self.n_step-1, -1, -1):
            z_alpha =  self.alpha_tilda[t_reverse] * z_reverse
            z_reverse = z_alpha + torch.randn_like(z_reverse)* self.sigma_tilda[t_reverse]
            if self.is_particle_exp:
                z_reverse = remove_mean(z_reverse, self.value.n_particles, self.value.n_dim)
            l_sample_reverse.append(z_reverse.detach())

        self.value.eval()

        for t in range(self.n_step):
            z_alpha = self.alpha[t]*l_sample_reverse[self.n_step-t]
            z_alpha.requires_grad_(True)
            if self.double_value:
                E_z = self.value.v1_predict(z_alpha, t+1).sum()
            else:
                E_z = self.value(z_alpha, t+1).sum()
            grad_E = grad(E_z, z_alpha)[0]
            sigma = self.sigma[t]
            step_size = (sigma ** 2)

            mu = - grad_E * step_size

            logpf = -0.5 * (((l_sample_reverse[self.n_step-1-t] - z_alpha - mu)/sigma)**2).sum(1) - 0.5 * self.D * (logtwopi + 2 * torch.log(sigma))
            logpb = -0.5 * (((l_sample_reverse[self.n_step-1-t] - z_alpha)/sigma)**2).sum(1) - 0.5 * self.D * (logtwopi + 2 * torch.log(sigma))

            l_mu.append(mu.detach())
            l_logpf.append(logpf)
            l_logpb.append(logpb)

        logp0 = - 0.5 * (l_sample_reverse[0]**2).sum(dim=-1) / self.terminal_var - 0.5 * self.D * (logtwopi + torch.log(self.terminal_var))

        d_sample = {'energy_samples': energy_samples,'l_logpf': l_logpf, 'l_logpb': l_logpb, 'logp0':logp0, 'l_sample': l_sample_reverse[::-1], 'l_mu': l_mu}
        return d_sample


    def value_update_step_TD_lambda(self, d_sample, energy=None, n_update=1, TD_lambda = 0, train_batch_size = None):
        """Temporal difference update of value network. This supports TD(lambda) update.
        EMA update + shuffled timestep update using buffer
        """
        x_seq = d_sample["l_sample"]
        mu_seq = d_sample["l_mu"]
        eta = d_sample["noise_scale"] if "noise_scale" in d_sample else 1.0
        batch_size = len(x_seq[0])
        if train_batch_size is None:
            train_batch_size = batch_size
        device = x_seq[0].device
        l_state = []
        l_timestep = []
        l_target = []
        gae_mean = 0
        gae_std = 0
        d_train = {}
        self.value.eval()
        with torch.no_grad():
            for t in reversed(range(1, self.n_step+1)):
                x_t = x_seq[t]
                V_t = self.value(x_t, t).squeeze()
                if t == self.n_step:
                    final_value = self.energy_to_final_value(energy)
                    r_T = (final_value(x_t).squeeze() if self.clip_energy is None else final_value(x_t).clamp(max=self.clip_energy).squeeze())
                    gae = r_T - V_t # initialize gae with the final TD error
                else:
                    x_t1 = self.alpha[t] * x_seq[t] + mu_seq[t] + torch.randn_like(x_seq[t]) * self.sigma[t]
                    if self.is_particle_exp:
                        x_t1 = remove_mean(x_t1, self.value.n_particles, self.value.n_dim)
                    r_t = 0.5 * (mu_seq[t] ** 2).sum(dim=-1) / self.sigma[t] ** 2
                    V_t1 = self.value(x_t1, t+1).squeeze()
                    importance_ratio = torch.exp(-((x_seq[t+1] -self.alpha[t] * x_t + mu_seq[t])**2).sum(dim = -1) / (2 * self.sigma[t]**2)*(1 - 1/eta**2) + self.D * np.log(eta))
                    gae = gae * TD_lambda * importance_ratio + (r_t + V_t1 - V_t)
                if self.clip_gae is not None:
                    gae.clamp_(-self.clip_gae, self.clip_gae)
                target = V_t + gae
                gae_mean += gae.mean()
                gae_std += gae.std()
                l_target.append(target.detach())
                l_state.append(x_t.detach())
                l_timestep.append(torch.tensor([t] * batch_size).to(device))

            d_train['value/gae_avg_'] = gae_mean / self.n_step
            d_train['value/gae_std_'] = gae_std / self.n_step


        l_v_loss = []
        self.value_on.train()
        state_buffer = torch.cat(l_state, dim=0)
        timestep_buffer = torch.cat(l_timestep, dim=0)
        target_buffer = torch.cat(l_target, dim=0).unsqueeze(-1)
        n_data = state_buffer.shape[0]
        for i in range(n_update):
            permutation = torch.randperm(n_data)
            for m in range(0, n_data, train_batch_size):
                self.opt_v.zero_grad()
                indices = permutation[m : m + train_batch_size]
                state = state_buffer[indices] # (B, D)
                t = timestep_buffer[indices] # (B)
                target = target_buffer[indices] 
                self.value_on.train()
                if self.double_value:
                    v_xt = self.value_on.predict(state, t) # (B, 2)
                else:
                    v_xt = self.value_on(state, t) # (B, 1)
                v_loss = ((v_xt - target) ** 2).mean()
                v_loss.backward()
                self.opt_v.step()
                l_v_loss.append(v_loss.item())
        self.update_value() # Since the velocity is calculated based on a fixed target value, we also fix the target value during the for loop.
        v_loss_mean= np.mean(l_v_loss)
        d_train['value/v_loss_avg_'] = v_loss_mean
        return d_train

    def energy_to_final_value(self, energy):
        final_value = lambda x: energy(x) - 0.5 * (x**2).sum(dim=-1, keepdim=True) / self.terminal_var - 0.5 * self.D * (logtwopi + torch.log(self.terminal_var))
        return final_value


def make_beta_schedule(schedule='linear', n_timesteps=1000, start=1e-5, end=1e-2):
    if schedule == 'linear':
        betas = torch.linspace(start, end, n_timesteps)
    elif schedule == "quad":
        betas = torch.linspace(start ** 0.5, end ** 0.5, n_timesteps) ** 2
    elif schedule == "sigmoid":  # this is what is used in Ying Fan
        betas = torch.linspace(-6, 6, n_timesteps)
        betas = torch.sigmoid(betas) * (end - start) + start
    elif schedule == "constant":
        betas = torch.ones(n_timesteps) * start 
    elif schedule == "exp":
        betas = torch.exp(torch.linspace(np.log(start), np.log(end), n_timesteps))
    else:
        raise ValueError("Unknown schedule")
    return betas

def reset_all(m):
    if hasattr(m, "reset_parameters"):
        m.reset_parameters() 

def check_reset(net1, net2):
    print("Checking parameter reset...")
    for (name1, param1), (name2, param2) in zip(net1.named_parameters(), net2.named_parameters()):
        if torch.equal(param1, param2):
            print(f"Equal: {name1} and {name2}")