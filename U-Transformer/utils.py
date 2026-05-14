import torch
from itertools import combinations

MODALITIES = [0, 1, 2, 3]
SUBSETS = [list(s) for r in range(1, 5) for s in combinations(MODALITIES, r)]  # all non-empty subsets


def KL_divergence(mu_1, logvar_1, mu_2, logvar_2):
    """KLD(p_1 || p_2)"""
    var_1 = torch.exp(logvar_1)
    var_2 = torch.exp(logvar_2)
    KLD = 0.5 * torch.mean(-1 + logvar_2 - logvar_1 + (var_1 + (mu_1 - mu_2)**2) / (var_2 + 1e-7))
    
    return KLD


def Product_Gaussian(means, logvars, subset):
    eps = 1e-7
    mu_prior = torch.zeros_like(means[0])
    log_prior = torch.zeros_like(means[0])

    T = [1 / (torch.exp(logvars[i]) + eps) for i in subset] + [1 + log_prior]
    mu = [means[i] / (torch.exp(logvars[i]) + eps) for i in subset] + [mu_prior]

    T_sum = torch.stack(T).sum(dim=0)
    mu_sum = torch.stack(mu).sum(dim=0)

    posterior_means = mu_sum / T_sum
    var = 1 / T_sum
    posterior_logvars = torch.log(var + eps)
    posterior_logvars = torch.clamp(posterior_logvars, min=-10, max=10)

    return posterior_means, posterior_logvars


def compute_KLD(means, logvars):
    """
    means:   list of 4 tensors, one per modality
    logvars: list of 4 tensors, one per modality
    """
    assert len(means) == len(logvars) == 4

    mu_prior = torch.zeros_like(means[0])
    log_prior = torch.zeros_like(means[0])

    full_means, full_logvars = Product_Gaussian(means, logvars, MODALITIES)
    full_logvars = torch.clamp(full_logvars, min=-10, max=10)

    sum_inter_KLD = 0
    sum_prior_KLD = 0

    for subset in SUBSETS:
        sub_means, sub_logvars = Product_Gaussian(means, logvars, subset)

        sum_inter_KLD += KL_divergence(full_means, full_logvars, sub_means, sub_logvars)
        sum_prior_KLD += KL_divergence(sub_means, sub_logvars, mu_prior, log_prior)

    prior = torch.clamp(sum_prior_KLD, min=0.5)

    return sum_inter_KLD / 14, sum_prior_KLD / 15


def kl_weight(epoch, warmup_epochs=100, max_weight=0.01):
    return max_weight * min(1.0, epoch / warmup_epochs)