import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from backpack import backpack, extend
from backpack.extensions import BatchGrad
from opacus.accountants.utils import get_noise_multiplier
from utils import *

from rs_model_utils import MODEL_CHOICES, build_model


parser = argparse.ArgumentParser()
parser.add_argument("--path-to-data", default="~/data")
parser.add_argument(
    "--dataset",
    default="cifar10",
    choices=["cifar10", "mnist", "fmnist", "fashion_mnist", "fashion-mnist"],
)
parser.add_argument(
    "--download-data",
    action="store_true",
    default=True,
    help="Download dataset if it is not already present under --path-to-data.",
)
parser.add_argument("--epochs", help="Training epoches.", default=40, type=int)
parser.add_argument("--lr", help="Learning rate", default=0.1, type=float)
parser.add_argument("--momentum", help="First order momentum of SGD", default=0, type=float)
parser.add_argument("--batchsize", default=500, help="Data batch-size", type=int)
parser.add_argument(
    "--batch_partitions",
    default=2,
    help="Partition data of a batch to reduce memory footprint.",
    type=int,
)
parser.add_argument(
    "--max-microbatch-size",
    default=64,
    type=int,
    help=(
        "Maximum number of examples BackPACK sees at once inside each physical "
        "DataLoader batch. Set <=0 to disable runner-side microbatch splitting."
    ),
)
parser.add_argument("--num-workers", default=0, type=int)
parser.add_argument(
    "--sampling-scheme",
    default="poisson",
    choices=["poisson", "fixed_shuffle"],
)
parser.add_argument(
    "--model",
    default="dpcnn",
    choices=MODEL_CHOICES,
    help="CIFAR-10 model. Defaults to the original small DPCNN.",
)
parser.add_argument(
    "--gn-groups",
    default=4,
    type=int,
    help="GroupNorm group count for ResNet/WRN models.",
)
parser.add_argument(
    "--gn-affine",
    action="store_true",
    default=False,
    help="Use affine=True for CIFAR ResNet GroupNorm layers.",
)

# Arguments for DP-SGD with random sparsification
parser.add_argument("--clip", default=1, type=float, help="Clipping bound")
parser.add_argument("--eps", default=3, type=float, help="Privacy variable epsilon")
parser.add_argument(
    "--sigma",
    default=None,
    type=float,
    help="If set, use this noise multiplier instead of calibrating from --eps.",
)
parser.add_argument("--delta", default=1e-5, type=float, help="Privacy variable delta")
parser.add_argument(
    "--final-rate",
    default=0,
    type=float,
    help="Sparsification rate at the end of gradual cooling.",
)
parser.add_argument(
    "--refresh",
    default=1,
    type=int,
    help="Randomization times of sparsification mask per epoch.",
)

# Arguments for ON-TopK and offline diagnostics
parser.add_argument(
    "--method",
    default="rs",
    choices=["full", "rs", "irs_free", "oracle_diag_support"],
)
parser.add_argument(
    "--rho",
    default=None,
    type=float,
    help="Active ratio. If set, overrides --final-rate as final_rate = 1 - rho.",
)
parser.add_argument("--score-beta", default=0.9, type=float)
parser.add_argument(
    "--score-mode",
    default="clamped_ema",
    choices=["clamped_ema", "unclamped_exposure_ema"],
)
parser.add_argument("--explore-frac", default=0.1, type=float)
parser.add_argument("--diag-every", default=1, type=int)
parser.add_argument("--diag-batches", default=5, type=int)
parser.add_argument("--log-csv", default="logs/run.csv", type=str)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--no-diagnostics", action="store_true")

args = parser.parse_args()
if args.rho is not None:
    args.final_rate = 1.0 - args.rho
if args.method == "full":
    args.final_rate = 0.0
if args.score_mode != "clamped_ema" and args.method != "irs_free":
    raise ValueError("--score-mode other than clamped_ema is only valid for ON-TopK.")

setup = {
    "device": torch.device("cuda") if torch.cuda.is_available() else "cpu",
    "dtype": torch.float32,
}

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def get_param_slices(net):
    """Return list of (start, end) per nn.Parameter, plus total numel."""
    layer_slices = []
    offset = 0
    for p in net.parameters():
        numel = p.numel()
        layer_slices.append((offset, offset + numel))
        offset += numel
    return layer_slices, offset


def get_rate(epoch, iterations, num_iters, args):
    if args.method == "full":
        return 0.0
    refresh_interval = max(1, num_iters // args.refresh)
    phase = epoch * args.refresh + iterations // refresh_interval
    total_phase = args.refresh * args.epochs - 1
    if total_phase <= 0:
        return args.final_rate
    rate = args.final_rate * phase / total_phase
    return float(np.clip(rate, 0.0, args.final_rate))


def build_random_mask(num_params, rate, device):
    num_frozen = int(rate * num_params)
    if num_frozen <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.randperm(num_params, device=device, dtype=torch.long)[:num_frozen]


def iter_microbatches(data, targets, max_microbatch_size):
    if max_microbatch_size <= 0 or data.shape[0] <= max_microbatch_size:
        yield data, targets
        return
    for start in range(0, data.shape[0], max_microbatch_size):
        end = min(start + max_microbatch_size, data.shape[0])
        if end > start:
            yield data[start:end], targets[start:end]


def print_poisson_summary(batch_sizes, microbatch_counts):
    if not batch_sizes:
        return
    bs = np.array(batch_sizes)
    mb = np.array(microbatch_counts)
    print(
        "[POISSON_SUMMARY] "
        f"steps={len(bs)} "
        f"bs_min={bs.min()} bs_mean={bs.mean():.2f} bs_max={bs.max()} "
        f"bs_p95={np.percentile(bs, 95):.1f} "
        f"micro_max={mb.max()} micro_mean={mb.mean():.2f}",
        flush=True,
    )


def build_irs_active_from_score(
    score, layer_slices, rho, explore_frac, epoch, permutations
):
    device = score.device
    num_params = sum(end - start for start, end in layer_slices)

    if rho >= 1.0 - 1e-9:
        return torch.arange(num_params, device=device, dtype=torch.long)

    active_parts = []
    for ell, (start, end) in enumerate(layer_slices):
        d_l = end - start
        k_l = min(d_l, max(1, int(rho * d_l)))
        k_exp = min(int(explore_frac * k_l), k_l)
        k_main = k_l - k_exp

        layer_score = score[start:end]
        perm = permutations[ell]

        if k_main > 0:
            main_local = torch.topk(layer_score, k=k_main, largest=True).indices
        else:
            main_local = torch.empty(0, dtype=torch.long, device=device)

        if k_exp > 0:
            pos = (epoch * k_exp) % d_l
            if pos + k_exp <= d_l:
                exp_local = perm[pos : pos + k_exp]
            else:
                exp_local = torch.cat([perm[pos:], perm[: pos + k_exp - d_l]])
        else:
            exp_local = torch.empty(0, dtype=torch.long, device=device)

        local = torch.unique(torch.cat([main_local, exp_local]))
        if local.numel() < k_l:
            selected = torch.zeros(d_l, dtype=torch.bool, device=device)
            selected[local] = True
            fill_local = perm[~selected[perm]][: k_l - local.numel()]
            local = torch.cat([local, fill_local])
        active_parts.append(local + start)

    return torch.unique(torch.cat(active_parts))


def active_to_mask(active, num_params, device):
    is_active = torch.zeros(num_params, dtype=torch.bool, device=device)
    is_active[active] = True
    mask = torch.where(~is_active)[0]
    return mask, is_active


def zero_inactive_momentum(optimizer, mask, layer_slices):
    if mask.numel() == 0:
        return
    for p, (start, end) in zip(optimizer.param_groups[0]["params"], layer_slices):
        state = optimizer.state.get(p, {})
        momentum_buffer = state.get("momentum_buffer")
        if momentum_buffer is None:
            continue
        local_mask = mask[(mask >= start) & (mask < end)] - start
        if local_mask.numel() > 0:
            momentum_buffer.view(-1)[local_mask] = 0


def build_oracle_active_from_diag(diag_grad, active_count):
    num_params = diag_grad.numel()
    device = diag_grad.device
    if active_count >= num_params:
        return torch.arange(num_params, device=device, dtype=torch.long)
    if active_count <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    return torch.topk(diag_grad.detach() ** 2, k=active_count, largest=True).indices


def get_rank_score(score, score_num, score_obs, obs_min):
    if score_num is None or score_obs is None:
        return score
    rank_score = score_num / (score_obs + 1e-12)
    rank_score = rank_score.clone()
    rank_score[score_obs < obs_min] = -float("inf")
    return rank_score


def compute_diag_gradient(trainloader, net, num_params, max_batches, device_setup):
    """Compute non-private full-batch-mean gradient for offline diagnostics."""
    diag_criterion = nn.CrossEntropyLoss(reduction="sum")

    net.eval()
    diag_grad = torch.zeros(num_params, device=device_setup["device"])
    n_batches = 0

    for b, (data, targets) in enumerate(trainloader):
        if b >= max_batches:
            break
        net.zero_grad()
        data = data.to(**device_setup)
        targets = targets.to(device=device_setup["device"])
        pred = net(data)
        loss = diag_criterion(input=pred, target=targets)
        loss.backward()

        offset = 0
        batch_size = data.shape[0]
        for p in net.parameters():
            numel = p.numel()
            if p.grad is not None:
                diag_grad[offset : offset + numel] += (
                    p.grad.detach().reshape(-1) / batch_size
                )
            offset += numel
        n_batches += 1

    diag_grad = diag_grad / max(n_batches, 1)
    net.train()
    return diag_grad


def nan_support_diagnostics():
    nan = float("nan")
    return {
        "alpha": nan,
        "G": nan,
        "random_alpha": nan,
        "random_G": nan,
        "tail_energy_at_k": nan,
        "saved_noise_at_k": nan,
        "mse_margin_at_k": nan,
        "oracle_alpha": nan,
        "oracle_G": nan,
        "irs_to_oracle_ratio": nan,
        "headroom_capture": nan,
        "oracle_overlap": nan,
        "overlap_gain": nan,
        "obs_coverage": nan,
        "obs_mean": nan,
        "rank_score_neg_frac": nan,
        "layer_alpha_mean": nan,
        "layer_alpha_min": nan,
        "layer_alpha_max": nan,
        "layer_G_mean": nan,
        "layer_G_min": nan,
        "layer_G_max": nan,
        "layer_oracle_G_mean": nan,
        "layer_oracle_G_min": nan,
        "layer_oracle_G_max": nan,
        "jaccard_prev": nan,
        "jaccard_lag5": nan,
        "retention_delta5": nan,
        "spearman_score_energy": nan,
        "layer_spearman_score_energy_mean": nan,
        "layer_spearman_score_energy_min": nan,
        "layer_spearman_score_energy_max": nan,
    }


def finite_summary(values):
    values = [v for v in values if v == v]
    if not values:
        nan = float("nan")
        return nan, nan, nan
    return sum(values) / len(values), min(values), max(values)


def jaccard_index(active_a, active_b, num_params, device):
    if active_a is None or active_b is None:
        return float("nan")
    a = active_a.to(device=device, dtype=torch.long)
    b = active_b.to(device=device, dtype=torch.long)
    a_mask = torch.zeros(num_params, dtype=torch.bool, device=device)
    b_mask = torch.zeros(num_params, dtype=torch.bool, device=device)
    a_mask[a] = True
    b_mask[b] = True
    union = torch.logical_or(a_mask, b_mask).sum().item()
    if union == 0:
        return float("nan")
    inter = torch.logical_and(a_mask, b_mask).sum().item()
    return inter / union


def spearman_corr(x, y):
    if x is None:
        return float("nan")
    x = x.detach().reshape(-1).float()
    y = y.detach().reshape(-1).float()
    if x.numel() < 2 or y.numel() < 2:
        return float("nan")
    if torch.var(x) <= 0 or torch.var(y) <= 0:
        return float("nan")

    x_order = torch.argsort(x)
    y_order = torch.argsort(y)
    x_rank = torch.empty_like(x_order, dtype=torch.float32)
    y_rank = torch.empty_like(y_order, dtype=torch.float32)
    ranks = torch.arange(x.numel(), device=x.device, dtype=torch.float32)
    x_rank[x_order] = ranks
    y_rank[y_order] = ranks

    x_rank = x_rank - x_rank.mean()
    y_rank = y_rank - y_rank.mean()
    denom = torch.norm(x_rank) * torch.norm(y_rank)
    if denom <= 0:
        return float("nan")
    return (torch.dot(x_rank, y_rank) / denom).item()


def compute_support_diagnostics(
    diag_grad,
    active,
    rho,
    sigma,
    clip,
    batchsize,
    layer_slices,
    score=None,
    score_obs=None,
    obs_min=None,
    prev_active=None,
    lag5_active=None,
    active_history=None,
    n_rand_trials=20,
):
    grad_sq = diag_grad.detach() ** 2
    total_energy = grad_sq.sum().item()
    d = diag_grad.numel()
    k = active.numel()

    if total_energy <= 0 or k == 0:
        return nan_support_diagnostics()

    active_energy = grad_sq[active].sum().item()
    alpha = active_energy / total_energy
    G = alpha / rho if rho > 0 else float("nan")

    oracle_active = torch.topk(grad_sq, k=k, largest=True).indices
    oracle_alpha = grad_sq[oracle_active].sum().item() / total_energy
    oracle_G = oracle_alpha / rho if rho > 0 else float("nan")
    irs_to_oracle_ratio = G / oracle_G if oracle_G > 0 else float("nan")
    headroom_capture = (
        (G - 1.0) / (oracle_G - 1.0)
        if oracle_G == oracle_G and oracle_G > 1.0
        else float("nan")
    )

    active_mask = torch.zeros(d, dtype=torch.bool, device=diag_grad.device)
    oracle_mask = torch.zeros(d, dtype=torch.bool, device=diag_grad.device)
    active_mask[active] = True
    oracle_mask[oracle_active] = True
    oracle_overlap = torch.logical_and(active_mask, oracle_mask).sum().item() / k
    overlap_gain = oracle_overlap / rho if rho > 0 else float("nan")

    obs_coverage = float("nan")
    obs_mean = float("nan")
    rank_score_neg_frac = float("nan")
    if score_obs is not None and obs_min is not None:
        observed = score_obs >= obs_min
        obs_coverage = observed.float().mean().item()
        obs_mean = score_obs.mean().item()
        if score is not None and observed.any():
            rank_score_neg_frac = (score[observed] < 0).float().mean().item()

    random_alphas = []
    for _ in range(n_rand_trials):
        rand = torch.randperm(d, device=diag_grad.device)[:k]
        random_alphas.append(grad_sq[rand].sum().item() / total_energy)
    random_alpha = sum(random_alphas) / len(random_alphas)
    random_G = random_alpha / rho if rho > 0 else float("nan")

    sorted_energy, _ = torch.sort(grad_sq, descending=True)
    tail_energy = sorted_energy[k:].sum().item()

    nu2 = (sigma * clip / batchsize) ** 2
    saved_noise = (d - k) * nu2
    mse_margin = saved_noise - tail_energy

    layer_alphas = []
    layer_Gs = []
    layer_oracle_Gs = []
    layer_spearmans = []
    for start, end in layer_slices:
        d_l = end - start
        if d_l <= 0:
            continue
        layer_energy = grad_sq[start:end].sum().item()
        layer_active = active_mask[start:end]
        k_l = layer_active.sum().item()
        rho_l = k_l / d_l

        if layer_energy > 0 and k_l > 0 and rho_l > 0:
            layer_grad_sq = grad_sq[start:end]
            layer_alpha = layer_grad_sq[layer_active].sum().item() / layer_energy
            layer_G = layer_alpha / rho_l
            layer_oracle = torch.topk(layer_grad_sq, k=k_l, largest=True).indices
            layer_oracle_alpha = layer_grad_sq[layer_oracle].sum().item() / layer_energy
            layer_oracle_G = layer_oracle_alpha / rho_l
            layer_alphas.append(layer_alpha)
            layer_Gs.append(layer_G)
            layer_oracle_Gs.append(layer_oracle_G)

        if score is not None and d_l > 1:
            if score_obs is not None and obs_min is not None:
                observed_l = score_obs[start:end] >= obs_min
                if observed_l.sum().item() > 1:
                    layer_spearmans.append(
                        spearman_corr(
                            score[start:end][observed_l],
                            grad_sq[start:end][observed_l],
                        )
                    )
            else:
                layer_spearmans.append(spearman_corr(score[start:end], grad_sq[start:end]))

    layer_alpha_mean, layer_alpha_min, layer_alpha_max = finite_summary(layer_alphas)
    layer_G_mean, layer_G_min, layer_G_max = finite_summary(layer_Gs)
    layer_oracle_G_mean, layer_oracle_G_min, layer_oracle_G_max = finite_summary(
        layer_oracle_Gs
    )

    if score is not None and score_obs is not None and obs_min is not None:
        observed = score_obs >= obs_min
        if observed.sum().item() > 1:
            spearman_score_energy = spearman_corr(score[observed], grad_sq[observed])
        else:
            spearman_score_energy = float("nan")
    else:
        spearman_score_energy = spearman_corr(score, grad_sq) if score is not None else float("nan")
    (
        layer_spearman_score_energy_mean,
        layer_spearman_score_energy_min,
        layer_spearman_score_energy_max,
    ) = finite_summary(layer_spearmans)

    jaccard_prev = jaccard_index(active, prev_active, d, diag_grad.device)
    retention_delta5 = float("nan")
    if active_history is not None and len(active_history) >= 5:
        lag5_record = active_history[-5]
        alpha_old = lag5_record["alpha"]
        if alpha_old == alpha_old and alpha_old > 0:
            old_active = lag5_record["active"].to(device=diag_grad.device, dtype=torch.long)
            alpha_future = grad_sq[old_active].sum().item() / total_energy
            retention_delta5 = alpha_future / alpha_old
    jaccard_lag5 = jaccard_index(active, lag5_active, d, diag_grad.device)

    return {
        "alpha": alpha,
        "G": G,
        "random_alpha": random_alpha,
        "random_G": random_G,
        "tail_energy_at_k": tail_energy,
        "saved_noise_at_k": saved_noise,
        "mse_margin_at_k": mse_margin,
        "oracle_alpha": oracle_alpha,
        "oracle_G": oracle_G,
        "irs_to_oracle_ratio": irs_to_oracle_ratio,
        "headroom_capture": headroom_capture,
        "oracle_overlap": oracle_overlap,
        "overlap_gain": overlap_gain,
        "obs_coverage": obs_coverage,
        "obs_mean": obs_mean,
        "rank_score_neg_frac": rank_score_neg_frac,
        "layer_alpha_mean": layer_alpha_mean,
        "layer_alpha_min": layer_alpha_min,
        "layer_alpha_max": layer_alpha_max,
        "layer_G_mean": layer_G_mean,
        "layer_G_min": layer_G_min,
        "layer_G_max": layer_G_max,
        "layer_oracle_G_mean": layer_oracle_G_mean,
        "layer_oracle_G_min": layer_oracle_G_min,
        "layer_oracle_G_max": layer_oracle_G_max,
        "jaccard_prev": jaccard_prev,
        "jaccard_lag5": jaccard_lag5,
        "retention_delta5": retention_delta5,
        "spearman_score_energy": spearman_score_energy,
        "layer_spearman_score_energy_mean": layer_spearman_score_energy_mean,
        "layer_spearman_score_energy_min": layer_spearman_score_energy_min,
        "layer_spearman_score_energy_max": layer_spearman_score_energy_max,
    }


def append_csv(path, row):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def main():
    print("==> Loading data..")
    trainloader, testloader = dataloader(args=args, path=args.path_to_data)

    # Computing the privacy budget
    print("==> Computing privacy budget..")
    sampling_rate = args.batchsize / len(trainloader.dataset)
    if args.sigma is None:
        sigma = get_noise_multiplier(
            target_epsilon=args.eps,
            target_delta=args.delta,
            sample_rate=sampling_rate,
            epochs=args.epochs,
        )
    else:
        sigma = float(args.sigma)
    print(f"Sigma: {sigma}")

    print("==> Building model..")
    net = build_model(
        args.model,
        gn_groups=args.gn_groups,
        gn_affine=args.gn_affine,
    ).to(**setup)

    net = extend(net)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    criterion = extend(criterion)

    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum)

    layer_slices, num_params = get_param_slices(net)

    score = None
    score_num = None
    score_obs = None
    permutations = None
    if args.method == "irs_free":
        if args.score_mode == "clamped_ema":
            score = torch.zeros(num_params, device=setup["device"])
        elif args.score_mode == "unclamped_exposure_ema":
            score_num = torch.zeros(num_params, device=setup["device"])
            score_obs = torch.zeros(num_params, device=setup["device"])
        permutations = []
        for start, end in layer_slices:
            d_l = end - start
            permutations.append(torch.randperm(d_l, device=setup["device"]))
    if args.method == "oracle_diag_support":
        print("==> WARNING: oracle_diag_support uses non-private diagnostic gradients.")

    best_acc = 0
    prev_active = None
    support_history = []
    active_history = []
    for e in range(args.epochs):
        print(
            f"Starting epoch {e + 1}/{args.epochs} for method={args.method}...",
            flush=True,
        )
        oracle_active_epoch = None
        if args.method == "oracle_diag_support":
            rng_state = capture_rng_state()
            try:
                oracle_diag_grad = compute_diag_gradient(
                    trainloader,
                    net,
                    num_params,
                    max_batches=args.diag_batches,
                    device_setup=setup,
                )
            finally:
                restore_rng_state(rng_state)
            rate = get_rate(e, 0, len(trainloader), args)
            active_count = num_params - int(rate * num_params)
            oracle_active_epoch = build_oracle_active_from_diag(
                oracle_diag_grad, active_count
            )

        train_loss, train_acc, mask, last_active, last_rho = train_with_rs(
            trainloader=trainloader,
            net=net,
            optimizer=optimizer,
            criterion=criterion,
            sigma=sigma,
            clip=args.clip,
            epoch=e,
            layer_slices=layer_slices,
            num_params=num_params,
            score=score,
            score_num=score_num,
            score_obs=score_obs,
            permutations=permutations,
            oracle_active_epoch=oracle_active_epoch,
        )

        test_loss, test_acc = test(testloader=testloader, net=net)

        cur_eps = get_epsilon(
            sigma=sigma,
            sampling_rate=sampling_rate,
            epochs=e + 1,
            delta=args.delta,
        )

        if test_acc > best_acc:
            best_acc = test_acc

        rho_cur = last_rho

        if (not args.no_diagnostics) and ((e + 1) % args.diag_every == 0):
            obs_min = 1.0 - args.score_beta
            rank_score = get_rank_score(score, score_num, score_obs, obs_min)
            rng_state = capture_rng_state()
            try:
                diag_grad = compute_diag_gradient(
                    trainloader,
                    net,
                    num_params,
                    max_batches=args.diag_batches,
                    device_setup=setup,
                )
                diag = compute_support_diagnostics(
                    diag_grad,
                    last_active,
                    rho_cur,
                    sigma,
                    args.clip,
                    args.batchsize,
                    layer_slices=layer_slices,
                    score=rank_score,
                    score_obs=score_obs,
                    obs_min=obs_min,
                    prev_active=prev_active,
                    lag5_active=support_history[-5]
                    if len(support_history) >= 5
                    else None,
                    active_history=active_history,
                )
            finally:
                restore_rng_state(rng_state)
            active_history.append(
                {
                    "epoch": e + 1,
                    "active": last_active.detach().cpu().clone(),
                    "alpha": diag["alpha"],
                }
            )
        else:
            diag = nan_support_diagnostics()

        row = {
            "epoch": e + 1,
            "method": args.method,
            "dataset": args.dataset,
            "model": args.model,
            "gn_groups": args.gn_groups,
            "gn_affine": args.gn_affine,
            "score_mode": args.score_mode if args.method == "irs_free" else "",
            "non_private_support": int(args.method == "oracle_diag_support"),
            "seed": args.seed,
            "eps_target": args.eps,
            "epsilon_cur": cur_eps,
            "delta": args.delta,
            "sigma": sigma,
            "lr": args.lr,
            "momentum": args.momentum,
            "clip": args.clip,
            "batchsize": args.batchsize,
            "batch_partitions": args.batch_partitions,
            "num_workers": args.num_workers,
            "sampling_scheme": getattr(args, "sampling_scheme", "fixed_shuffle"),
            "final_rate": args.final_rate,
            "rho": rho_cur,
            "rs_rate": len(mask) / num_params,
            "test_acc": test_acc,
            "best_acc": best_acc,
            "train_acc": train_acc,
            "train_loss": train_loss,
            **diag,
        }
        append_csv(args.log_csv, row)
        prev_active = last_active.detach().cpu().clone()
        support_history.append(prev_active)

        print(
            f"Epoch: {e + 1}/{args.epochs}; Epsilon: {cur_eps:.3f}; "
            f"RS rate: {len(mask) / num_params:.2f}; Test acc.: {test_acc:.1f}; "
            f"Best acc.: {best_acc:.1f}",
            flush=True,
        )


def train_with_rs(
    trainloader,
    net,
    optimizer,
    criterion,
    sigma,
    clip,
    epoch,
    layer_slices,
    num_params,
    score,
    score_num,
    score_obs,
    permutations,
    oracle_active_epoch,
):
    train_loss_data = 0
    correct = 0
    total = 0

    net.train()
    gradient = torch.zeros(size=[num_params]).to(**setup)
    mini_batch = 0
    num_iters = len(trainloader)
    refresh_interval = max(1, num_iters // args.refresh)
    effective_batch_partitions = (
        1 if args.sampling_scheme == "poisson" else args.batch_partitions
    )
    poisson_batch_sizes = []
    poisson_microbatch_counts = []
    dp_steps = 0
    mask = torch.empty(0, dtype=torch.long, device=setup["device"])
    last_active = torch.arange(num_params, device=setup["device"], dtype=torch.long)
    last_rho = 1.0
    is_active = torch.ones(num_params, dtype=torch.bool, device=setup["device"])

    for iterations, (data, targets) in enumerate(trainloader):
        if iterations % refresh_interval == 0:
            rate = get_rate(epoch, iterations, num_iters, args)
            rho = 1.0 - rate

            if args.method == "full":
                last_active = torch.arange(
                    num_params, device=setup["device"], dtype=torch.long
                )
                mask = torch.empty(0, dtype=torch.long, device=setup["device"])
                is_active = torch.ones(
                    num_params, dtype=torch.bool, device=setup["device"]
                )

            elif args.method == "rs":
                mask = build_random_mask(num_params, rate, setup["device"])
                is_active = torch.ones(
                    num_params, dtype=torch.bool, device=setup["device"]
                )
                is_active[mask] = False
                last_active = torch.where(is_active)[0]

            elif args.method == "irs_free":
                obs_min = 1.0 - args.score_beta
                rank_score = get_rank_score(score, score_num, score_obs, obs_min)
                if args.score_mode == "clamped_ema":
                    cold_start = (epoch == 0) or (score.abs().sum() < 1e-12)
                else:
                    cold_start = (epoch == 0) or (score_obs.max() < obs_min)
                if cold_start:
                    mask = build_random_mask(num_params, rate, setup["device"])
                    is_active = torch.ones(
                        num_params, dtype=torch.bool, device=setup["device"]
                    )
                    is_active[mask] = False
                    last_active = torch.where(is_active)[0]
                else:
                    last_active = build_irs_active_from_score(
                        score=rank_score,
                        layer_slices=layer_slices,
                        rho=rho,
                        explore_frac=args.explore_frac,
                        epoch=epoch,
                        permutations=permutations,
                    )
                    mask, is_active = active_to_mask(
                        last_active, num_params, setup["device"]
                    )

            elif args.method == "oracle_diag_support":
                last_active = oracle_active_epoch.to(
                    device=setup["device"], dtype=torch.long
                )
                mask, is_active = active_to_mask(
                    last_active, num_params, setup["device"]
                )

            last_rho = last_active.numel() / num_params

        data = data.to(**setup)
        targets = targets.to(device=setup["device"])
        if args.sampling_scheme == "poisson":
            poisson_batch_sizes.append(int(data.shape[0]))
            if args.max_microbatch_size > 0:
                micro_count = (
                    int(data.shape[0]) + args.max_microbatch_size - 1
                ) // args.max_microbatch_size
            else:
                micro_count = 1
            poisson_microbatch_counts.append(int(micro_count))

        for mb_data, mb_targets in iter_microbatches(
            data, targets, args.max_microbatch_size
        ):
            if mb_data.shape[0] == 0:
                continue

            # training
            optimizer.zero_grad(set_to_none=True)

            # computing gradients
            pred = net(mb_data)
            loss = criterion(input=pred, target=mb_targets)
            batch_grad = []
            with backpack(BatchGrad()):
                loss.backward()
            for p in net.parameters():
                batch_grad.append(p.grad_batch.reshape(p.grad_batch.shape[0], -1))
                del p.grad_batch

            # clipping gradients
            batch_grad = torch.cat(batch_grad, dim=1)
            if mask.numel() > 0:
                batch_grad[:, mask] = 0
            norm = torch.norm(batch_grad, dim=1)
            scale = torch.clamp(clip / (norm + 1e-12), max=1)
            gradient += (batch_grad * scale.view(-1, 1)).sum(dim=0)

            train_loss_data += loss.item()
            predicted = pred.argmax(1)
            correct += predicted.eq(mb_targets).sum().item()
            total += mb_targets.shape[0]

            del pred, loss, batch_grad, norm, scale

        # For Poisson sampling, each DataLoader item is one logical Poisson
        # batch. Microbatches above are only a BackPACK memory implementation
        # detail; the DP noise draw and optimizer step happen once here.
        # optimization
        mini_batch += 1
        if mini_batch == effective_batch_partitions:
            gradient = gradient / args.batchsize
            mini_batch = 0

            # perturbation
            noise = torch.normal(
                0, sigma * clip / args.batchsize, size=gradient.shape
            ).to(**setup)
            noise[mask] = 0
            gradient += noise

            # SCORE UPDATE: post-noise, post-processing only
            if args.method == "irs_free" and args.score_mode == "clamped_ema":
                noise_var = (sigma * clip / args.batchsize) ** 2
                active_idx = torch.where(is_active)[0]
                score[active_idx] = (
                    args.score_beta * score[active_idx]
                    + (1.0 - args.score_beta)
                    * torch.clamp(
                        gradient[active_idx].detach() ** 2 - noise_var,
                        min=0.0,
                    )
                )
            elif args.method == "irs_free" and args.score_mode == "unclamped_exposure_ema":
                noise_var = (sigma * clip / args.batchsize) ** 2
                active_idx = torch.where(is_active)[0]
                score_num.mul_(args.score_beta)
                score_obs.mul_(args.score_beta)
                raw_energy = gradient[active_idx].detach() ** 2 - noise_var
                score_num[active_idx] += (1.0 - args.score_beta) * raw_energy
                score_obs[active_idx] += 1.0 - args.score_beta

            # replace non-private gradient with private gradient
            offset = 0
            for p in net.parameters():
                shape = p.grad.shape
                numel = p.grad.numel()
                p.grad.data = gradient[offset : offset + numel].view(shape)
                offset += numel

            if args.momentum != 0 and args.method in {"rs", "irs_free"}:
                zero_inactive_momentum(optimizer, mask, layer_slices)
            optimizer.step()
            gradient = torch.zeros(size=[num_params]).to(**setup)
            dp_steps += 1

    if args.sampling_scheme == "poisson":
        print_poisson_summary(poisson_batch_sizes, poisson_microbatch_counts)
        print(
            f"[POISSON_STEP_CHECK] logical_steps={len(poisson_batch_sizes)} "
            f"dp_steps={dp_steps}",
            flush=True,
        )
        assert dp_steps == len(poisson_batch_sizes), (
            f"Poisson DP step mismatch: dp_steps={dp_steps}, "
            f"logical_batches={len(poisson_batch_sizes)}"
        )

    return (
        train_loss_data / max(total, 1),
        100.0 * correct / total,
        mask,
        last_active,
        last_rho,
    )


def test(testloader, net):
    test_loss = 0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss(reduction="mean")
    net.eval()
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs = inputs.to(**setup)
            targets = targets.to(device=setup["device"])
            pred = net(inputs)
            loss = criterion(pred, targets)
            test_loss += loss.item()
            predicted = pred.argmax(1)
            total += targets.shape[0]
            correct += predicted.eq(targets).sum().item()

    acc = 100.0 * correct / total
    return test_loss / len(testloader), acc


if __name__ == "__main__":
    main()
