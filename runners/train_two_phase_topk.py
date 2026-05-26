"""Two-phase coordinate support selection for RandomSparsification experiments.

This script keeps the manual Backpack per-sample-gradient training style from
``train.py`` and adds a learned coordinate support variant:

1. Phase 1 runs full DP-SGD and records noised/scaled DP gradients.
2. The top-k coordinates are selected from the private Phase 1 scores.
3. Phase 2 masks per-sample gradients to the selected coordinates before
   clipping, then adds Gaussian noise only on the selected coordinates.

The implementation is intentionally separate from ``train.py`` so the original
random sparsification baseline remains unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from backpack import backpack, extend
from backpack.extensions import BatchGrad
from opacus.accountants.utils import get_noise_multiplier
from rs_model_utils import MODEL_CHOICES, build_model
from rs_core5.config import experiment_config_from_args
from rs_core5.data import iter_microbatches
from rs_core5.diagnostics.clipping_bias import (
    clipping_bias_row_from_sums,
    clipping_bias_warning_row,
    summarize_clipping_bias_rows,
    write_clipping_bias_diagnostics,
)
from rs_core5.diagnostics.capture import init_capture_state, summarize_capture_state
from rs_core5.diagnostics.oracle_energy import (
    oracle_energy_rows_from_tensors,
    parse_rho_grid,
    write_oracle_energy_outputs,
)
from rs_core5.diagnostics.poisson import print_poisson_summary
from rs_core5.diagnostics.rate_proxy import (
    parse_rate_proxy_grid,
    write_rate_proxy_csv,
)
from rs_core5.diagnostics.support_quality import (
    diagnostic_metrics,
    prefix_diagnostic_metrics,
    support_energy_diagnostics,
    support_quality_metrics,
)
from rs_core5.masks.coordinate import (
    fixed_rank_permutation_scoped,
    fixed_rank_support_scoped,
    mask_from_score,
    mask_from_fixed_rank_permutation,
    mask_from_ranking,
    mix_with_uniform,
    random_support_scoped,
    rank_based_weights,
    score_tensor_from_state,
)
from rs_core5.masks.diagnostics import (
    active_frequency_diagnostics,
    biased_sampling_entropy_summary,
)
from rs_core5.masks.layer_budget import (
    layer_budget_counts,
    layer_budget_entropy_norm,
    layer_budget_json,
    mask_from_layer_budget_permutation,
    random_layer_permutations,
)
from rs_core5.masks.resampling import (
    biased_random_support_scoped,
    hybrid_exploration_support_scoped,
    resampled_support_scoped,
)
from rs_core5.masks.schedules import active_rate_for_phase2_epoch
from rs_core5.methods.results import build_two_phase_result_row
from rs_core5.models.parameters import num_parameters, parameter_slices
from rs_core5.io.cache import load_phase1_cache, phase1_cache_path, save_phase1_cache
from rs_core5.io.csv import append_result_row, append_rows_csv
from rs_core5.io.paths import default_oracle_energy_output_dir, default_run_output_dir
from rs_core5.privacy import calibrate_two_phase_noise, get_epsilon_for_segments
from rs_core5.seed import get_rng_state, set_rng_state, set_seed
from utils import dataloader


PAPER_METHOD_ALIASES = {
    "paper_full": "full",
    "paper_random_fixed": "warmstart_random_topk",
    "paper_random_refreshed": "resampled_random_gradual",
    "paper_rs_gradual": "warmstart_random_gradual",
    "paper_warmup_topk": "learned_topk",
}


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
    default=False,
    help="Download CIFAR-10 if it is not already present under --path-to-data.",
)
parser.add_argument(
    "--method",
    default="learned_topk",
    choices=[
        "full",
        "warmstart_random_topk",
        "learned_topk",
        "warmstart_random_gradual",
        "learned_gradual",
        "score_biased_random_gradual",
        "warmstart_biased_random_gradual",
        "score_biased_fixed_rank_gradual",
        "score_biased_resampled_gradual",
        "resampled_random_gradual",
        "score_biased_periodic_fixed_rank_gradual",
        "score_biased_hybrid_exploration_gradual",
        "layer_budget_random_gradual",
        *PAPER_METHOD_ALIASES,
    ],
)
parser.add_argument("--epochs", default=90, type=int)
parser.add_argument("--phase1-epochs", default=27, type=int)
parser.add_argument("--phase1-eps-frac", default=0.3, type=float)
parser.add_argument("--active-rate", default=0.2, type=float)
parser.add_argument(
    "--initial-active-rate",
    default=1.0,
    type=float,
    help="Initial Phase 2 active coordinate rate for gradual sparse methods.",
)
parser.add_argument(
    "--score-mode",
    default="denoised_l2_sq",
    choices=["mean_abs", "rms", "denoised_l2_sq"],
    help="Coordinate score mode. The paper uses denoised_l2_sq for TP-TopK.",
)
parser.add_argument(
    "--denoised-clamp",
    action="store_true",
    default=False,
    help="Clamp denoised_l2_sq scores at zero. Default leaves denoised scores unclamped.",
)
parser.add_argument("--lr", default=0.1, type=float)
parser.add_argument("--momentum", default=0.0, type=float)
parser.add_argument("--batchsize", default=1000, type=int)
parser.add_argument(
    "--max-microbatch-size",
    default=64,
    type=int,
    help=(
        "Maximum number of examples BackPACK sees at once inside each physical "
        "DataLoader batch. Set <=0 to disable runner-side microbatch splitting."
    ),
)
parser.add_argument(
    "--test-batchsize",
    default=None,
    type=int,
    help="Evaluation batch size. Defaults to batchsize // batch_partitions.",
)
parser.add_argument("--batch_partitions", default=2, type=int)
parser.add_argument("--num-workers", default=0, type=int)
parser.add_argument(
    "--sampling-scheme",
    default="fixed_shuffle",
    choices=["poisson", "fixed_shuffle"],
    help="Training sampler. poisson independently samples every DP step.",
)
parser.add_argument("--clip", default=1.0, type=float)
parser.add_argument("--eps", default=3.0, type=float)
parser.add_argument(
    "--sigma",
    default=None,
    type=float,
    help="If set, use this noise multiplier instead of calibrating from --eps.",
)
parser.add_argument("--delta", default=1e-5, type=float)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--output-csv", default="", type=str)
parser.add_argument(
    "--selection-scope",
    default="global",
    choices=["global", "layerwise"],
    help="Select active coordinates globally or separately within each parameter tensor.",
)
parser.add_argument(
    "--bias-scope",
    default=None,
    choices=["global", "layerwise"],
    help="Scope for biased-random support sampling. Defaults to --selection-scope.",
)
parser.add_argument(
    "--bias-score-source",
    default="learned",
    choices=["learned", "warmup"],
    help="Score source for biased-random support sampling.",
)
parser.add_argument(
    "--bias-lambda",
    default=0.1,
    type=float,
    help="Mixture weight for rank-based biased sampling; 0 is uniform random.",
)
parser.add_argument(
    "--bias-gamma",
    default=1.0,
    type=float,
    help="Rank-decay exponent for biased random support sampling.",
)
parser.add_argument(
    "--bias-c0",
    default=10.0,
    type=float,
    help="Rank smoothing constant for biased random support sampling.",
)
parser.add_argument(
    "--support-refresh",
    default="resampled",
    choices=["fixed_rank", "resampled", "periodic_fixed_rank"],
    help=(
        "Support refresh mechanism for biased/random gradual methods. "
        "fixed_rank samples one permutation before Phase 2 and takes prefixes; "
        "resampled samples a new support each Phase 2 epoch; "
        "periodic_fixed_rank samples one fixed-rank permutation every "
        "--refresh-period Phase 2 epochs."
    ),
)
parser.add_argument(
    "--refresh-period",
    default=5,
    type=int,
    help="Phase 2 epochs between support permutation refreshes.",
)
parser.add_argument(
    "--hybrid-biased-rate",
    default=0.3,
    type=float,
    help="Final active-rate share from fixed-rank biased support for hybrid method.",
)
parser.add_argument(
    "--hybrid-random-rate",
    default=0.2,
    type=float,
    help="Final active-rate share from random exploration support for hybrid method.",
)
parser.add_argument(
    "--layer-budget-lambda",
    default=0.0,
    type=float,
    help="Mixture weight for score-energy layer budget allocation.",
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
parser.add_argument(
    "--phase1-cache-dir",
    default="",
    type=str,
    help="Directory for reusing Phase 1 model, optimizer, score, and RNG state.",
)
parser.add_argument(
    "--recompute-phase1-cache",
    action="store_true",
    default=False,
    help="Ignore an existing Phase 1 cache file and overwrite it after Phase 1.",
)
parser.add_argument(
    "--record-phase2-capture",
    action="store_true",
    default=False,
    help=(
        "Record a non-private Phase 2 full-gradient proxy energy capture "
        "diagnostic for the current support."
    ),
)
parser.add_argument(
    "--phase2-capture-csv",
    default="",
    type=str,
    help="Optional CSV path for per-epoch Phase 2 energy capture diagnostics.",
)
parser.add_argument(
    "--mask-history-dir",
    default=None,
    type=str,
    help=(
        "If set, save Phase 2 active indices per epoch to this directory "
        "as one .npz per run. Default: None (no saving, no overhead). "
        "Used for post-hoc trajectory coverage analysis."
    ),
)
parser.add_argument(
    "--rate-proxy-csv",
    default="",
    type=str,
    help=(
        "Optional CSV path for DP-visible score based active-rate diagnostics. "
        "Records tail_energy, active_noise, saved_noise, MSE_proxy, and "
        "mse_margin over --rate-proxy-grid after Phase 1."
    ),
)
parser.add_argument(
    "--rate-proxy-grid",
    default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    type=str,
    help="Comma-separated active-rate candidates for --rate-proxy-csv.",
)
parser.add_argument(
    "--log-oracle-energy-curve",
    action="store_true",
    default=False,
    help=(
        "Write a non-private post-hoc oracle energy-capture curve after "
        "Phase 1. This diagnostic uses clean eval gradients and must not be "
        "used for training or privacy accounting."
    ),
)
parser.add_argument(
    "--oracle-energy-rho-grid",
    default="0.05,0.1,0.2,0.3,0.5,0.8,1.0",
    type=str,
    help="Comma-separated rho values for --log-oracle-energy-curve.",
)
parser.add_argument(
    "--oracle-energy-max-batches",
    default=1,
    type=int,
    help="Maximum eval/test batches for the oracle energy diagnostic.",
)
parser.add_argument(
    "--oracle-energy-output-dir",
    default="",
    type=str,
    help=(
        "Output directory for oracle_energy_capture_curve.csv/json. "
        "Defaults to the run output directory inferred from --output-csv."
    ),
)
parser.add_argument(
    "--log-clipping-bias-diagnostic",
    action="store_true",
    default=False,
    help=(
        "Record non-private per-example clipping-bias diagnostics during "
        "Phase 2. For post-hoc diagnostics only."
    ),
)
parser.add_argument(
    "--clipping-bias-eval-every",
    default=1,
    type=int,
    help="Phase 2 epoch interval for --log-clipping-bias-diagnostic.",
)
parser.add_argument(
    "--clipping-bias-max-batches",
    default=1,
    type=int,
    help="Maximum eval/test batches per clipping-bias diagnostic checkpoint.",
)
parser.add_argument(
    "--clipping-bias-output-dir",
    default=None,
    type=str,
    help=(
        "Output directory for clipping_bias_diagnostic.csv/json. "
        "Defaults to the run output directory inferred from --output-csv."
    ),
)
parser.add_argument(
    "--record-clean-diagnostics",
    action="store_true",
    default=False,
    help=(
        "Record non-private clean-gradient support diagnostics before Phase 2. "
        "Enabled implicitly for oracle methods."
    ),
)
parser.add_argument(
    "--run-sanity-checks",
    action="store_true",
    default=False,
    help="Run small local assertions for mask selection and clipping order, then exit.",
)

args = parser.parse_args()
args.requested_method = args.method
args.method = PAPER_METHOD_ALIASES.get(args.method, args.method)

setup = {
    "device": torch.device("cuda") if torch.cuda.is_available() else "cpu",
    "dtype": torch.float32,
}


def assign_flat_grad(net: nn.Module, flat_grad: torch.Tensor) -> None:
    offset = 0
    for parameter in net.parameters():
        numel = parameter.numel()
        parameter.grad = flat_grad[offset : offset + numel].view_as(parameter).clone()
        offset += numel


def _zero_inactive_momentum(
    optimizer: torch.optim.SGD,
    active_mask: torch.Tensor,
    net: nn.Module,
) -> None:
    """Zero SGD momentum buffer for inactive coordinates before each optimizer step.

    Without this, inactive-coordinate momentum from Phase 1 decays but still
    produces a nonzero velocity update: v = momentum * v_prev + 0, p -= lr * v.
    Zeroing the buffer each step ensures inactive parameters are truly frozen.
    Only needed when momentum != 0 and active_mask is not all-ones, but safe to
    call unconditionally.
    """
    offset = 0
    for param in net.parameters():
        numel = param.numel()
        state = optimizer.state.get(param)
        if state is not None:
            buf = state.get("momentum_buffer")
            if buf is not None:
                param_mask = active_mask[offset : offset + numel].view_as(param)
                buf.mul_(param_mask)
        offset += numel


def collect_batch_grad(
    *,
    net: nn.Module,
    criterion,
    data: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred = net(data)
    loss = criterion(input=pred, target=targets)
    with backpack(BatchGrad()):
        loss.backward()
    batch_grad = []
    missing_grad_batch = []
    for name, parameter in net.named_parameters():
        if not hasattr(parameter, "grad_batch"):
            missing_grad_batch.append(name)
            continue
        batch_grad.append(parameter.grad_batch.reshape(parameter.grad_batch.shape[0], -1))
        del parameter.grad_batch
    if missing_grad_batch:
        raise RuntimeError(
            "Backpack BatchGrad did not produce grad_batch for parameters: "
            f"{missing_grad_batch}. This usually means the selected model has "
            "a layer with trainable parameters unsupported by Backpack in this "
            "runner. For GroupNorm models, use non-affine GroupNorm."
        )
    return pred, loss, torch.cat(batch_grad, dim=1)


def dp_epoch(
    *,
    trainloader,
    net: nn.Module,
    optimizer,
    criterion,
    sigma: float,
    clip: float,
    active_mask: torch.Tensor,
    score_state: dict[str, torch.Tensor | int | float] | None = None,
    capture_state: dict[str, float | int] | None = None,
) -> tuple[float, float, int]:
    train_loss = 0.0
    correct = 0
    total = 0
    num_params = num_parameters(net)
    gradient = torch.zeros(size=[num_params]).to(**setup)
    full_gradient_proxy = (
        torch.zeros(size=[num_params]).to(**setup)
        if capture_state is not None
        else None
    )
    mini_batch = 0
    dp_steps = 0
    effective_batch_partitions = (
        1 if args.sampling_scheme == "poisson" else args.batch_partitions
    )
    poisson_batch_sizes = []
    poisson_microbatch_counts = []

    net.train()
    for data, targets in trainloader:
        if args.sampling_scheme == "poisson":
            poisson_batch_sizes.append(int(data.shape[0]))
            if args.max_microbatch_size > 0:
                micro_count = (
                    int(data.shape[0]) + args.max_microbatch_size - 1
                ) // args.max_microbatch_size
            else:
                micro_count = 1
            poisson_microbatch_counts.append(int(micro_count))

        data = data.to(**setup)
        targets = targets.to(device=setup["device"])

        for mb_data, mb_targets in iter_microbatches(
            data, targets, args.max_microbatch_size
        ):
            if mb_data.shape[0] == 0:
                continue
            optimizer.zero_grad(set_to_none=True)

            pred, loss, batch_grad = collect_batch_grad(
                net=net,
                criterion=criterion,
                data=mb_data,
                targets=mb_targets,
            )

            if capture_state is not None and full_gradient_proxy is not None:
                full_norm = torch.norm(batch_grad, dim=1)
                full_scale = torch.clamp(clip / (full_norm + 1e-12), max=1.0)
                full_gradient_proxy += (
                    batch_grad * full_scale.view(-1, 1)
                ).sum(dim=0)

            masked_batch_grad = batch_grad * active_mask.view(1, -1)
            norm = torch.norm(masked_batch_grad, dim=1)
            scale = torch.clamp(clip / (norm + 1e-12), max=1.0)
            gradient += (masked_batch_grad * scale.view(-1, 1)).sum(dim=0)

            train_loss += loss.item()
            predicted = pred.argmax(1)
            correct += predicted.eq(mb_targets).sum().item()
            total += mb_data.shape[0]

            del pred, loss, batch_grad, masked_batch_grad, norm, scale

        # For Poisson sampling, each DataLoader item is one logical Poisson
        # batch. Microbatches above are only a BackPACK memory implementation
        # detail; the DP noise draw and optimizer step happen once here.
        mini_batch += 1
        if mini_batch == effective_batch_partitions:
            gradient = gradient / args.batchsize
            if capture_state is not None and full_gradient_proxy is not None:
                full_gradient_proxy = full_gradient_proxy / args.batchsize
                projected_gradient = full_gradient_proxy * active_mask
                full_energy = float(full_gradient_proxy.pow(2).sum().item())
                projected_energy = float(projected_gradient.pow(2).sum().item())
                capture_state["full_energy_sum"] += full_energy
                capture_state["projected_energy_sum"] += projected_energy
                if full_energy > 0:
                    capture_state["capture_sum"] += projected_energy / full_energy
                capture_state["steps"] += 1

            noise_std = sigma * clip / args.batchsize
            noise = torch.normal(0, noise_std, size=gradient.shape).to(**setup)
            noise *= active_mask
            gradient += noise

            if score_state is not None:
                score_state["abs"] += gradient.detach().abs()
                score_state["sq"] += gradient.detach().pow(2)
                score_state["steps"] += 1
                score_state["noise_floor"] += noise_std**2

            assign_flat_grad(net, gradient)
            _zero_inactive_momentum(optimizer, active_mask, net)
            optimizer.step()

            gradient = torch.zeros(size=[num_params]).to(**setup)
            if capture_state is not None:
                full_gradient_proxy = torch.zeros(size=[num_params]).to(**setup)
            mini_batch = 0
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

    return train_loss / max(total, 1), 100.0 * correct / total, dp_steps


def test(testloader, net: nn.Module) -> tuple[float, float]:
    test_loss = 0.0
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
    return test_loss / len(testloader), 100.0 * correct / total


def clean_average_gradient(
    *,
    net: nn.Module,
    criterion,
    batch,
) -> torch.Tensor:
    was_training = net.training
    net.eval()
    net.zero_grad(set_to_none=True)
    data, targets = batch
    data = data.to(**setup)
    targets = targets.to(device=setup["device"])
    _, _, batch_grad = collect_batch_grad(
        net=net,
        criterion=criterion,
        data=data,
        targets=targets,
    )
    clean_grad = batch_grad.mean(dim=0).detach()
    net.zero_grad(set_to_none=True)
    if was_training:
        net.train()
    return clean_grad


def flat_parameter_gradient(net: nn.Module) -> torch.Tensor:
    parts = []
    for parameter in net.parameters():
        if parameter.grad is None:
            parts.append(torch.zeros(parameter.numel(), device=setup["device"]))
        else:
            parts.append(parameter.grad.detach().reshape(-1).to(device=setup["device"]))
    return torch.cat(parts) if parts else torch.zeros(0, device=setup["device"])


def clean_eval_average_gradient(
    *,
    net: nn.Module,
    criterion,
    testloader,
    max_batches: int,
) -> torch.Tensor:
    was_training = net.training
    net.eval()
    net.zero_grad(set_to_none=True)
    grad_sum = None
    batches = 0
    for data, targets in testloader:
        if max_batches > 0 and batches >= max_batches:
            break
        data = data.to(**setup)
        targets = targets.to(device=setup["device"])
        net.zero_grad(set_to_none=True)
        loss = criterion(input=net(data), target=targets)
        loss.backward()
        batch_size = max(1, int(targets.shape[0]))
        flat_grad = flat_parameter_gradient(net) / float(batch_size)
        if grad_sum is None:
            grad_sum = torch.zeros_like(flat_grad)
        grad_sum.add_(flat_grad)
        batches += 1
    net.zero_grad(set_to_none=True)
    if was_training:
        net.train()
    if grad_sum is None or batches <= 0:
        raise RuntimeError("Oracle energy diagnostic could not read any eval batches.")
    return (grad_sum / float(batches)).detach()


def write_oracle_energy_curve(
    *,
    net: nn.Module,
    criterion,
    testloader,
    score: torch.Tensor,
    selected_mask: torch.Tensor,
    rho_grid: list[float],
    output_dir: Path,
) -> dict[str, str]:
    print(
        "WARNING: Oracle energy capture uses non-private clean gradients. "
        "For post-hoc diagnostics only.",
        flush=True,
    )
    clean_grad = clean_eval_average_gradient(
        net=net,
        criterion=criterion,
        testloader=testloader,
        max_batches=args.oracle_energy_max_batches,
    )
    rows = oracle_energy_rows_from_tensors(
        score=score,
        clean_grad=clean_grad,
        rho_grid=rho_grid,
        selected_active_dim=int(selected_mask.sum().item()),
    )
    paths = write_oracle_energy_outputs(
        output_dir=output_dir,
        rows=rows,
        metadata={
            "method": args.requested_method,
            "method_canonical": args.method,
            "dataset": args.dataset,
            "model": args.model,
            "seed": args.seed,
            "eps_target": args.eps,
            "phase1_epochs": args.phase1_epochs,
            "active_rate_target": args.active_rate,
            "oracle_energy_max_batches": args.oracle_energy_max_batches,
        },
    )
    net.zero_grad(set_to_none=True)
    return paths


def clear_grad_state(net: nn.Module) -> None:
    for parameter in net.parameters():
        parameter.grad = None
        if hasattr(parameter, "grad_sample"):
            parameter.grad_sample = None


def compute_clipping_bias_diagnostic(
    *,
    net: nn.Module,
    eval_loader,
    criterion,
    mask: torch.Tensor,
    score_numel: int,
    C2: float,
    sigma2: float,
    batch_size: int,
    active_dim: int,
    max_batches: int,
) -> dict[str, float | int | str]:
    was_training = net.training
    net.eval()
    clear_grad_state(net)
    mask = mask.to(device=setup["device"], dtype=torch.float32).view(-1)
    ambient_dim = int(mask.numel())
    if ambient_dim != int(score_numel):
        raise ValueError(
            "Clipping-bias diagnostic mask/score size mismatch: "
            f"mask.numel()={ambient_dim}, score.numel()={score_numel}"
        )

    sum_unclipped = torch.zeros_like(mask)
    sum_clipped = torch.zeros_like(mask)
    sum_norm = 0.0
    sum_residual = 0.0
    sum_clipped_indicator = 0.0
    total_examples = 0
    n_batches = 0

    if eval_loader is None:
        print(
            "WARNING: no eval/test dataloader found; skipping clipping-bias diagnostic.",
            flush=True,
        )
        return clipping_bias_warning_row(
            total_examples=0,
            n_batches=0,
            active_dim=active_dim,
            ambient_dim=ambient_dim,
            C2=C2,
            sigma2=sigma2,
            batch_size=batch_size,
            dp_noise_energy=0.0,
            warning="no eval/test dataloader found",
        )

    for data, targets in eval_loader:
        if max_batches > 0 and n_batches >= max_batches:
            break
        data = data.to(**setup)
        targets = targets.to(device=setup["device"])
        n_batches += 1
        for mb_data, mb_targets in iter_microbatches(
            data,
            targets,
            args.max_microbatch_size,
        ):
            if mb_data.shape[0] == 0:
                continue
            clear_grad_state(net)
            _, _, batch_grad = collect_batch_grad(
                net=net,
                criterion=criterion,
                data=mb_data,
                targets=mb_targets,
            )
            if batch_grad.shape[1] != ambient_dim or batch_grad.shape[1] != int(score_numel):
                included = [name for name, _parameter in net.named_parameters()]
                raise ValueError(
                    "Clipping-bias diagnostic gradient/score/mask size mismatch: "
                    f"grad_flat_dim={batch_grad.shape[1]}, "
                    f"score_numel={score_numel}, mask_numel={ambient_dim}, "
                    f"included_parameters={included}"
                )
            h = batch_grad.detach() * mask.view(1, -1)
            norms = torch.linalg.vector_norm(h, dim=1)
            coef = torch.clamp(float(C2) / (norms + 1e-12), max=1.0)
            h_clipped = h * coef.view(-1, 1)
            sum_unclipped.add_(h.sum(dim=0))
            sum_clipped.add_(h_clipped.sum(dim=0))
            sum_norm += float(norms.sum().item())
            sum_residual += float(torch.clamp(norms - float(C2), min=0.0).sum().item())
            sum_clipped_indicator += float((norms > float(C2)).float().sum().item())
            total_examples += int(mb_data.shape[0])

    clear_grad_state(net)
    if was_training:
        net.train()
    else:
        net.eval()

    return clipping_bias_row_from_sums(
        sum_unclipped=sum_unclipped,
        sum_clipped=sum_clipped,
        sum_norm=sum_norm,
        sum_residual=sum_residual,
        sum_clipped_indicator=sum_clipped_indicator,
        total_examples=total_examples,
        n_batches=n_batches,
        active_dim=active_dim,
        ambient_dim=ambient_dim,
        C2=C2,
        sigma2=sigma2,
        batch_size=batch_size,
    )


def append_result(row: dict) -> None:
    append_result_row(args.output_csv, row)


def run_sanity_checks() -> None:
    slices = [("p1", 0, 4), ("p2", 4, 6)]
    score = torch.tensor([1, 2, 3, 4, 10, 20], device=setup["device"])
    mask = mask_from_score(
        score=score.float(),
        active_rate=0.5,
        total_params=6,
        slices=slices,
        selection_scope="layerwise",
        device=setup["device"],
    )
    expected_mask = torch.tensor([0, 0, 1, 1, 0, 1], device=setup["device"]).float()
    assert torch.equal(mask, expected_mask), (mask, expected_mask)

    g = torch.tensor([[3.0, 4.0, 100.0]], device=setup["device"])
    m = torch.tensor([1.0, 1.0, 0.0], device=setup["device"])
    clip = 5.0
    masked = g * m.view(1, -1)
    scale = torch.clamp(clip / (torch.norm(masked, dim=1) + 1e-12), max=1.0)
    freeze_then_clip = (masked * scale.view(-1, 1))[0]
    full_scale = torch.clamp(clip / (torch.norm(g, dim=1) + 1e-12), max=1.0)
    clip_then_freeze = (g * full_scale.view(-1, 1) * m.view(1, -1))[0]
    assert torch.allclose(freeze_then_clip, m * g[0])
    assert not torch.allclose(freeze_then_clip, clip_then_freeze)
    weights = rank_based_weights(score.float(), gamma=1.0, c0=10.0)
    assert weights[5] > weights[4] > weights[3] > weights[0]
    mixed_uniform = mix_with_uniform(weights, bias_lambda=0.0)
    assert torch.allclose(mixed_uniform, torch.ones_like(weights) / weights.numel())
    biased_mask = biased_random_support_scoped(
        score=score.float(),
        active_rate=0.5,
        total_params=6,
        slices=slices,
        selection_scope="layerwise",
        bias_lambda=0.2,
        bias_gamma=1.0,
        bias_c0=10.0,
    )
    assert int(biased_mask.sum().item()) == 3

    uniform_score = torch.arange(10, device=setup["device"], dtype=torch.float32)
    uniform_grad = torch.ones(10, device=setup["device"])
    rows = oracle_energy_rows_from_tensors(
        score=uniform_score,
        clean_grad=uniform_grad,
        rho_grid=[0.5, 1.0],
        selected_active_dim=5,
    )
    by_k = {int(row["k"]): row for row in rows}
    assert abs(float(by_k[10]["alpha_oracle"]) - 1.0) < 1e-6
    assert abs(float(by_k[5]["alpha_oracle"]) - 0.5) < 1e-6

    zero_rows = oracle_energy_rows_from_tensors(
        score=uniform_score,
        clean_grad=torch.zeros_like(uniform_grad),
        rho_grid=[0.5, 1.0],
        selected_active_dim=0,
    )
    assert all(float(row["alpha_oracle"]) == 0.0 for row in zero_rows)

    print("Sanity checks passed.")


def main() -> None:
    if args.run_sanity_checks:
        run_sanity_checks()
        return

    if args.gn_groups <= 0:
        raise ValueError("--gn-groups must be positive")
    if not 0 < args.active_rate <= 1:
        raise ValueError("--active-rate must be in (0, 1]")
    if not 0 < args.initial_active_rate <= 1:
        raise ValueError("--initial-active-rate must be in (0, 1]")
    if args.initial_active_rate < args.active_rate:
        raise ValueError("--initial-active-rate must be >= --active-rate")
    if not 0 < args.phase1_eps_frac < 1:
        raise ValueError("--phase1-eps-frac must be in (0, 1)")
    if args.phase1_epochs <= 0 and args.method != "full":
        raise ValueError("two-phase methods require --phase1-epochs > 0")
    if args.phase1_epochs >= args.epochs and args.method != "full":
        raise ValueError("--phase1-epochs must be smaller than --epochs")
    if not 0.0 <= args.bias_lambda <= 1.0:
        raise ValueError("--bias-lambda must be in [0, 1]")
    if args.bias_gamma < 0:
        raise ValueError("--bias-gamma must be non-negative")
    if args.bias_c0 < 0:
        raise ValueError("--bias-c0 must be non-negative")
    if args.refresh_period <= 0:
        raise ValueError("--refresh-period must be positive")
    if args.hybrid_biased_rate < 0 or args.hybrid_random_rate < 0:
        raise ValueError("--hybrid-biased-rate and --hybrid-random-rate must be non-negative")
    if args.hybrid_biased_rate + args.hybrid_random_rate <= 0:
        raise ValueError("hybrid active rates must sum to a positive value")
    if args.hybrid_biased_rate + args.hybrid_random_rate > 1:
        raise ValueError("hybrid active rates must sum to at most 1")
    if not 0.0 <= args.layer_budget_lambda <= 1.0:
        raise ValueError("--layer-budget-lambda must be in [0, 1]")
    if args.bias_scope is not None:
        args.selection_scope = args.bias_scope
    if args.method == "score_biased_fixed_rank_gradual":
        args.support_refresh = "fixed_rank"
    elif args.method == "score_biased_periodic_fixed_rank_gradual":
        args.support_refresh = "periodic_fixed_rank"
        args.selection_scope = "layerwise"
    elif args.method == "score_biased_hybrid_exploration_gradual":
        args.selection_scope = "layerwise"
    elif args.method == "layer_budget_random_gradual":
        args.selection_scope = "layerwise"
    elif args.method in {"score_biased_resampled_gradual", "resampled_random_gradual"}:
        args.support_refresh = "resampled"

    config = experiment_config_from_args(args)

    set_seed(config.seed)
    print("==> Loading data..")
    trainloader, testloader = dataloader(args=args, path=config.data_dir)
    sampling_rate = args.batchsize / len(trainloader.dataset)

    print("==> Building model..")
    net = extend(
        build_model(
            args.model,
            gn_groups=args.gn_groups,
            gn_affine=args.gn_affine,
        ).to(**setup)
    )
    criterion = extend(nn.CrossEntropyLoss(reduction="sum"))
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum)
    total_params = num_parameters(net)
    slices = parameter_slices(net)

    is_two_phase = args.method != "full"
    is_biased_random = args.method in {
        "score_biased_random_gradual",
        "warmstart_biased_random_gradual",
        "score_biased_fixed_rank_gradual",
        "score_biased_resampled_gradual",
        "score_biased_periodic_fixed_rank_gradual",
        "score_biased_hybrid_exploration_gradual",
    }
    is_resampled_random = args.method == "resampled_random_gradual"
    is_hybrid_exploration = args.method == "score_biased_hybrid_exploration_gradual"
    is_layer_budget_random = args.method == "layer_budget_random_gradual"
    uses_refresh_sampling = is_biased_random or is_resampled_random
    effective_bias_lambda = 0.0 if is_resampled_random else args.bias_lambda
    is_learned = args.method in {
        "learned_topk",
        "learned_gradual",
        "score_biased_random_gradual",
        "warmstart_biased_random_gradual",
        "score_biased_fixed_rank_gradual",
        "score_biased_resampled_gradual",
        "score_biased_periodic_fixed_rank_gradual",
        "score_biased_hybrid_exploration_gradual",
        "layer_budget_random_gradual",
    }
    is_oracle = False
    is_gradual = args.method in {
        "warmstart_random_gradual",
        "learned_gradual",
        "score_biased_random_gradual",
        "warmstart_biased_random_gradual",
        "score_biased_fixed_rank_gradual",
        "score_biased_resampled_gradual",
        "resampled_random_gradual",
        "score_biased_periodic_fixed_rank_gradual",
        "score_biased_hybrid_exploration_gradual",
        "layer_budget_random_gradual",
    }
    formal_dp = not is_oracle
    support_refresh_output = (
        args.support_refresh
        if uses_refresh_sampling and not is_hybrid_exploration
        else ""
    )
    diagnostic_clean_grad = None
    diagnostic_summary = {
        "energy_retention": "",
        "cosine_retention": "",
        "topk_overlap_oracle": "",
        "per_layer_active_ratio": "",
    }
    final_mask_diagnostic_summary = {
        "final_mask_energy_retention": "",
        "final_mask_cosine_retention": "",
        "final_mask_topk_overlap_oracle": "",
        "final_mask_per_layer_active_ratio": "",
        "final_mask_energy_gain": "",
        "final_mask_oracle_energy_retention": "",
        "final_mask_oracle_energy_gain": "",
        "final_mask_headroom_capture": "",
    }
    sampling_diagnostic_summary = {
        "bias_sampling_entropy_norm": "",
        "bias_sampling_entropy_norm_min": "",
        "active_coverage_fraction": "",
        "never_active_fraction": "",
        "active_frequency_std": "",
        "active_frequency_gini": "",
        "layer_budget_entropy_norm": "",
    }
    support_quality_summary = {
        "G": "",
        "random_G": "",
        "oracle_G": "",
        "R_k": "",
        "Psi": "",
        "tail_energy": "",
        "saved_noise": "",
        "mse_margin": "",
        "spearman_score_energy": "",
        "oracle_overlap": "",
    }
    fixed_rank_permutation = None
    layer_budget_permutation = None
    layer_budget_summary = ""
    selection_score = None
    random_score = None
    ranking = None
    score_state = None
    cache_path = None
    loaded_phase1_cache = False
    oracle_energy_curve_paths = {
        "oracle_energy_curve_csv": "",
        "oracle_energy_curve_json": "",
    }

    if args.method == "full":
        if args.sigma is None:
            sigma = get_noise_multiplier(
                target_epsilon=args.eps,
                target_delta=args.delta,
                sample_rate=sampling_rate,
                epochs=args.epochs,
            )
        else:
            sigma = float(args.sigma)
        epsilon_total_predicted = get_epsilon_for_segments(
            sampling_rate=sampling_rate,
            delta=args.delta,
            sigma2=sigma,
            epochs2=args.epochs,
        )
        active_mask = torch.ones(total_params, device=setup["device"])
        phase1_epochs = 0
        phase2_epochs = args.epochs
        sigma1 = None
        sigma2 = sigma
    else:
        phase1_epochs = args.phase1_epochs
        phase2_epochs = args.epochs - args.phase1_epochs
        if args.sigma is None:
            sigma1, sigma2, epsilon_total_predicted = calibrate_two_phase_noise(
                eps_total=args.eps,
                delta=args.delta,
                sampling_rate=sampling_rate,
                phase1_epochs=phase1_epochs,
                phase2_epochs=phase2_epochs,
                phase1_eps_frac=args.phase1_eps_frac,
            )
        else:
            sigma1 = float(args.sigma)
            sigma2 = float(args.sigma)
            epsilon_total_predicted = get_epsilon_for_segments(
                sampling_rate=sampling_rate,
                delta=args.delta,
                sigma1=sigma1,
                epochs1=phase1_epochs,
                sigma2=sigma2,
                epochs2=phase2_epochs,
            )

        score_state = {
            "abs": torch.zeros(total_params, device=setup["device"]),
            "sq": torch.zeros(total_params, device=setup["device"]),
            "steps": 0,
            "noise_floor": torch.zeros(total_params, device=setup["device"]),
        }
        cache_path = phase1_cache_path(
            cache_dir=args.phase1_cache_dir,
            model=args.model,
            gn_groups=args.gn_groups,
            gn_affine=args.gn_affine,
            seed=args.seed,
            eps=args.eps,
            delta=args.delta,
            phase1_eps_frac=args.phase1_eps_frac,
            phase1_epochs=args.phase1_epochs,
            batchsize=args.batchsize,
            batch_partitions=args.batch_partitions,
            sampling_scheme=args.sampling_scheme,
            clip=args.clip,
            lr=args.lr,
            momentum=args.momentum,
            sigma1=sigma1,
            total_params=total_params,
        )
        if (
            cache_path is not None
            and cache_path.exists()
            and not args.recompute_phase1_cache
        ):
            score_state = load_phase1_cache(
                path=cache_path,
                net=net,
                optimizer=optimizer,
                device=setup["device"],
                dtype=setup["dtype"],
            )
            loaded_phase1_cache = True
            print(
                f"Loaded Phase 1 cache: {cache_path} "
                f"steps={score_state['steps']}"
            )
        else:
            full_mask = torch.ones(total_params, device=setup["device"])
            for epoch in range(phase1_epochs):
                print(
                    f"Starting Phase 1 epoch {epoch + 1}/{phase1_epochs}...",
                    flush=True,
                )
                train_loss, train_acc, _ = dp_epoch(
                    trainloader=trainloader,
                    net=net,
                    optimizer=optimizer,
                    criterion=criterion,
                    sigma=sigma1,
                    clip=args.clip,
                    active_mask=full_mask,
                    score_state=score_state,
                )
                _, test_acc = test(testloader, net)
                print(
                    f"Phase 1 epoch {epoch + 1}/{phase1_epochs}; "
                    f"train acc.: {train_acc:.1f}; test acc.: {test_acc:.1f}",
                    flush=True,
                )
            if cache_path is not None:
                save_phase1_cache(
                    path=cache_path,
                    net=net,
                    optimizer=optimizer,
                    score_state=score_state,
                    metadata={
                        "seed": args.seed,
                        "eps": args.eps,
                        "delta": args.delta,
                        "phase1_epochs": args.phase1_epochs,
                        "phase2_epochs": phase2_epochs,
                        "phase1_eps_frac": args.phase1_eps_frac,
                        "active_rate": args.active_rate,
                        "initial_active_rate": args.initial_active_rate,
                        "model": args.model,
                        "gn_groups": args.gn_groups,
                        "gn_affine": args.gn_affine,
                        "batchsize": args.batchsize,
                        "batch_partitions": args.batch_partitions,
                        "sampling_scheme": args.sampling_scheme,
                        "clip": args.clip,
                        "lr": args.lr,
                        "momentum": args.momentum,
                        "sigma1": sigma1,
                        "sigma2": sigma2,
                        "epsilon_total_predicted": epsilon_total_predicted,
                    },
                )
                print(f"Saved Phase 1 cache: {cache_path}")

        if is_oracle or args.record_clean_diagnostics:
            diagnostic_clean_grad = clean_average_gradient(
                net=net,
                criterion=criterion,
                batch=next(iter(trainloader)),
            )
        if is_oracle:
            selection_score = diagnostic_clean_grad.abs()
        elif is_learned:
            selection_score = score_tensor_from_state(
                score_state,
                score_mode=args.score_mode,
                denoised_clamp=args.denoised_clamp,
            )
            if args.selection_scope == "global" and not is_biased_random:
                ranking = torch.argsort(selection_score, descending=True)
        elif is_resampled_random:
            selection_score = torch.zeros(total_params, device=setup["device"])
        elif is_gradual:
            if args.selection_scope == "global":
                ranking = torch.randperm(total_params, device=setup["device"])
            else:
                random_score = torch.rand(total_params, device=setup["device"])

        if is_two_phase and args.rate_proxy_csv and score_state is not None:
            write_rate_proxy_csv(
                path=args.rate_proxy_csv,
                score=score_tensor_from_state(
                    score_state,
                    score_mode=args.score_mode,
                    denoised_clamp=args.denoised_clamp,
                ),
                sigma=sigma2,
                phase="phase2",
                rates=parse_rate_proxy_grid(args.rate_proxy_grid),
                total_params=total_params,
                slices=slices,
                clip=args.clip,
                batchsize=args.batchsize,
                selection_scope=args.selection_scope,
                device=setup["device"],
                metadata={
                    "method": args.requested_method,
                    "method_canonical": args.method,
                    "dataset": args.dataset,
                    "model": args.model,
                    "seed": args.seed,
                    "eps_target": args.eps,
                    "epsilon_total_predicted": epsilon_total_predicted,
                    "delta": args.delta,
                    "epochs": args.epochs,
                    "phase1_epochs": phase1_epochs,
                    "phase2_epochs": phase2_epochs,
                    "phase1_eps_frac": args.phase1_eps_frac,
                    "score_mode": args.score_mode,
                    "denoised_clamp": args.denoised_clamp,
                    "batch_partitions": args.batch_partitions,
                    "sampling_scheme": args.sampling_scheme,
                },
            )

        if is_gradual:
            if is_hybrid_exploration:
                fixed_rank_permutation = fixed_rank_permutation_scoped(
                    score=selection_score,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    bias_lambda=effective_bias_lambda,
                    bias_gamma=args.bias_gamma,
                    bias_c0=args.bias_c0,
                )
                component_total = args.hybrid_biased_rate + args.hybrid_random_rate
                scale = args.initial_active_rate / component_total
                active_mask = hybrid_exploration_support_scoped(
                    biased_permutation=fixed_rank_permutation,
                    biased_rate=args.hybrid_biased_rate * scale,
                    random_rate=args.hybrid_random_rate * scale,
                    total_params=total_params,
                    device=setup["device"],
                )
            elif is_layer_budget_random:
                layer_budget_permutation = random_layer_permutations(
                    slices=slices,
                    device=setup["device"],
                )
                layer_counts = layer_budget_counts(
                    score=selection_score,
                    active_rate=args.initial_active_rate,
                    total_params=total_params,
                    slices=slices,
                    layer_budget_lambda=args.layer_budget_lambda,
                )
                active_mask = mask_from_layer_budget_permutation(
                    permutation=layer_budget_permutation,
                    layer_counts=layer_counts,
                    total_params=total_params,
                    device=setup["device"],
                )
            elif uses_refresh_sampling:
                if args.support_refresh == "fixed_rank":
                    fixed_rank_permutation = fixed_rank_permutation_scoped(
                        score=selection_score,
                        total_params=total_params,
                        slices=slices,
                        selection_scope=args.selection_scope,
                        bias_lambda=effective_bias_lambda,
                        bias_gamma=args.bias_gamma,
                        bias_c0=args.bias_c0,
                    )
                    active_mask = mask_from_fixed_rank_permutation(
                        permutation=fixed_rank_permutation,
                        active_rate=args.initial_active_rate,
                        total_params=total_params,
                        selection_scope=args.selection_scope,
                    )
                elif args.support_refresh == "periodic_fixed_rank":
                    fixed_rank_permutation = fixed_rank_permutation_scoped(
                        score=selection_score,
                        total_params=total_params,
                        slices=slices,
                        selection_scope=args.selection_scope,
                        bias_lambda=effective_bias_lambda,
                        bias_gamma=args.bias_gamma,
                        bias_c0=args.bias_c0,
                    )
                    active_mask = mask_from_fixed_rank_permutation(
                        permutation=fixed_rank_permutation,
                        active_rate=args.initial_active_rate,
                        total_params=total_params,
                        selection_scope=args.selection_scope,
                    )
                else:
                    active_mask = resampled_support_scoped(
                        score=selection_score,
                        active_rate=args.initial_active_rate,
                        total_params=total_params,
                        slices=slices,
                        selection_scope=args.selection_scope,
                        bias_lambda=effective_bias_lambda,
                        bias_gamma=args.bias_gamma,
                        bias_c0=args.bias_c0,
                    )
            elif is_learned or is_oracle:
                active_mask = mask_from_score(
                    score=selection_score,
                    active_rate=args.initial_active_rate,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    device=setup["device"],
                )
            elif args.selection_scope == "global":
                active_mask = mask_from_ranking(
                    ranking=ranking,
                    active_rate=args.initial_active_rate,
                    num_params=total_params,
                    device=setup["device"],
                )
            else:
                active_mask = mask_from_score(
                    score=random_score,
                    active_rate=args.initial_active_rate,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    device=setup["device"],
                )
        elif args.method == "learned_topk":
            active_mask = mask_from_score(
                score=selection_score,
                active_rate=args.active_rate,
                total_params=total_params,
                slices=slices,
                selection_scope=args.selection_scope,
                device=setup["device"],
            )
        else:
            active_mask = random_support_scoped(
                active_rate=args.active_rate,
                total_params=total_params,
                slices=slices,
                selection_scope=args.selection_scope,
                device=setup["device"],
            )

    active_ratio = float(active_mask.mean().item())
    final_mask_for_diagnostics = active_mask
    if is_two_phase and is_gradual:
        if is_hybrid_exploration:
            rng_state_before_diagnostics = get_rng_state()
            component_total = args.hybrid_biased_rate + args.hybrid_random_rate
            scale = args.active_rate / component_total
            final_mask_for_diagnostics = hybrid_exploration_support_scoped(
                biased_permutation=fixed_rank_permutation,
                biased_rate=args.hybrid_biased_rate * scale,
                random_rate=args.hybrid_random_rate * scale,
                total_params=total_params,
                device=setup["device"],
            )
            set_rng_state(rng_state_before_diagnostics)
            sampling_diagnostic_summary.update(
                biased_sampling_entropy_summary(
                    score=selection_score,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    bias_lambda=effective_bias_lambda,
                    bias_gamma=args.bias_gamma,
                    bias_c0=args.bias_c0,
                )
            )
        elif is_layer_budget_random:
            layer_counts = layer_budget_counts(
                score=selection_score,
                active_rate=args.active_rate,
                total_params=total_params,
                slices=slices,
                layer_budget_lambda=args.layer_budget_lambda,
            )
            layer_budget_summary = layer_budget_json(layer_counts)
            sampling_diagnostic_summary["layer_budget_entropy_norm"] = (
                layer_budget_entropy_norm(layer_counts, device=setup["device"])
            )
            final_mask_for_diagnostics = mask_from_layer_budget_permutation(
                permutation=layer_budget_permutation,
                layer_counts=layer_counts,
                total_params=total_params,
                device=setup["device"],
            )
        elif uses_refresh_sampling:
            if args.support_refresh == "fixed_rank":
                final_mask_for_diagnostics = mask_from_fixed_rank_permutation(
                    permutation=fixed_rank_permutation,
                    active_rate=args.active_rate,
                    total_params=total_params,
                    selection_scope=args.selection_scope,
                )
            elif args.support_refresh == "periodic_fixed_rank":
                rng_state_before_diagnostics = get_rng_state()
                diagnostic_permutation = fixed_rank_permutation_scoped(
                    score=selection_score,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    bias_lambda=effective_bias_lambda,
                    bias_gamma=args.bias_gamma,
                    bias_c0=args.bias_c0,
                )
                final_mask_for_diagnostics = mask_from_fixed_rank_permutation(
                    permutation=diagnostic_permutation,
                    active_rate=args.active_rate,
                    total_params=total_params,
                    selection_scope=args.selection_scope,
                )
                set_rng_state(rng_state_before_diagnostics)
            else:
                rng_state_before_diagnostics = get_rng_state()
                final_mask_for_diagnostics = resampled_support_scoped(
                    score=selection_score,
                    active_rate=args.active_rate,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    bias_lambda=effective_bias_lambda,
                    bias_gamma=args.bias_gamma,
                    bias_c0=args.bias_c0,
                )
                set_rng_state(rng_state_before_diagnostics)
            sampling_diagnostic_summary.update(
                biased_sampling_entropy_summary(
                    score=selection_score,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    bias_lambda=effective_bias_lambda,
                    bias_gamma=args.bias_gamma,
                    bias_c0=args.bias_c0,
                )
            )
        elif is_learned or is_oracle:
            final_mask_for_diagnostics = mask_from_score(
                score=selection_score,
                active_rate=args.active_rate,
                total_params=total_params,
                slices=slices,
                selection_scope=args.selection_scope,
                device=setup["device"],
            )
        elif args.selection_scope == "global":
            final_mask_for_diagnostics = mask_from_ranking(
                ranking=ranking,
                active_rate=args.active_rate,
                num_params=total_params,
                device=setup["device"],
            )
        else:
            final_mask_for_diagnostics = mask_from_score(
                score=random_score,
                active_rate=args.active_rate,
                total_params=total_params,
                slices=slices,
                selection_scope=args.selection_scope,
                device=setup["device"],
            )
    if args.log_oracle_energy_curve:
        if not (is_two_phase and is_learned and selection_score is not None):
            raise ValueError(
                "--log-oracle-energy-curve is only supported for learned "
                "two-phase TopK methods with a Phase 1 score."
            )
        oracle_energy_curve_paths = write_oracle_energy_curve(
            net=net,
            criterion=criterion,
            testloader=testloader,
            score=selection_score,
            selected_mask=final_mask_for_diagnostics,
            rho_grid=parse_rho_grid(args.oracle_energy_rho_grid),
            output_dir=default_oracle_energy_output_dir(
                args.oracle_energy_output_dir,
                output_csv=args.output_csv,
            ),
        )
    if diagnostic_clean_grad is None and args.record_clean_diagnostics:
        diagnostic_clean_grad = clean_average_gradient(
            net=net,
            criterion=criterion,
            batch=next(iter(trainloader)),
        )
    if diagnostic_clean_grad is not None:
        diagnostic_summary = diagnostic_metrics(
            clean_grad=diagnostic_clean_grad,
            active_mask=active_mask,
            slices=slices,
        )
        final_mask_diagnostic_summary = prefix_diagnostic_metrics(
            diagnostic_metrics(
                clean_grad=diagnostic_clean_grad,
                active_mask=final_mask_for_diagnostics,
                slices=slices,
            ),
            "final_mask_",
        )
        final_mask_diagnostic_summary.update(
            prefix_diagnostic_metrics(
                support_energy_diagnostics(
                    clean_grad=diagnostic_clean_grad,
                    active_mask=final_mask_for_diagnostics,
                ),
                "final_mask_",
            )
        )
        support_quality_summary = support_quality_metrics(
            clean_grad=diagnostic_clean_grad,
            active_mask=final_mask_for_diagnostics,
            score=selection_score,
        )
    print(
        "CONFIG "
        f"method={args.requested_method} canonical_method={args.method} "
        f"eps={args.eps} delta={args.delta} "
        f"model={args.model} gn_groups={args.gn_groups} "
        f"gn_affine={args.gn_affine} "
        f"selection_scope={args.selection_scope} formal_dp={formal_dp} "
        f"sampling_scheme={args.sampling_scheme} "
        f"support_refresh={support_refresh_output} "
        f"refresh_period={args.refresh_period if args.support_refresh == 'periodic_fixed_rank' else ''} "
        f"bias_lambda={effective_bias_lambda if uses_refresh_sampling else ''} "
        f"bias_gamma={args.bias_gamma if uses_refresh_sampling else ''} "
        f"bias_c0={args.bias_c0 if uses_refresh_sampling else ''} "
        f"hybrid_biased_rate={args.hybrid_biased_rate if is_hybrid_exploration else ''} "
        f"hybrid_random_rate={args.hybrid_random_rate if is_hybrid_exploration else ''} "
        f"layer_budget_lambda={args.layer_budget_lambda if is_layer_budget_random else ''} "
        f"epochs={args.epochs} phase1_epochs={phase1_epochs} "
        f"phase2_epochs={phase2_epochs} active_ratio={active_ratio:.6f} "
        f"target_active_rate={args.active_rate:.6f} "
        f"initial_active_rate={args.initial_active_rate:.6f} "
        f"sigma1={sigma1} sigma2={sigma2} "
        f"epsilon_total_predicted={epsilon_total_predicted:.6f}"
    )

    best_acc = 0.0
    phase2_train_acc = 0.0
    phase2_test_acc_history = []
    final_active_ratio = active_ratio
    phase2_capture_rows = []
    phase2_capture_total = init_capture_state()
    active_frequency = torch.zeros(total_params, device=setup["device"])
    clipping_bias_rows = []
    clipping_bias_summary = summarize_clipping_bias_rows([])
    clipping_bias_paths = {
        "clipping_bias_diagnostic_csv": "",
        "clipping_bias_diagnostic_json": "",
    }
    if args.log_clipping_bias_diagnostic:
        print(
            "WARNING: clipping-bias diagnostic uses non-private per-example "
            "gradients. It is for post-hoc diagnostics only and is not part of "
            "the DP training algorithm.",
            flush=True,
        )
    mask_history_buffer = None
    if args.mask_history_dir is not None:
        mask_history_buffer = {
            "active_indices_per_epoch": [],
            "active_rate_per_epoch": [],
        }
    for epoch in range(phase2_epochs):
        current_active_rate = active_ratio
        if is_two_phase and is_gradual:
            current_active_rate = active_rate_for_phase2_epoch(
                epoch,
                phase2_epochs,
                active_rate=args.active_rate,
                initial_active_rate=args.initial_active_rate,
            )
            if is_hybrid_exploration:
                component_total = args.hybrid_biased_rate + args.hybrid_random_rate
                scale = current_active_rate / component_total
                active_mask = hybrid_exploration_support_scoped(
                    biased_permutation=fixed_rank_permutation,
                    biased_rate=args.hybrid_biased_rate * scale,
                    random_rate=args.hybrid_random_rate * scale,
                    total_params=total_params,
                    device=setup["device"],
                )
            elif is_layer_budget_random:
                layer_counts = layer_budget_counts(
                    score=selection_score,
                    active_rate=current_active_rate,
                    total_params=total_params,
                    slices=slices,
                    layer_budget_lambda=args.layer_budget_lambda,
                )
                if epoch == phase2_epochs - 1:
                    layer_budget_summary = layer_budget_json(layer_counts)
                active_mask = mask_from_layer_budget_permutation(
                    permutation=layer_budget_permutation,
                    layer_counts=layer_counts,
                    total_params=total_params,
                    device=setup["device"],
                )
            elif uses_refresh_sampling:
                if args.support_refresh == "fixed_rank":
                    active_mask = mask_from_fixed_rank_permutation(
                        permutation=fixed_rank_permutation,
                        active_rate=current_active_rate,
                        total_params=total_params,
                        selection_scope=args.selection_scope,
                    )
                elif args.support_refresh == "periodic_fixed_rank":
                    if epoch > 0 and epoch % args.refresh_period == 0:
                        fixed_rank_permutation = fixed_rank_permutation_scoped(
                            score=selection_score,
                            total_params=total_params,
                            slices=slices,
                            selection_scope=args.selection_scope,
                            bias_lambda=effective_bias_lambda,
                            bias_gamma=args.bias_gamma,
                            bias_c0=args.bias_c0,
                        )
                    active_mask = mask_from_fixed_rank_permutation(
                        permutation=fixed_rank_permutation,
                        active_rate=current_active_rate,
                        total_params=total_params,
                        selection_scope=args.selection_scope,
                    )
                else:
                    active_mask = resampled_support_scoped(
                        score=selection_score,
                        active_rate=current_active_rate,
                        total_params=total_params,
                        slices=slices,
                        selection_scope=args.selection_scope,
                        bias_lambda=effective_bias_lambda,
                        bias_gamma=args.bias_gamma,
                        bias_c0=args.bias_c0,
                    )
            elif is_learned or is_oracle:
                active_mask = mask_from_score(
                    score=selection_score,
                    active_rate=current_active_rate,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    device=setup["device"],
                )
            elif args.selection_scope == "global":
                active_mask = mask_from_ranking(
                    ranking=ranking,
                    active_rate=current_active_rate,
                    num_params=total_params,
                    device=setup["device"],
                )
            else:
                active_mask = mask_from_score(
                    score=random_score,
                    active_rate=current_active_rate,
                    total_params=total_params,
                    slices=slices,
                    selection_scope=args.selection_scope,
                    device=setup["device"],
                )
            active_ratio = float(active_mask.mean().item())
            final_active_ratio = active_ratio
        if mask_history_buffer is not None:
            active_indices = (
                active_mask.nonzero(as_tuple=False)
                .flatten()
                .to(torch.int32)
                .cpu()
                .numpy()
            )
            mask_history_buffer["active_indices_per_epoch"].append(active_indices)
            mask_history_buffer["active_rate_per_epoch"].append(
                float(current_active_rate)
            )
        active_frequency += active_mask
        if (
            args.log_clipping_bias_diagnostic
            and args.clipping_bias_eval_every > 0
            and epoch % args.clipping_bias_eval_every == 0
        ):
            clipping_diag = compute_clipping_bias_diagnostic(
                net=net,
                eval_loader=testloader,
                criterion=criterion,
                mask=active_mask,
                score_numel=(
                    int(selection_score.numel())
                    if selection_score is not None
                    else total_params
                ),
                C2=args.clip,
                sigma2=float(sigma2),
                batch_size=args.batchsize,
                active_dim=int(active_mask.sum().item()),
                max_batches=args.clipping_bias_max_batches,
            )
            clipping_diag.update(
                {
                    "phase2_epoch": epoch + 1,
                    "phase2_epochs": phase2_epochs,
                    "active_rate_target": current_active_rate,
                    "active_rate_actual": float(active_mask.mean().item()),
                    "method": args.requested_method,
                    "method_canonical": args.method,
                    "dataset": args.dataset,
                    "model": args.model,
                    "seed": args.seed,
                    "eps_target": args.eps,
                }
            )
            clipping_bias_rows.append(clipping_diag)
        epoch_capture_state = init_capture_state() if args.record_phase2_capture else None
        print(
            f"Starting Phase 2 epoch {epoch + 1}/{phase2_epochs}; "
            f"target active rate: {current_active_rate:.3f}; "
            f"actual active ratio: {active_ratio:.3f}...",
            flush=True,
        )
        train_loss, phase2_train_acc, _ = dp_epoch(
            trainloader=trainloader,
            net=net,
            optimizer=optimizer,
            criterion=criterion,
            sigma=sigma2,
            clip=args.clip,
            active_mask=active_mask,
            capture_state=epoch_capture_state,
        )
        _, test_acc = test(testloader, net)
        phase2_test_acc_history.append(test_acc)
        best_acc = max(best_acc, test_acc)
        cur_epsilon = get_epsilon_for_segments(
            sampling_rate=sampling_rate,
            delta=args.delta,
            sigma1=sigma1,
            epochs1=phase1_epochs,
            sigma2=sigma2,
            epochs2=epoch + 1,
        )
        capture_text = ""
        if epoch_capture_state is not None:
            capture_summary = summarize_capture_state(epoch_capture_state)
            phase2_capture_total["full_energy_sum"] += float(
                capture_summary["phase2_capture_full_energy_sum"]
            )
            phase2_capture_total["projected_energy_sum"] += float(
                capture_summary["phase2_capture_projected_energy_sum"]
            )
            if capture_summary["phase2_capture_mean"] != "":
                phase2_capture_total["capture_sum"] += (
                    float(capture_summary["phase2_capture_mean"])
                    * int(capture_summary["phase2_capture_steps"])
                )
            phase2_capture_total["steps"] += int(
                capture_summary["phase2_capture_steps"]
            )
            phase2_capture_rows.append(
                {
                    "method": args.requested_method,
                    "method_canonical": args.method,
                    "dataset": args.dataset,
                    "model": args.model,
                    "selection_scope": args.selection_scope,
                    "formal_dp": formal_dp,
                    "support_refresh": support_refresh_output,
                    "refresh_period": (
                        args.refresh_period
                        if args.support_refresh == "periodic_fixed_rank"
                        else ""
                    ),
                    "bias_score_source": args.bias_score_source
                    if is_biased_random
                    else "",
                    "bias_lambda": effective_bias_lambda
                    if uses_refresh_sampling
                    else "",
                    "bias_gamma": args.bias_gamma if uses_refresh_sampling else "",
                    "bias_c0": args.bias_c0 if uses_refresh_sampling else "",
                    "hybrid_biased_rate": (
                        args.hybrid_biased_rate if is_hybrid_exploration else ""
                    ),
                    "hybrid_random_rate": (
                        args.hybrid_random_rate if is_hybrid_exploration else ""
                    ),
                    "layer_budget_lambda": (
                        args.layer_budget_lambda if is_layer_budget_random else ""
                    ),
                    "seed": args.seed,
                    "eps_target": args.eps,
                    "delta": args.delta,
                    "phase1_epochs": phase1_epochs,
                    "phase2_epochs": phase2_epochs,
                    "phase1_eps_frac": (
                        args.phase1_eps_frac if args.method != "full" else ""
                    ),
                    "active_rate_target": (
                        args.active_rate if args.method != "full" else 1.0
                    ),
                    "initial_active_rate": (
                        args.initial_active_rate
                        if is_two_phase and is_gradual
                        else ""
                    ),
                    "score_mode": args.score_mode if is_learned else "",
                    "phase2_capture_proxy": "full_clipped_gradient_before_mask",
                    "clip": args.clip,
                    "lr": args.lr,
                    "momentum": args.momentum,
                    "batchsize": args.batchsize,
                    "sampling_scheme": args.sampling_scheme,
                    "epoch": epoch + 1,
                    "epsilon": cur_epsilon,
                    "active_rate_actual": active_ratio,
                    **capture_summary,
                }
            )
            if capture_summary["phase2_capture_energy_ratio"] != "":
                capture_text = (
                    "; phase2 capture: "
                    f"{float(capture_summary['phase2_capture_energy_ratio']):.3f}"
                )
        print(
            f"Phase 2 epoch {epoch + 1}/{phase2_epochs}; "
            f"epsilon: {cur_epsilon:.3f}; active ratio: {active_ratio:.3f}; "
            f"train acc.: {phase2_train_acc:.1f}; test acc.: {test_acc:.1f}; "
            f"best acc.: {best_acc:.1f}"
            f"{capture_text}",
            flush=True,
        )

    final_loss, final_acc = test(testloader, net)
    last5_mean_acc = (
        sum(phase2_test_acc_history[-5:]) / len(phase2_test_acc_history[-5:])
        if phase2_test_acc_history
        else final_acc
    )
    last10_mean_acc = (
        sum(phase2_test_acc_history[-10:]) / len(phase2_test_acc_history[-10:])
        if phase2_test_acc_history
        else final_acc
    )
    phase2_capture_overall = (
        summarize_capture_state(phase2_capture_total)
        if args.record_phase2_capture
        else {}
    )
    sampling_diagnostic_summary.update(
        active_frequency_diagnostics(active_frequency, phase2_epochs)
    )
    if args.phase2_capture_csv and phase2_capture_rows:
        append_rows_csv(Path(args.phase2_capture_csv), phase2_capture_rows)
        print(f"Saved Phase 2 capture diagnostics: {args.phase2_capture_csv}")
    if args.log_clipping_bias_diagnostic:
        clipping_bias_summary = summarize_clipping_bias_rows(clipping_bias_rows)
        clipping_bias_paths = write_clipping_bias_diagnostics(
            output_dir=default_run_output_dir(
                args.clipping_bias_output_dir,
                output_csv=args.output_csv,
            ),
            rows=clipping_bias_rows,
            summary=clipping_bias_summary,
            metadata={
                "method": args.requested_method,
                "method_canonical": args.method,
                "dataset": args.dataset,
                "model": args.model,
                "seed": args.seed,
                "eps_target": args.eps,
                "phase1_epochs": args.phase1_epochs,
                "active_rate_target": args.active_rate,
            },
        )
    row = build_two_phase_result_row(
        args=args,
        formal_dp=formal_dp,
        support_refresh_output=support_refresh_output,
        is_biased_random=is_biased_random,
        uses_refresh_sampling=uses_refresh_sampling,
        is_hybrid_exploration=is_hybrid_exploration,
        is_layer_budget_random=is_layer_budget_random,
        is_two_phase=is_two_phase,
        is_gradual=is_gradual,
        is_learned=is_learned,
        effective_bias_lambda=effective_bias_lambda,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        final_active_ratio=final_active_ratio,
        cache_path=cache_path,
        loaded_phase1_cache=loaded_phase1_cache,
        epsilon_total_predicted=epsilon_total_predicted,
        sigma1=sigma1,
        sigma2=sigma2,
        diagnostic_summary=diagnostic_summary,
        final_mask_diagnostic_summary=final_mask_diagnostic_summary,
        layer_budget_summary=layer_budget_summary,
        sampling_diagnostic_summary=sampling_diagnostic_summary,
        phase2_capture_overall=phase2_capture_overall,
        clipping_bias_paths=clipping_bias_paths,
        clipping_bias_summary=clipping_bias_summary,
        oracle_energy_curve_paths=oracle_energy_curve_paths,
        support_quality_summary=support_quality_summary,
        final_acc=final_acc,
        best_acc=best_acc,
        last5_mean_acc=last5_mean_acc,
        last10_mean_acc=last10_mean_acc,
    )
    append_result(row)
    if mask_history_buffer is not None:
        import os

        os.makedirs(args.mask_history_dir, exist_ok=True)
        fname_parts = [
            f"method={args.method}",
            f"seed={args.seed}",
            f"scope={args.selection_scope}",
            f"refresh={getattr(args, 'support_refresh', 'na')}",
            f"lambda={getattr(args, 'bias_lambda', 0.0)}",
        ]
        fname = "__".join(fname_parts).replace("/", "_") + ".npz"
        fpath = os.path.join(args.mask_history_dir, fname)

        indices_array = np.empty(
            len(mask_history_buffer["active_indices_per_epoch"]),
            dtype=object,
        )
        for i, indices in enumerate(mask_history_buffer["active_indices_per_epoch"]):
            indices_array[i] = indices

        np.savez_compressed(
            fpath,
            active_indices_per_epoch=indices_array,
            active_rate_per_epoch=np.array(
                mask_history_buffer["active_rate_per_epoch"],
                dtype=np.float32,
            ),
            total_params=np.int64(total_params),
            method=str(args.method),
            seed=np.int64(args.seed),
            selection_scope=str(args.selection_scope),
            bias_lambda=np.float32(getattr(args, "bias_lambda", 0.0)),
            support_refresh=str(getattr(args, "support_refresh", "na")),
            phase2_epochs=np.int64(
                len(mask_history_buffer["active_indices_per_epoch"])
            ),
        )
        print(
            f"[mask-history] saved {fpath} "
            f"({len(mask_history_buffer['active_indices_per_epoch'])} epochs, "
            f"{sum(len(x) for x in mask_history_buffer['active_indices_per_epoch'])} "
            "total active slots)"
        )
    print("RESULT " + " ".join(f"{key}={value}" for key, value in row.items()))


if __name__ == "__main__":
    main()
