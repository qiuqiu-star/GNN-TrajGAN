from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from gnn_trajgan.models.model import GNNTrajGAN
from gnn_trajgan.training.dataset import TrajectoryTensorDataset, build_neighbor_tensors, split_indices
from gnn_trajgan.training.privacy import automatic_delta, build_condition_prior, private_feature_mean
from gnn_trajgan.utils.config import load_config, project_root, resolve_path
from gnn_trajgan.utils.runtime import configure_cpu_threads
from gnn_trajgan.utils.seed import set_seed


def unwrap(module):
    return module._module if hasattr(module, "_module") else module


def set_requires_grad(module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def _privacy_parameters(train_cfg: dict, training_size: int, epsilon_override: float | None) -> dict:
    privacy_cfg = train_cfg["privacy"]
    mode = str(privacy_cfg["mode"])
    target_epsilon = float(
        epsilon_override if epsilon_override is not None else privacy_cfg["target_epsilon"]
    )
    configured_delta = privacy_cfg.get("target_delta", "auto")
    target_delta = (
        automatic_delta(training_size)
        if str(configured_delta).lower() == "auto"
        else float(configured_delta)
    )
    if mode == "disabled":
        return {
            "mode": mode,
            "target_epsilon": math.inf,
            "target_delta": 0.0,
            "d_epsilon": math.inf,
            "d_delta": 0.0,
            "prior_epsilon": math.inf,
            "prior_delta": 0.0,
            "feature_epsilon": math.inf,
            "feature_delta": 0.0,
        }
    if target_epsilon <= 0:
        raise ValueError("target epsilon must be positive")
    if not 0 < target_delta < 1.0 / training_size:
        raise ValueError(
            f"target_delta={target_delta:g} must be positive and smaller than 1/N={1.0/training_size:g}"
        )
    if mode == "strict_dp":
        prior_fraction = float(privacy_cfg.get("strict_prior_budget_fraction", 0.05))
        feature_fraction = float(privacy_cfg.get("strict_feature_budget_fraction", 0.15))
        if prior_fraction <= 0 or feature_fraction <= 0 or prior_fraction + feature_fraction >= 0.5:
            raise ValueError("strict privacy fractions must be positive and sum to less than 0.5")
        d_fraction = 1.0 - prior_fraction - feature_fraction
        return {
            "mode": mode,
            "target_epsilon": target_epsilon,
            "target_delta": target_delta,
            "d_epsilon": target_epsilon * d_fraction,
            "d_delta": target_delta * d_fraction,
            "prior_epsilon": target_epsilon * prior_fraction,
            "prior_delta": target_delta * prior_fraction,
            "feature_epsilon": target_epsilon * feature_fraction,
            "feature_delta": target_delta * feature_fraction,
        }
    return {
        "mode": mode,
        "target_epsilon": target_epsilon,
        "target_delta": target_delta,
        "d_epsilon": target_epsilon,
        "d_delta": target_delta,
        "prior_epsilon": math.inf,
        "prior_delta": 0.0,
        "feature_epsilon": math.inf,
        "feature_delta": 0.0,
    }


def _disable_dp_hooks(module) -> bool:
    if hasattr(module, "disable_hooks"):
        module.disable_hooks()
        return True
    return False


def _enable_dp_hooks(module, disabled: bool) -> None:
    if disabled and hasattr(module, "enable_hooks"):
        module.enable_hooks()


def train(
    config_path: str | Path,
    variant: str = "full",
    epsilon: float | None = None,
    seed: int | None = None,
) -> Path:
    configure_cpu_threads()
    cfg = load_config(config_path)
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    seed = int(seed if seed is not None else train_cfg["seed"])
    set_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_path = resolve_path(cfg["dataset"]["processed_file"])
    payload = torch.load(processed_path, map_location="cpu", weights_only=False)
    train_indices, test_indices = split_indices(
        len(payload["traj_sequences"]), float(train_cfg["train_ratio"]), seed
    )
    max_samples = train_cfg.get("max_train_samples")
    if max_samples:
        train_indices = train_indices[: int(max_samples)]
    if len(train_indices) < 2:
        raise ValueError("Training split must contain at least two trajectories")

    privacy = _privacy_parameters(train_cfg, len(train_indices), epsilon)
    privacy_mode = privacy["mode"]
    train_dataset = TrajectoryTensorDataset(payload, train_indices)
    loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        drop_last=bool(train_cfg.get("drop_last", True)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    feature_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        drop_last=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    neighbor_ids, neighbor_mask = build_neighbor_tensors(
        payload["candidate_neighbors"],
        int(payload["num_segments"]),
        int(model_cfg["max_candidates"]),
        allow_truncation=bool(model_cfg.get("allow_candidate_truncation", False)),
    )
    model = GNNTrajGAN(
        int(payload["num_segments"]),
        neighbor_ids,
        neighbor_mask,
        model_cfg,
        variant=variant,
        dp_compatible=privacy_mode != "disabled",
    ).to(device)
    node_features = payload["node_features"].to(device)
    edge_index = payload["edge_index"].to(device)

    generator_parameters = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith("discriminator.")
    ]
    optimizer_g = torch.optim.Adam(
        generator_parameters,
        lr=float(train_cfg["lr_generator"]),
        betas=tuple(train_cfg.get("adam_betas", [0.5, 0.999])),
    )
    optimizer_d = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=float(train_cfg["lr_discriminator"]),
        betas=tuple(train_cfg.get("adam_betas", [0.5, 0.999])),
    )

    privacy_engine = None
    private_loader = loader
    if privacy_mode != "disabled":
        try:
            from opacus import PrivacyEngine
            from opacus.validators import ModuleValidator
        except ImportError as exc:
            raise ImportError("Install Opacus with: pip install -e '.[privacy]'") from exc
        validation_errors = ModuleValidator.validate(model.discriminator, strict=False)
        if validation_errors:
            raise RuntimeError(
                "Discriminator is not Opacus-compatible:\n"
                + "\n".join(str(error) for error in validation_errors)
            )
        privacy_engine = PrivacyEngine(
            accountant="rdp",
            secure_mode=bool(train_cfg["privacy"].get("secure_mode", False)),
        )
        private_discriminator, optimizer_d, private_loader = privacy_engine.make_private_with_epsilon(
            module=model.discriminator,
            optimizer=optimizer_d,
            data_loader=loader,
            target_epsilon=float(privacy["d_epsilon"]),
            target_delta=float(privacy["d_delta"]),
            epochs=int(train_cfg["epochs"]),
            max_grad_norm=float(train_cfg["privacy"]["max_grad_norm"]),
            poisson_sampling=bool(train_cfg["privacy"].get("poisson_sampling", True)),
        )
        model.discriminator = private_discriminator

    condition_prior = build_condition_prior(
        payload,
        train_indices,
        epsilon=float(privacy["prior_epsilon"]),
        delta=float(privacy["prior_delta"]),
        seed=seed + 17,
    )

    epsilon_label = "nonprivate" if privacy_mode == "disabled" else f"eps{privacy['target_epsilon']:g}"
    run_name = f"{cfg['dataset']['name']}_{variant}_{privacy_mode}_{epsilon_label}_seed{seed}"
    root = project_root()
    checkpoint_dir = root / "outputs" / "checkpoints"
    result_dir = root / "outputs" / "results"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / f"{run_name}_training.csv"

    fieldnames = [
        "epoch", "d_loss", "g_loss", "adv_loss", "fm_loss",
        "d_epsilon_spent", "total_epsilon_upper_bound",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, int(train_cfg["epochs"]) + 1):
            model.train()
            strict_feature_target = None
            if privacy_mode == "strict_dp" and float(train_cfg["feature_matching_weight"]) > 0:
                disabled_hooks = _disable_dp_hooks(model.discriminator)
                road_for_release = model.road_embeddings(node_features, edge_index).detach()
                strict_feature_target = private_feature_mean(
                    unwrap(model.discriminator),
                    feature_loader,
                    road_for_release,
                    feature_dim=int(unwrap(model.discriminator).classifier.in_features),
                    clip_norm=float(train_cfg["privacy"].get("strict_feature_clip_norm", 1.0)),
                    epsilon=float(privacy["feature_epsilon"]) / int(train_cfg["epochs"]),
                    delta=float(privacy["feature_delta"]) / int(train_cfg["epochs"]),
                    device=device,
                    seed=seed + 10000 + epoch,
                ).detach()
                _enable_dp_hooks(model.discriminator, disabled_hooks)
                model.train()

            sums = {"d": 0.0, "g": 0.0, "adv": 0.0, "fm": 0.0}
            batches = 0
            progress = tqdm(private_loader, desc=f"{run_name} epoch {epoch}")
            for batch in progress:
                real = batch["traj"].to(device)
                real_hour = batch["hour"].to(device)
                real_day = batch["day"].to(device)
                batch_size, sequence_length = real.shape
                real_labels = torch.ones(batch_size, device=device)
                fake_labels = torch.zeros(batch_size, device=device)

                if privacy_mode == "strict_dp":
                    start, generated_hour, generated_day = condition_prior.sample(
                        batch_size, sequence_length, device
                    )
                else:
                    start = real[:, 0]
                    generated_hour = real_hour
                    generated_day = real_day

                # Discriminator update: Opacus clips/noises one-trajectory gradients.
                set_requires_grad(model.discriminator, True)
                optimizer_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    detached_road = model.road_embeddings(node_features, edge_index).detach()
                    fake_hard = model.generator.generate_hard(
                        start, generated_hour, generated_day, detached_road, sequence_length, sample=True
                    )
                real_logits, _ = model.discriminator(real, real_hour, real_day, detached_road)
                fake_logits, _ = model.discriminator(
                    fake_hard.detach(), generated_hour, generated_day, detached_road
                )
                real_loss = F.binary_cross_entropy_with_logits(real_logits, real_labels, reduction="none")
                fake_loss = F.binary_cross_entropy_with_logits(fake_logits, fake_labels, reduction="none")
                d_loss = 0.5 * (real_loss + fake_loss).mean()
                d_loss.backward()
                optimizer_d.step()

                # Generator/GAT update. In strict_dp this consumes only DP objects.
                set_requires_grad(model.discriminator, False)
                disabled_hooks = _disable_dp_hooks(model.discriminator)
                optimizer_g.zero_grad(set_to_none=True)
                road_embeddings = model.road_embeddings(node_features, edge_index)
                generated = model.generator.generate_soft(
                    start,
                    generated_hour,
                    generated_day,
                    road_embeddings,
                    sequence_length,
                    tau=float(model_cfg.get("gumbel_tau", 0.8)),
                )
                plain_d = unwrap(model.discriminator)
                fake_for_generator, fake_features = plain_d.forward_sparse(
                    generated.candidate_ids,
                    generated.candidate_probs,
                    generated_hour,
                    generated_day,
                    road_embeddings,
                )
                adv_loss = F.binary_cross_entropy_with_logits(fake_for_generator, real_labels)
                fm_weight = float(train_cfg["feature_matching_weight"])
                if fm_weight <= 0:
                    fm_loss = torch.zeros((), device=device)
                elif privacy_mode == "strict_dp":
                    if strict_feature_target is None:
                        raise RuntimeError("Strict feature target was not created")
                    fm_loss = F.mse_loss(fake_features.mean(dim=0), strict_feature_target)
                else:
                    with torch.no_grad():
                        _, real_features = plain_d(real, real_hour, real_day, road_embeddings.detach())
                    fm_loss = F.mse_loss(fake_features.mean(dim=0), real_features.mean(dim=0))
                g_loss = adv_loss + fm_weight * fm_loss
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    generator_parameters, float(train_cfg.get("generator_grad_clip", 5.0))
                )
                optimizer_g.step()
                _enable_dp_hooks(model.discriminator, disabled_hooks)
                set_requires_grad(model.discriminator, True)

                batches += 1
                sums["d"] += float(d_loss.item())
                sums["g"] += float(g_loss.item())
                sums["adv"] += float(adv_loss.item())
                sums["fm"] += float(fm_loss.item())
                d_spent = 0.0 if privacy_engine is None else float(
                    privacy_engine.get_epsilon(float(privacy["d_delta"]))
                )
                total_bound = (
                    math.inf if privacy_mode == "disabled" else d_spent
                    + (
                        float(privacy["prior_epsilon"]) + float(privacy["feature_epsilon"])
                        if privacy_mode == "strict_dp" else 0.0
                    )
                )
                progress.set_postfix(
                    d=f"{d_loss.item():.3f}",
                    g=f"{g_loss.item():.3f}",
                    eps="NA" if math.isinf(total_bound) else f"{total_bound:.3f}",
                )

            if batches == 0:
                raise RuntimeError("Training loader produced no batches; reduce batch_size or disable drop_last")
            d_spent = 0.0 if privacy_engine is None else float(
                privacy_engine.get_epsilon(float(privacy["d_delta"]))
            )
            total_bound = (
                math.inf if privacy_mode == "disabled" else d_spent
                + (
                    float(privacy["prior_epsilon"]) + float(privacy["feature_epsilon"])
                    if privacy_mode == "strict_dp" else 0.0
                )
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "d_loss": sums["d"] / batches,
                    "g_loss": sums["g"] / batches,
                    "adv_loss": sums["adv"] / batches,
                    "fm_loss": sums["fm"] / batches,
                    "d_epsilon_spent": d_spent,
                    "total_epsilon_upper_bound": total_bound,
                }
            )
            log_file.flush()

    plain_discriminator = unwrap(model.discriminator)
    states = {
        "generator": {k: v.detach().cpu() for k, v in model.generator.state_dict().items()},
        "discriminator": {k: v.detach().cpu() for k, v in plain_discriminator.state_dict().items()},
    }
    if model.gat_encoder is not None:
        states["gat_encoder"] = {k: v.detach().cpu() for k, v in model.gat_encoder.state_dict().items()}
    if model.topology_embedding is not None:
        states["topology_embedding"] = {k: v.detach().cpu() for k, v in model.topology_embedding.state_dict().items()}

    d_spent = 0.0 if privacy_engine is None else float(
        privacy_engine.get_epsilon(float(privacy["d_delta"]))
    )
    total_bound = (
        math.inf if privacy_mode == "disabled" else d_spent
        + (
            float(privacy["prior_epsilon"]) + float(privacy["feature_epsilon"])
            if privacy_mode == "strict_dp" else 0.0
        )
    )
    checkpoint = {
        "schema_version": 2,
        "component_states": states,
        "variant": variant,
        "seed": seed,
        "config": cfg,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "condition_prior": condition_prior.state_dict(),
        "privacy": {
            **privacy,
            "d_epsilon_spent": d_spent,
            "total_epsilon_upper_bound": total_bound,
            "adjacency_unit": "one trajectory",
            "feature_matching_applied": float(train_cfg["feature_matching_weight"]) > 0,
            "feature_matching_privately_released": privacy_mode == "strict_dp"
            and float(train_cfg["feature_matching_weight"]) > 0,
            "end_to_end_dp_claim_supported": privacy_mode == "strict_dp",
        },
    }
    checkpoint_path = checkpoint_dir / f"{run_name}.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", default="full", choices=sorted(GNNTrajGAN.VALID_VARIANTS))
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    train(args.config, args.variant, args.epsilon, args.seed)


if __name__ == "__main__":
    main()
