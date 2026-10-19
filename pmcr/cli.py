"""CPU-first synthetic demo and preprocessed episodic train/evaluate commands."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from pmcr.data import EpisodeDataset
from pmcr.decoder import foreground_dice, segmentation_loss
from pmcr.model import PMCR


ABLATIONS = ("baseline", "pcm", "crr", "both")


def _configuration(channels, num_classes, max_shots, ablation):
    return {"channels": channels, "num_classes": num_classes, "max_shots": max_shots,
            "pcm_enabled": ablation in ("pcm", "both"),
            "crr_enabled": ablation in ("crr", "both")}


def _move(episode, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in episode.items()}


def _forward(model, episode, auxiliary=True):
    return model(episode["support_images"], episode["support_masks"],
                 episode["query_image"], episode["class_id"], compute_auxiliary=auxiliary)


def _train(model, episodes, steps, device):
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.95)
    losses = []
    for step in range(steps):
        episode = _move(episodes[step % len(episodes)], device)
        optimizer.zero_grad(set_to_none=True)
        outputs = _forward(model, episode)
        loss = segmentation_loss(outputs["logits"], episode["query_mask"], outputs["loss_be"])["total"]
        if not torch.isfinite(loss):
            raise ValueError("training produced nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("training produced nonfinite gradients")
        optimizer.step()
        model.update_memory(episode["class_id"], outputs)
        scheduler.step()
        losses.append(loss.detach().item())
    return losses


def _synthetic():
    masks = torch.zeros(1, 16, 16)
    masks[:, 4:12, 4:12] = 1
    return [{"support_images": torch.randn(1, 3, 16, 16), "support_masks": masks,
             "query_image": torch.randn(1, 3, 16, 16), "query_mask": masks.long(), "class_id": 0}]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="train only on generated synthetic images")
    train = commands.add_parser("train", help="train from already preprocessed NPZ episodes")
    evaluate = commands.add_parser("evaluate")
    for command in (demo, train):
        command.add_argument("--steps", type=int, default=3)
        command.add_argument("--ablation", choices=ABLATIONS, default="both")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--channels", type=int, default=32)
    train.add_argument("--episodes", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--num-classes", type=int, default=1)
    train.add_argument("--device", default="cpu")
    evaluate.add_argument("--episodes", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command in ("demo", "train"):
        if args.steps < 1:
            parser.error("--steps must be positive")
        if args.command == "train" and Path(args.output).exists():
            parser.error("refusing to overwrite an existing checkpoint")
        torch.manual_seed(args.seed)
        device = torch.device("cpu" if args.command == "demo" else args.device)
        if args.command == "demo":
            episodes = _synthetic()
            num_classes, max_shots = 1, 1
        else:
            dataset = EpisodeDataset(args.episodes, args.num_classes)
            episodes = dataset
            num_classes, max_shots = args.num_classes, dataset.max_shots
        config = _configuration(args.channels, num_classes, max_shots, args.ablation)
        model = PMCR(**config).to(device)
        losses = _train(model, episodes, args.steps, device)
        result = {"command": args.command, "ablation": args.ablation, "steps": args.steps, "losses": losses}
        if args.command == "train":
            checkpoint = {"config": config, "state_dict": model.state_dict(),
                          "training": {"steps": args.steps, "seed": args.seed, "ablation": args.ablation,
                                       "optimizer": "SGD", "lr": 0.001, "momentum": 0.9,
                                       "weight_decay": 5e-4, "scheduler_step": 1000, "scheduler_gamma": 0.95}}
            # Serialize to our own temporary file in the destination directory, then
            # publish it with a same-filesystem hard link: a failed or interrupted
            # serialization leaves no destination behind, and a destination that
            # appeared during training is never replaced.
            destination = Path(args.output)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent,
                                                 prefix=destination.name + ".",
                                                 suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    torch.save(checkpoint, handle)
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    parser.error("refusing to overwrite an existing checkpoint")
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            result["checkpoint"] = str(args.output)
    else:
        device = torch.device(args.device)
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model = PMCR(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        episodes = EpisodeDataset(args.episodes, model.num_classes)
        model.eval()
        scores = []
        with torch.no_grad():
            for episode in episodes:
                episode = _move(episode, device)
                outputs = _forward(model, episode, auxiliary=False)
                scores.append(foreground_dice(outputs["logits"], episode["query_mask"]))
        result = {"command": "evaluate", "episodes": len(scores), "mean_foreground_dice": sum(scores) / len(scores)}
    print(json.dumps(result))
    return result
