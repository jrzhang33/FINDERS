import argparse
import json

import torch

from FINDERS import FINDERS, FINDERSConfig, make_synthetic_batch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run_step(model, batch, optimizer, stage, seed, slot_weight):
    optimizer.zero_grad(set_to_none=True)
    output = model(batch, stage=stage, seed=seed, slot_weight=slot_weight)
    output.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    model.project_parameters()
    return output.loss.detach().item()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    config = FINDERSConfig(
        vocab_size=512,
        hidden_size=64,
        num_heads=4,
        num_layers=2,
        feedforward_size=128,
        behavior_length=8,
        query_length=6,
        answer_length=6,
        max_sequence_length=256,
    )
    device = torch.device(args.device)
    model = FINDERS(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    stages = ("stage1", "stage2") if args.stage == "both" else (args.stage,)
    history = []
    for step in range(args.steps):
        batch = make_synthetic_batch(
            config,
            batch_size=args.batch_size,
            seed=args.seed + step,
            missing_probability=0.15,
        ).to(device)
        metrics = {"step": step + 1}
        slot_weight = step / max(args.steps - 1, 1)
        for stage in stages:
            metrics[stage] = run_step(
                model,
                batch,
                optimizer,
                stage,
                args.seed + step,
                slot_weight,
            )
        metrics["gamma"] = model.gamma.detach().item()
        metrics["slot_weight"] = slot_weight
        history.append(metrics)
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
