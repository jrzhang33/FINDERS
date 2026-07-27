import argparse

import torch

from FINDERS import BehaviorQABatch, FINDERS, FINDERSConfig, make_synthetic_batch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--router", action="store_true")
    return parser.parse_args()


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
        dropout=0.0,
    )
    device = torch.device(args.device)
    model = FINDERS(config).to(device).eval()
    batch = make_synthetic_batch(config, args.batch_size, args.seed, 0.2).to(device)
    inference_batch = BehaviorQABatch(
        behaviors=batch.behaviors,
        query=batch.query,
        answer=None,
        modality_mask=batch.modality_mask,
    )
    with torch.no_grad():
        user_embedding = model.encode(inference_batch, use_router=args.router)
    print(user_embedding.cpu())


if __name__ == "__main__":
    main()
