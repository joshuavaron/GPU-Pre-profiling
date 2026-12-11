"""MNIST classifier training job.

Uses synthetic MNIST-shaped data (1x28x28 images, 10 classes), so it needs no download and no
torchvision. Tensor shapes, and therefore GPU memory use, match a run on the real dataset.

Each epoch's metrics and a final "finished" record go to a results log (JSON lines). A config
that already has a "finished" record there is skipped, so rerunning a sweep only trains what is
missing. Pass --force to train anyway.

    python mnist.py --model mlp
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class CNN(nn.Module):
    """The classic PyTorch MNIST example network. Convolutions go through cuDNN."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)


def synthetic_mnist(n, generator):
    images = torch.rand(n, 1, 28, 28, generator=generator)
    labels = torch.randint(0, 10, (n,), generator=generator)
    return TensorDataset(images, labels)


def train(model, loader, optimizer, device, epoch, log_every):
    model.train()
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            print(f"epoch {epoch} step {step:4d}/{len(loader)}  loss {loss.item():.4f}")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = torch.zeros((), device=device)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum")
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    loss, accuracy = loss_sum.item() / total, correct / total
    print(f"eval  loss {loss:.4f}  accuracy {accuracy:.4f}")
    return loss, accuracy


def read_results(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_result(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--test-batch-size", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train-size", type=int, default=60000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-log", default="mnist_results.log")
    p.add_argument("--force", action="store_true", help="train even if the results log has this config")
    args = p.parse_args()

    config = {k: getattr(args, k) for k in
              ("model", "batch_size", "epochs", "lr", "train_size", "test_size", "seed")}
    done = [r for r in read_results(args.results_log)
            if r["event"] == "finished" and r["config"] == config]
    if done and not args.force:
        print(f"skipping: {args.results_log} already has this config "
              f"(accuracy {done[-1]['accuracy']:.4f})")
        return

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(synthetic_mnist(args.train_size, g), batch_size=args.batch_size,
                              shuffle=True, pin_memory=args.pin_memory)
    test_loader = DataLoader(synthetic_mnist(args.test_size, g), batch_size=args.test_batch_size,
                             pin_memory=args.pin_memory)

    model = (MLP() if args.model == "mlp" else CNN()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model}: {n_params:,} parameters on {device}")

    for epoch in range(1, args.epochs + 1):
        train(model, train_loader, optimizer, device, epoch, args.log_every)
        loss, accuracy = evaluate(model, test_loader, device)
        append_result(args.results_log, {"event": "epoch", "config": config, "epoch": epoch,
                                         "loss": loss, "accuracy": accuracy})
    on_gpu = device.type == "cuda"
    if on_gpu:
        torch.cuda.synchronize(device)
    append_result(args.results_log, {"event": "finished", "config": config, "accuracy": accuracy,
                                     "device": torch.cuda.get_device_name(device) if on_gpu else "cpu"})
    print(f"wrote results to {args.results_log}")
    if not on_gpu:
        return

    # PyTorch's own accounting, for comparison with an external memory profiler.
    mib = 2**20
    print(f"torch max_memory_allocated {torch.cuda.max_memory_allocated(device) / mib:.1f} MiB  "
          f"max_memory_reserved {torch.cuda.max_memory_reserved(device) / mib:.1f} MiB")


if __name__ == "__main__":
    main()
