import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_utils import decode, load_memmap_dataset, load_vocab
from student.modules import (
    AdamW,
    TransformerLM,
    cosine_annealing_scheduler,
    cross_entropy_loss,
    data_loader,
    gradient_clipping,
)

NUM_STEPS = 10000
MAX_LR = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 500
MAX_GRAD_NORM = 1.0

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

dataset = load_memmap_dataset("data/tinystories_valid.bin", "data/tinystories_valid.meta")
vocab, merges = load_vocab("data/tinystories_vocab_merges.pt")

show_inputs, show_targets = data_loader(dataset, 1, 16, device=device)

model = TransformerLM(
    vocab_size=10000,
    context_length=128,
    num_layers=4,
    d_model=128,
    num_heads=4,
    d_ff=384,
    rope_theta=10000.0,
    use_rope=True,
    device=device,
)

optim = AdamW(model.parameters(), lr=MAX_LR)

log_path = Path(__file__).with_name("train_log.csv")
log_file = open(log_path, "w", newline="")
writer = csv.writer(log_file)
writer.writerow(["step", "loss", "ppl", "lr"])

decode_path = Path(__file__).with_name("decode_log.csv")
decode_file = open(decode_path, "w", newline="")
decode_writer = csv.writer(decode_file)
decode_writer.writerow(["step", "gold", "pred"])

for step in range(NUM_STEPS):
    # forward pass
    inputs, targets = data_loader(dataset, 32, 128, device=device)

    predictions = model(inputs)

    # loss calc
    loss = cross_entropy_loss(
        predictions.reshape(-1, predictions.shape[-1]),
        targets.reshape(-1),
    )

    # backprob and clipping
    optim.zero_grad()
    loss.backward()
    gradient_clipping(model.parameters(), MAX_GRAD_NORM)

    # adamw update with cosine annealing scheduler
    lr = cosine_annealing_scheduler(step, MAX_LR, MIN_LR, WARMUP_STEPS, NUM_STEPS)
    optim.step(lr=lr)

    # reporting loss, perp, lr
    loss_value = loss.item()
    ppl_value = loss.exp().item()

    print(f"step {step:4d}  loss {loss_value:.4f}  ppl {ppl_value:.2f}  lr {lr:.2e}")
    writer.writerow([step, loss_value, ppl_value, lr])
    log_file.flush()

    # decoding on a fixed example
    if step % 50 == 0:
        with torch.no_grad():
            pred_ids = model(show_inputs).max(dim=-1).indices[0]

        gold = decode(show_inputs[0].tolist() + [int(show_targets[0, -1])], vocab).replace("\n", " ")
        pred = decode([int(show_inputs[0, 0])] + pred_ids.tolist(), vocab).replace("\n", " ")
        print("gold: " + gold)
        print("pred: " + pred)
        decode_writer.writerow([step, gold, pred])
        decode_file.flush()

log_file.close()
decode_file.close()
torch.save(model.state_dict(), Path(__file__).with_name("model.pth"))
