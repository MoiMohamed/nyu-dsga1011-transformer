import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_utils import decode, load_vocab
from student.modules import TransformerLM

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

vocab, merges = load_vocab("data/tinystories_vocab_merges.pt")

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
model.load_state_dict(torch.load(Path(__file__).with_name("model.pth"), map_location=device))
model.eval()


def generate(x: torch.Tensor, max_gen: int = 100, temperature: float = 1, top_p_threshold: float = 0.9) -> list[str]:
    outputs = []
    with torch.no_grad():
        for i in range(max_gen):
            # at most 128 tokens (context size)
            logits = model(x[-128:])[-1]

            # softmax
            logits = torch.exp(logits / temperature)
            probs = logits / torch.sum(logits)

            # top-p
            sorted_probs, sorted_ids = torch.sort(probs, descending=True)

            cumulative_prop = torch.cumsum(sorted_probs, dim=0)
            keep_indeces = cumulative_prop - sorted_probs <= top_p_threshold
            sorted_probs = sorted_probs[keep_indeces]
            sorted_ids = sorted_ids[keep_indeces]
            sorted_probs = sorted_probs / torch.sum(sorted_probs)

            next_id = int(sorted_ids[torch.multinomial(sorted_probs, 1)])
            if next_id == 0:
                break

            x = torch.cat([x, torch.tensor([next_id], device=x.device)])

            docoded_token = decode(x.tolist(), vocab)
            outputs.append(docoded_token)

        return outputs


prompts = [
    [430, 439, 259, 398],
    [430, 439, 259, 398, 45, 401, 283, 259, 390, 477],
    [734, 267, 406, 405, 584],
]

for prompt_ids in prompts:
    x = torch.tensor(prompt_ids, device=device)
    outputs = generate(x)

    print("prompt:     " + decode(prompt_ids, vocab))
    print("prediction: " + outputs[-1])
    print()
