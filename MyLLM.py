import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(1337)
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {device}")

batch_size = 32
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters = 200
n_embed = 384
dropout = 0.2
n_head = 6
n_layer = 6

with open("input.txt", "r", encoding="utf-8") as f:
    data = f.read()


def get_batch(split):
    data_split = train_data if split == "train" else test_data
    ix = torch.randint(low=0, high=len(data_split) - block_size, size=(batch_size,))
    x = torch.stack([data_split[i : i + block_size] for i in ix])  # (B, T)
    y = torch.stack([data_split[i + 1 : i + block_size + 1] for i in ix])  # (B, T)
    return x, y


# Part 1: Token generation
unique_chr = list(set(data))
vocab_size = len(unique_chr)

stoi = {ch: i for i, ch in enumerate(unique_chr)}
itos = {i: ch for i, ch in enumerate(unique_chr)}


# Part 2: Encoding
def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]


def decode(tokens: list[int]) -> str:
    return "".join(itos[i] for i in tokens)


data = torch.tensor(encode(data), dtype=torch.long, device=device)
split = int(0.9 * len(data))
train_data = data[:split]
test_data = data[split:]

xb, yb = get_batch("train")


# Part 3: Embedding
class BigramLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.word_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=n_embed
        )

        self.position_embedding = nn.Embedding(
            num_embeddings=block_size, embedding_dim=n_embed
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock(n_embed, n_head=n_head) for _ in range(n_layer)]
        )

        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(in_features=n_embed, out_features=vocab_size)

    def forward(self, idx, targets=None, use_cache=False):
        B, T = idx.shape  # (B, T)

        token_embedding = self.word_embedding(idx)  # (B, T, C)
        position_embedding = self.position_embedding(
            torch.arange(T, device=device)
        )  # (T, C)

        input_embedding = (
            token_embedding + position_embedding
        )  # (B, T, C) + (T, C) -> (B, T, C)

        for i, block in enumerate(self.blocks):
            cache_posi = T - 1 if use_cache else None
            input_embedding = block(
                input_embedding, use_cache=use_cache, cache_position=cache_posi
            )

        x = input_embedding
        logits = self.lm_head(x)  # (B, T, C) @ (C, vocab_size)^T -> (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)  # (B*T, C) - squash B,T for cross_entropy
            targets = targets.view(B * T)  # (B*T,)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]  # (B, T) -> crop to last block_size tokens
            logits, loss = self(idx_cond, use_cache=True)
            logits = logits[:, -1, :]  # (B, T, C) -> (B, C) - take last timestep
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, C) -> (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T) + (B, 1) -> (B, T+1)
        return idx


# Part 3: Self - Attention
class Head(nn.Module):
    def __init__(self, head_size) -> None:
        super().__init__()

        self.key = nn.Linear(in_features=n_embed, out_features=head_size, bias=False)
        self.query = nn.Linear(in_features=n_embed, out_features=head_size, bias=False)
        self.value = nn.Linear(in_features=n_embed, out_features=head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size, device=device))
        )
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "k_cache",
            torch.zeros(batch_size, block_size, head_size, device=device),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(batch_size, block_size, head_size, device=device),
            persistent=False,
        )

    def forward(self, token_embeddings, use_cache=False, cache_position=None):
        B, T, C = token_embeddings.shape
        query = self.query(token_embeddings)
        if use_cache and cache_position is not None:
            key = self.key(token_embeddings)
            value = self.value(token_embeddings)

            self.k_cache[:B, cache_position] = key.squeeze(1)
            self.v_cache[:B, cache_position] = value.squeeze(1)

            key = self.k_cache[:B, : cache_position + 1]
            value = self.v_cache[:B, : cache_position + 1]
        else:
            key = self.key(token_embeddings)
            value = self.value(token_embeddings)

        weight = query @ key.transpose(-2, -1) * C**-0.5
        weight = weight.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        weight = F.softmax(weight, dim=-1)

        weight = self.dropout(weight)

        out = weight @ value

        return out


# Part 3.5: Multi head attention
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size) -> None:
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(in_features=n_embed, out_features=n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, use_cache=False, cache_position=None):
        out = torch.cat(
            [
                h(x, use_cache=use_cache, cache_position=cache_position)
                for h in self.heads
            ],
            dim=-1,  # concat heads along C dim: (B, T, head_size) * n_head -> (B, T, C)
        )
        out = self.dropout(self.projection(out))
        return out


# Part 4: Feed Forward
class FeedForward(nn.Module):
    def __init__(self, n_embed) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.GELU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, token_embeddings):
        return self.net(token_embeddings)


# Part 5: Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, n_embed, n_head) -> None:
        super().__init__()

        head_size = n_embed // n_head
        self.sa_heads = MultiHeadAttention(num_heads=n_head, head_size=head_size)

        self.ffwd = FeedForward(n_embed)

        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, token_embeddings, use_cache=False, cache_position=None):
        out = token_embeddings + self.sa_heads(
            self.ln1(token_embeddings),
            use_cache=use_cache,
            cache_position=cache_position,
        )
        out = out + self.ffwd(self.ln2(out))
        return out


@torch.no_grad()
def estimate_loss():
    out = {}
    model_0.eval()
    for split in ["train", "test"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            Xv, Yv = get_batch(split)
            logits, loss = model_0(Xv, Yv)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model_0.train()
    return out


model_0 = BigramLanguageModel()
epochs = 10000
optimizer = torch.optim.AdamW(model_0.parameters(), lr=1e-3, weight_decay=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

for epoch in range(epochs):
    xb, yb = get_batch("train")
    model_0.train()

    pred_logits, loss = model_0(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    scheduler.step()

    if epoch % 1000 == 0:
        losses = estimate_loss()
        print(
            f"step {epoch}: train loss {losses['train']:.4f}, test loss {losses['test']:.4f}"
        )
