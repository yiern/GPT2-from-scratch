# MyLLM Architecture Breakdown

A character-level GPT-style language model implemented from scratch using PyTorch.

## Project Overview

**Location**: `/my_llm/MyLLM.py`  
**Type**: Autoregressive Transformer Language Model  
**Tokenization**: Character-level (not subword/BPE)  
**Reference**: Based on "LLMs-from-scratch" by Sebastian Raschka

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            MyLLM Training Pipeline                           │
└─────────────────────────────────────────────────────────────────────────────┘

    Raw Text Input (input.txt)
            │
            ▼
    ┌───────────────────────────────────────────┐
    │          Character-Level Tokenizer         │
    │  ┌─────────────────────────────────────┐   │
    │  │  unique_chr = list(set(data))       │   │
    │  │  stoi = {ch: i for i, ch in enumerate(unique_chr)}  │   │
    │  │  itos = {i: ch for i, ch in enumerate(unique_chr)}  │   │
    │  └─────────────────────────────────────┘   │
    │              vocab_size = 65 chars          │
    └───────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────────────────────────────┐
    │         Data Loading (get_batch)           │
    │  ┌─────────────────────────────────────┐   │
    │  │  Input:  x = [B, T] token IDs       │   │
    │  │  Target: y = [B, T] shifted tokens  │   │
    │  │  B=32, T=256                        │   │
    │  └─────────────────────────────────────┘   │
    └───────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────────────────────────────┐
    │    BigramLanguageModel (Main Module)       │
    │  ┌─────────────────────────────────────┐   │
    │  │  word_embedding: [vocab, n_embed]   │   │
    │  │  position_embedding: [block_size, n_embed] │   │
    │  └─────────────────────────────────────┘   │
    │              │                               │
    │              ▼                               │
    │  ┌─────────────────────────────────────┐   │
    │  │     TransformerBlock (x6)           │   │
    │  │  ┌───────────────────────────────┐  │   │
    │  │  │  LayerNorm                    │  │   │
    │  │  │         │                     │  │   │
    │  │  │         ▼                     │  │   │
    │  │  │  MultiHeadAttention (6 heads) │  │   │
    │  │  │  ┌─────────────────────────┐  │  │   │
    │  │  │  │  Head × 6 (each 64 dim) │  │  │   │
    │  │  │  │  - Key, Query, Value    │  │  │   │
    │  │  │  │  - Causal Mask (tril)   │  │  │   │
    │  │  │  │  - KV Cache buffers     │  │  │   │
    │  │  │  └─────────────────────────┘  │  │   │
    │  │  │         │                     │  │   │
    │  │  │         ▼                     │  │   │
    │  │  │  Residual Add                │  │   │
    │  │  └───────────────────────────────┘  │   │
    │  │              │                       │   │
    │  │              ▼                       │   │
    │  │  ┌───────────────────────────────┐  │   │
    │  │  │  LayerNorm                    │  │   │
    │  │  │         │                     │  │   │
    │  │  │         ▼                     │  │   │
    │  │  │  FeedForward Network          │  │   │
    │  │  │  ┌─────────────────────────┐  │  │   │
    │  │  │  │  Linear(384→1536)       │  │  │   │
    │  │  │  │  ReLU()                 │  │  │   │
    │  │  │  │  Linear(1536→384)       │  │  │   │
    │  │  │  │  Dropout(0.2)           │  │  │   │
    │  │  │  └─────────────────────────┘  │  │   │
    │  │  │         │                     │  │   │
    │  │  │         ▼                     │  │   │
    │  │  │  Residual Add                │  │   │
    │  │  └───────────────────────────────┘  │   │
    │  └─────────────────────────────────────┘   │
    │              │                               │
    │              ▼                               │
    │  ┌─────────────────────────────────────┐   │
    │  │  Final LayerNorm + LM Head          │   │
    │  │  LayerNorm → Linear(vocab_size)     │   │
    │  └─────────────────────────────────────┘   │
    └───────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────────────────────────────┐
    │              Output Layer                  │
    │  ┌─────────────────────────────────────┐   │
    │  │  logits: [B, T, vocab_size]         │   │
    │  │  loss = cross_entropy(logits, y)    │   │
    │  └─────────────────────────────────────┘   │
    └───────────────────────────────────────────┘
            │
            ▼
    ┌───────────────────────────────────────────┐
    │        Text Generation (generate)          │
    │  ┌─────────────────────────────────────┐   │
    │  │  Autoregressive sampling loop       │   │
    │  │  - Use KV cache for efficiency      │   │
    │  │  - softmax → multinomial sampling   │   │
    │  │  - Concatenate new token            │   │
    │  └─────────────────────────────────────┘   │
    └───────────────────────────────────────────┘
```

---

## Model Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `batch_size` | 32 | Number of sequences per batch |
| `block_size` | 256 | Maximum context length (tokens) |
| `n_embed` | 384 | Embedding dimension per token |
| `n_head` | 6 | Number of attention heads |
| `n_layer` | 6 | Number of transformer blocks |
| `dropout` | 0.2 | Dropout probability |
| `max_iters` | 5000 | Training iterations |
| `eval_interval` | 500 | Validation frequency |
| `eval_iters` | 200 | Samples per evaluation |
| `learning_rate` | 1e-3 | Initial learning rate |

### Derived Values

| Parameter | Value | Description |
|-----------|-------|-------------|
| `head_size` | 64 | `n_embed / n_head = 384 / 6` |
| `ff_expansion` | 4x | FFN hidden dim = `4 * n_embed` |
| `total_params` | ~13M | Approximate model size |

---

## Component Details

### 1. Tokenizer (Character-Level)

**Location**: Lines 31-44

```python
unique_chr = list(set(data))
vocab_size = len(unique_chr)  # Typically 65 (printable ASCII)

stoi = {ch: i for i, ch in enumerate(unique_chr)}  # String to Index
itos = {i: ch for i, ch in enumerate(unique_chr)}  # Index to String
```

**Characteristics**:
- Each character becomes a token (no subword merging)
- Fixed vocabulary of 65 characters (ASCII)
- Simple encode/decode functions for string ↔ tensor conversion

**Pros**: No out-of-vocabulary tokens, handles any text  
**Cons**: Longer sequences, less efficient representation

### 2. Data Loading

**Location**: Lines 22-27, 47-50

```python
def get_batch(split):
    ix = torch.randint(low=0, high=len(data_split) - block_size, size=(batch_size,))
    x = torch.stack([data_split[i : i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1 : i + block_size + 1] for i in ix])
    return x, y
```

**Key Points**:
- Random sampling from training/test data
- Input `x` and target `y` are shifted by 1 (next-token prediction)
- Shape: `[B=32, T=256]`

### 3. BigramLanguageModel (Main Module)

**Location**: Lines 56-114

#### Embedding Layer

```python
self.word_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=n_embed)
self.position_embedding = nn.Embedding(num_embeddings=block_size, embedding_dim=n_embed)
```

| Component | Shape | Purpose |
|-----------|-------|---------|
| `word_embedding` | `[vocab_size, n_embed]` | Learn token meanings |
| `position_embedding` | `[block_size, n_embed]` | Learn position information |

#### Forward Pass

```python
def forward(self, idx, targets=None, use_cache=False):
    B, T = idx.shape
    
    token_embedding = self.word_embedding(idx)  # (B, T, C)
    position_embedding = self.position_embedding(torch.arange(T))
    input_embedding = token_embedding + position_embedding
    
    # Process through transformer blocks
    for i, block in enumerate(self.blocks):
        cache_posi = T - 1 if use_cache else None
        input_embedding = block(input_embedding, use_cache=use_cache, 
                                 cache_position=cache_posi)
    
    logits = self.lm_head(input_embedding)  # (B, T, vocab_size)
    
    # Compute loss if targets provided
    if targets is not None:
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
    
    return logits, loss
```

#### Generation

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]  # Keep only last 256 tokens
        logits, _ = self(idx_cond, use_cache=True)
        logits = logits[:, -1, :]  # Get last position
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
```

### 4. TransformerBlock

**Location**: Lines 211-230

```python
class TransformerBlock(nn.Module):
    def __init__(self, n_embed, n_head):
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
```

**Architecture**: Pre-norm transformer block
```
Input → LayerNorm → MultiHeadAttention → Add → LayerNorm → FeedForward → Add → Output
                      ↑                                   ↑
                      │                                   │
              Residual Connection                  Residual Connection
```

### 5. MultiHeadAttention

**Location**: Lines 175-191

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(in_features=n_embed, out_features=n_embed)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, use_cache=False, cache_position=None):
        out = torch.cat([h(x, use_cache=use_cache, cache_position=cache_position) 
                        for h in self.heads], dim=-1)
        out = self.dropout(self.projection(out))
        return out
```

**Structure**:
- 6 heads × 64 dimensions each = 384 total
- Concatenate heads along feature dimension
- Final projection back to `n_embed`

### 6. Single Head (Self-Attention)

**Location**: Lines 118-171

```python
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        
        # KV Cache buffers for efficient generation
        self.register_buffer("k_cache", torch.zeros(batch_size, block_size, head_size), 
                           persistent=False)
        self.register_buffer("v_cache", torch.zeros(batch_size, block_size, head_size), 
                           persistent=False)
    
    def forward(self, token_embeddings, use_cache=False, cache_position=None):
        B, T, C = token_embeddings.shape
        
        # Compute Q, K, V
        query = self.query(token_embeddings)
        
        if use_cache and cache_position is not None:
            key = self.key(token_embeddings)
            value = self.value(token_embeddings)
            
            # Update KV cache
            self.k_cache[:B, cache_position:cache_position + 1] = key
            self.v_cache[:B, cache_position:cache_position + 1] = value
            
            key = self.k_cache[:B, :T]
            value = self.v_cache[:B, :T]
        else:
            key = self.key(token_embeddings)
            value = self.value(token_embeddings)
        
        # Scaled dot-product attention
        weight = query @ key.transpose(-2, -1) * C**-0.5
        
        if not use_cache:
            weight = weight.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        
        weight = F.softmax(weight, dim=-1)
        weight = self.dropout(weight)
        out = weight @ value
        
        return out
```

#### Attention Formula

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**Components**:
- **Query**: "What am I looking for?"
- **Key**: "What do I contain?"
- **Value**: "What information do I provide?"

#### Causal Mask

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

Creates a lower-triangular matrix to prevent attending to future tokens:

```
Position 0: [1, 0, 0, 0]  Can only see self
Position 1: [1, 1, 0, 0]  Can see self + previous
Position 2: [1, 1, 1, 0]  Can see self + 2 previous
Position 3: [1, 1, 1, 1]  Can see all
```

#### KV Cache

**Purpose**: Efficient autoregressive generation by caching computed keys/values.

```python
# Training: No cache, compute full context
# Generation: Cache K and V, only compute for new token
```

**Advantage**: O(1) per token instead of O(n) during generation.

### 7. FeedForward Network

**Location**: Lines 195-207

```python
class FeedForward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),  # Expand: 384 → 1536
            nn.ReLU(),                         # Activation (note: uses ReLU, not GELU)
            nn.Linear(4 * n_embed, n_embed),  # Project back: 1536 → 384
            nn.Dropout(dropout),
        )
    
    def forward(self, token_embeddings):
        return self.net(token_embeddings)
```

**Architecture**: 4x expansion pattern
```
384 → 1536 → 384
```

**Note**: Uses ReLU instead of GELU (unlike GPT-2 standard).

### 8. Layer Normalization

**Location**: PyTorch `nn.LayerNorm`

Applied before attention and feed-forward (pre-norm):
```python
out = token_embeddings + self.sa_heads(self.ln1(token_embeddings), ...)
out = out + self.ffwd(self.ln2(out))
```

**Benefits**:
- Stabilizes training
- Allows deeper networks
- Better gradient flow

---

## Training Configuration

**Location**: Lines 248-271

```python
model_0 = BigramLanguageModel()
epochs = 10000
optimizer = torch.optim.AdamW(model_0.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

for epoch in range(epochs):
    xb, yb = get_batch("train")
    pred_logits, loss = model_0(xb, yb)
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()
```

### Loss Function

**Cross-Entropy Loss** for next-token prediction:

```python
loss = F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))
```

**Training Objective**: Minimize negative log likelihood of next token.

### Learning Rate Schedule

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
```

- Starts at `lr=1e-3`
- Cosine decay to ~0 over 10,000 epochs
- No warmup phase

### Evaluation

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            Xv, Yv = get_batch("val")
            logits, loss = model_0(Xv, Yv)
            losses[k] = loss.item()
        out[split] = losses.mean()
    return out
```

---

## Key Design Decisions

### 1. Character-Level Tokenization

| Aspect | Character-Level | BPE/Word-Level |
|--------|-----------------|----------------|
| Vocab Size | ~65 | 30K-50K |
| Sequence Length | Longer | Shorter |
| OOV Handling | None needed | Unknown tokens |

### 2. Pre-Norm Architecture

```
Pre-Norm (Used):    x → LN → Attention → Add → LN → FFN → Add
Post-Norm:          x → Attention → Add → LN → FFN → Add → LN
```

**Why Pre-Norm?**:
- More stable training
- Better gradient flow
- Enables deeper networks

### 3. Causal Masking

**During Training**: Apply mask to full sequence

**During Generation**: Use KV cache with position tracking

### 4. KV Cache Implementation

```python
self.register_buffer("k_cache", torch.zeros(batch_size, block_size, head_size))
self.register_buffer("v_cache", torch.zeros(batch_size, block_size, head_size))
```

**Benefits**:
- Avoids recomputing attention for all previous tokens
- Constant memory per generation step
- Registered as buffer (saved with model)

---

## Data Flow Summary

### Training Flow

```
Input Text
    ↓
Character Tokenizer → [B=32, T=256] token IDs
    ↓
Embedding Lookup → [B=32, T=256, C=384] (token + position)
    ↓
Transformer Blocks (×6) → [B=32, T=256, C=384]
    ↓
LayerNorm + Linear → [B=32, T=256, vocab=65] logits
    ↓
cross_entropy(logits, targets) → scalar loss
    ↓
Backpropagation → Update weights
```

### Generation Flow

```
Input: [1, T] token IDs
    ↓
For each new token (1 to max_new_tokens):
    ↓
    Embed tokens → [1, T, C]
    ↓
    Transformer blocks (with KV cache)
    → Cache K at position T-1, V at position T-1
    → Use cached K[:T], V[:T] for attention
    ↓
    Get last position logits → [vocab]
    ↓
    softmax → multinomial → sample next token
    ↓
    Append to sequence
    ↓
Output: [1, T + max_new_tokens] token IDs
    ↓
Decode to text
```

---

## Memory Requirements

### Training

| Component | Memory |
|-----------|--------|
| Embeddings | 2 × 65 × 384 × 4B ≈ 200 KB |
| Transformer Blocks (×6) | ~12M parameters × 4B ≈ 48 MB |
| Activations | B × T × C × layers × 2 ≈ 32 × 256 × 384 × 6 × 2 ≈ 38 MB |
| **Total** | ~100 MB |

### Inference (Generation)

- Same model memory
- KV cache: `2 × batch × block_size × head_size × n_head`
- `2 × 32 × 256 × 64 × 6 × 4B ≈ 4 MB`

---

## Comparison with GPT-2

| Aspect | MyLLM | GPT-2 Small |
|--------|-------|-------------|
| Vocabulary | 65 (chars) | 50,257 (BPE) |
| n_embed | 384 | 768 |
| n_head | 6 | 12 |
| n_layer | 6 | 12 |
| FFN Expansion | 4x | 4x |
| Activation | ReLU | GELU |
| Attention | Multi-Head | Multi-Head |
| Positional | Learned | Learned |
| KV Cache | Yes | Yes |
| Weight Tying | No | Yes |

---

## Files Reference

| File | Purpose |
|------|---------|
| `my_llm/MyLLM.py` | Main training script and model definition |
| `LLMs-from-scratch/` | Reference implementations and utilities |
| `gpt2_architecture_breakdown.md` | Detailed GPT-2 architecture walkthrough |

---

## Usage

### Training

```bash
cd my_llm && python MyLLM.py
```

### Generate Text

```python
from MyLLM import BigramLanguageModel, encode, decode

model = BigramLanguageModel()
# Load trained weights...

# Generate
context = torch.tensor([encode("Hello ")], dtype=torch.long)
generated = model.generate(context, max_new_tokens=100)
text = decode(generated[0].tolist())
print(text)
```

---

## Future Improvements

1. **GELU Activation**: Replace ReLU with GELU for better performance
2. **BPE Tokenization**: Implement byte-pair encoding for efficiency
3. **RoPE Positional Embeddings**: Support longer context windows
4. **Attention Sparsity**: Implement GQA or MQA for larger models
5. **Mixed Precision**: Use torch.cuda.amp for faster training
6. **Gradient Accumulation**: Support larger effective batch sizes
7. **Learning Rate Warmup**: Add warmup phase to scheduler
8. **Checkpoint Saving**: Save/load model checkpoints
9. **TensorBoard Logging**: Track training metrics
10. **Distributed Training**: Multi-GPU support with DDP
