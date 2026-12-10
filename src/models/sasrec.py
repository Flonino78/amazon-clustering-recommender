"""SASRec: self-attentive sequential recommendation (deep learning, outside the course scope).

Owner: Raphaël. Status: experiment, to be discussed before adding it to the frozen models.

Reference:
    Kang, W.-C. and McAuley, J. (2018). Self-Attentive Sequential Recommendation.
    IEEE ICDM. https://arxiv.org/abs/1808.09781

Principle:
    A small Transformer reads the chronological sequence of products a user
    reviewed and predicts the next one. Each product has a learned embedding;
    causal self-attention lets every position look only at earlier products.
    The score of a candidate product is the dot product between the last hidden
    state of the user's sequence and the candidate's embedding.

Training (train interactions only):
    - Sequences sorted by (timestamp, parent_asin), the split order.
    - Internal early stopping without touching the validation split: the LAST
      training product of each user is held out as an internal target. The model
      trains on the earlier products (next-item objective at every position,
      binary cross-entropy with sampled negatives, as in the paper) and the
      epoch with the best internal HitRate@10 is kept.
    - The internal target is never a validation or test event.

Prediction (common interface):
    - The input sequence is the user's history in seen_interactions
      (validation: train; test: train + validation), last max_len products.
    - All eligible candidates are scored; seen products are excluded.
    - A user with no known product gets the popularity ranking (like the other models).

Requires PyTorch (already installed for the BLaIR extension).

Limits to report:
    - GPU runs are not bit-for-bit reproducible; CPU runs with the same seed are.
    - Early stopping uses an internal split of train, not the validation split,
      but hyperparameters chosen by comparing validation results are still tuned
      on validation, as for every model.
"""

import copy
import time

import numpy as np
import pandas as pd

from .baselines import _recommendation_frame


ORDER = ["user_id", "timestamp", "parent_asin"]


def _torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError("SASRec needs PyTorch: pip install torch") from error
    return torch


def left_pad(sequence, max_len: int) -> list:
    """Keep the last max_len codes and pad on the left with 0 (padding index)."""
    sequence = list(sequence)[-max_len:]
    return [0] * (max_len - len(sequence)) + sequence


def _network(torch, n_items: int, max_len: int, hidden: int, n_blocks: int,
             n_heads: int, dropout: float):
    nn = torch.nn

    class Block(nn.Module):
        """Pre-norm self-attention block of the reference implementation."""

        def __init__(self):
            super().__init__()
            self.attention_norm = nn.LayerNorm(hidden, eps=1e-8)
            self.attention = nn.MultiheadAttention(hidden, n_heads, dropout=dropout,
                                                   batch_first=True)
            self.forward_norm = nn.LayerNorm(hidden, eps=1e-8)
            self.forward_layer = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.Dropout(dropout))

        def forward(self, x, causal_mask):
            query = self.attention_norm(x)
            attended, _ = self.attention(query, x, x, attn_mask=causal_mask, need_weights=False)
            x = query + attended
            x = self.forward_norm(x)
            return x + self.forward_layer(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.item_embedding = nn.Embedding(n_items + 1, hidden, padding_idx=0)
            self.position_embedding = nn.Embedding(max_len, hidden)
            self.dropout = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([Block() for _ in range(n_blocks)])
            self.last_norm = nn.LayerNorm(hidden, eps=1e-8)

        def encode(self, sequences):
            """(batch, max_len) product codes -> (batch, max_len, hidden) states."""
            length = sequences.shape[1]
            positions = torch.arange(length, device=sequences.device).unsqueeze(0)
            x = self.item_embedding(sequences) * hidden ** 0.5 + self.position_embedding(positions)
            x = self.dropout(x)
            keep = (sequences > 0).unsqueeze(-1).to(x.dtype)
            x = x * keep
            causal = torch.triu(torch.ones(length, length, dtype=torch.bool,
                                           device=sequences.device), diagonal=1)
            for block in self.blocks:
                x = block(x, causal) * keep
            return self.last_norm(x)

    return Net()


class SASRecRecommender:
    def __init__(self, hidden=64, n_blocks=2, n_heads=1, max_len=50, dropout=0.2,
                 lr=0.001, batch_size=128, max_epochs=50, patience=5, n_negatives=1,
                 monitor_users=10000, seed=42, device="auto"):
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.max_len = max_len
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.n_negatives = n_negatives
        self.monitor_users = monitor_users
        self.seed = seed
        self.device = device

    # ------------------------------------------------------------------ helpers
    def _device(self, torch):
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _sequences(self, interactions) -> dict:
        """{user: [product codes in chronological order]} for known products only."""
        if "timestamp" not in interactions:
            raise ValueError("SASRec needs the timestamp column")
        ordered = interactions.sort_values(ORDER, kind="mergesort")
        codes = ordered["parent_asin"].map(self.code_)
        known = codes.notna()
        frame = pd.DataFrame({"user_id": ordered["user_id"][known].to_numpy(),
                              "code": codes[known].astype(np.int64).to_numpy()})
        return {user: group.tolist() for user, group in frame.groupby("user_id", sort=False)["code"]}

    def _internal_hit_rate(self, torch, net, inputs, targets, excluded, device) -> float:
        """HitRate@10 of the held-out last training product, full ranking."""
        net.eval()
        hits = 0
        table = net.item_embedding.weight[1:]                      # (n_items, hidden)
        with torch.no_grad():
            for start in range(0, len(inputs), 1024):
                batch = torch.as_tensor(np.asarray(inputs[start:start + 1024]), device=device)
                last = net.encode(batch)[:, -1, :]
                scores = last @ table.T                             # code c -> column c - 1
                for row, codes in enumerate(excluded[start:start + 1024]):
                    scores[row, [c - 1 for c in codes]] = -float("inf")
                target = torch.as_tensor(np.asarray(targets[start:start + 1024]) - 1, device=device)
                target_scores = scores.gather(1, target.unsqueeze(1))
                ranks = (scores > target_scores).sum(dim=1) + 1
                hits += int((ranks <= 10).sum())
        return hits / max(len(inputs), 1)

    # ---------------------------------------------------------------------- fit
    def fit(self, train_interactions, item_features=None):
        torch = _torch()
        for name in ("hidden", "n_blocks", "n_heads", "max_len", "batch_size",
                     "max_epochs", "patience", "n_negatives", "monitor_users"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.hidden % self.n_heads:
            raise ValueError("hidden must be divisible by n_heads")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        device = self._device(torch)

        counts = train_interactions.parent_asin.value_counts().sort_index()
        # Popularity order: codes 1..n, also used for the cold-user fallback.
        self.ids_ = counts.sort_values(ascending=False, kind="stable").index
        self.code_ = {item: code for code, item in enumerate(self.ids_, start=1)}
        n_items = len(self.ids_)

        sequences = self._sequences(train_interactions)
        inputs, positives, monitor = [], [], []
        for user, codes in sequences.items():
            core = codes[:-1]                 # last training product held out (internal)
            if len(core) >= 2:
                inputs.append(left_pad(core[:-1], self.max_len))
                positives.append(left_pad(core[1:], self.max_len))
            if len(core) >= 1:
                monitor.append((left_pad(core, self.max_len), codes[-1], sorted(set(core))))
        if not inputs:
            raise ValueError("Not enough training history to fit SASRec")
        inputs = torch.as_tensor(np.asarray(inputs), dtype=torch.long)
        positives = torch.as_tensor(np.asarray(positives), dtype=torch.long)
        if len(monitor) > self.monitor_users:
            chosen = rng.choice(len(monitor), size=self.monitor_users, replace=False)
            monitor = [monitor[i] for i in sorted(chosen)]
        monitor_inputs = [m[0] for m in monitor]
        monitor_targets = [m[1] for m in monitor]
        monitor_excluded = [m[2] for m in monitor]

        net = _network(torch, n_items, self.max_len, self.hidden, self.n_blocks,
                       self.n_heads, self.dropout).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, betas=(0.9, 0.98))
        loss_function = torch.nn.BCEWithLogitsLoss(reduction="none")

        best_hit, best_state, bad_epochs = -1.0, None, 0
        self.history_ = []
        started = time.time()
        print(f"SASRec on {device}: {len(inputs):,} training sequences, {n_items:,} products, "
              f"{len(monitor):,} users for internal early stopping")
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            epoch_start = time.time()
            order = torch.randperm(len(inputs))
            total, steps = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                index = order[start:start + self.batch_size]
                seq = inputs[index].to(device)
                pos = positives[index].to(device)
                neg = torch.randint(1, n_items + 1, (*pos.shape, self.n_negatives), device=device)
                states = net.encode(seq)                                        # (B, L, H)
                pos_logits = (states * net.item_embedding(pos)).sum(-1)         # (B, L)
                neg_logits = (states.unsqueeze(2) * net.item_embedding(neg)).sum(-1)  # (B, L, N)
                valid = (pos > 0).to(states.dtype)
                loss = (loss_function(pos_logits, torch.ones_like(pos_logits)) * valid).sum()
                loss = loss + (loss_function(neg_logits, torch.zeros_like(neg_logits))
                               * valid.unsqueeze(-1)).sum() / self.n_negatives
                loss = loss / valid.sum().clamp(min=1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss)
                steps += 1
            hit = self._internal_hit_rate(torch, net, monitor_inputs, monitor_targets,
                                          monitor_excluded, device)
            seconds = time.time() - epoch_start
            self.history_.append({"epoch": epoch, "loss": total / steps,
                                  "internal_hit_rate@10": hit, "seconds": round(seconds, 1)})
            print(f"  epoch {epoch:>3}: loss {total / steps:.4f} | internal HitRate@10 {hit:.4%} "
                  f"| {seconds:.0f} s")
            if hit > best_hit:
                best_hit, best_state, bad_epochs = hit, copy.deepcopy(net.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    print(f"  early stop: no improvement for {self.patience} epochs")
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net_, self.torch_, self.device_ = net, torch, device
        self.best_internal_hit_rate_ = best_hit
        self.train_seconds_ = round(time.time() - started, 1)
        print(f"  kept epoch {self.best_epoch_} (internal HitRate@10 {best_hit:.4%}), "
              f"training {self.train_seconds_:.0f} s")
        return self

    # ---------------------------------------------------------------- recommend
    def recommend(self, user_ids, candidate_items, seen_interactions, k=10):
        torch, net, device = self.torch_, self.net_, self.device_
        users = pd.Index(user_ids).unique()
        candidates = self.ids_[self.ids_.isin(candidate_items)]
        candidate_codes = torch.as_tensor([self.code_[c] for c in candidates], device=device)
        column = {self.code_[c]: i for i, c in enumerate(candidates)}
        histories = self._sequences(seen_interactions)
        seen = seen_interactions.groupby("user_id")["parent_asin"].agg(set).to_dict()
        # Candidates are in popularity order: this score reproduces the popularity ranking.
        popularity_scores = -torch.arange(len(candidates), dtype=torch.float32, device=device)

        out_users, items, ranks, scores = [], [], [], []
        with torch.no_grad():
            table = net.item_embedding(candidate_codes)                      # (C, H)
            for start in range(0, len(users), 512):
                batch = users[start:start + 512]
                sequences = [left_pad(histories.get(u, []), self.max_len) for u in batch]
                states = net.encode(torch.as_tensor(np.asarray(sequences), device=device))[:, -1, :]
                values = states @ table.T                                     # (B, C)
                for row, user in enumerate(batch):
                    if not histories.get(user):
                        values[row] = popularity_scores
                    blocked = [column[self.code_[i]] for i in seen.get(user, ())
                               if i in self.code_ and self.code_[i] in column]
                    if blocked:
                        values[row, blocked] = -float("inf")
                top_values, top_index = torch.topk(values, min(k, len(candidates)), dim=1)
                top_values, top_index = top_values.cpu().numpy(), top_index.cpu().numpy()
                for row, user in enumerate(batch):
                    size = 0
                    for value, index in zip(top_values[row], top_index[row]):
                        if value == -np.inf:
                            break
                        size += 1
                        out_users.append(user)
                        items.append(candidates[index])
                        ranks.append(size)
                        scores.append(float(value))
        return _recommendation_frame(out_users, items, ranks, scores)
