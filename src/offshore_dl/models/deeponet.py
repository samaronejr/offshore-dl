"""Time-Dependent DeepONet — neural operator for offshore monitoring tasks.

DeepONet decomposes operator learning into:
- **Branch network**: encodes the input function (sensor time series)
- **Trunk network**: encodes query/output locations (time positions or class indices)
- **Output**: bilinear combination of branch and trunk embeddings

Adapted for 3 tasks:
- Classification (3W): Branch encodes window → class logits via linear head
- Forecasting (Ganymede): Branch encodes window, trunk encodes horizon positions → predictions
- Anomaly (CDF): Branch encodes window, trunk encodes reconstruction positions → per-element values

Reference: Lu et al. (2021) "Learning nonlinear operators via DeepONet."
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from offshore_dl.models.base import BaseModel


def _build_mlp(
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: str = "gelu",
    dropout: float = 0.1,
) -> nn.Sequential:
    """Build an MLP with configurable hidden layers and activation."""
    act_fn = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]

    layers: list[nn.Module] = []
    prev_dim = input_dim
    for h_dim in hidden_dims:
        layers.extend([
            nn.Linear(prev_dim, h_dim),
            act_fn(),
            nn.Dropout(dropout),
        ])
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


class DeepONetModel(BaseModel):
    """Time-Dependent DeepONet for offshore monitoring tasks.

    The branch network processes the flattened sensor window into a
    rank-dimensional embedding. For forecasting and anomaly tasks,
    the trunk network processes query positions into a rank-dimensional
    embedding, and the output is their inner product. For classification,
    a linear head replaces the trunk.

    Args:
        task: ``"classification"``, ``"forecasting"``, or ``"anomaly"``.
        n_vars: Number of input variables (sensor columns).
        branch_hidden: Hidden layer sizes for branch MLP.
        trunk_hidden: Hidden layer sizes for trunk MLP.
        rank: Embedding dimension for branch/trunk inner product.
        activation: Activation function name.
        dropout: Dropout rate.
        n_classes: Number of output classes (classification only).
        horizon: Forecast horizon length (forecasting only).
        window_size: Input window size (anomaly/reconstruction only).
        lr: Learning rate for AdamW.
        weight_decay: Weight decay for AdamW.
    """

    def __init__(
        self,
        task: str,
        n_vars: int,
        branch_hidden: list[int] | None = None,
        trunk_hidden: list[int] | None = None,
        rank: int = 64,
        activation: str = "gelu",
        dropout: float = 0.1,
        n_classes: int = 10,
        horizon: int = 30,
        window_size: int = 48,
        lr: float = 0.0005,
        weight_decay: float = 0.0001,
    ) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.rank = rank
        self.n_classes = n_classes
        self.horizon = horizon
        self.window_size = window_size
        self.lr = lr
        self.weight_decay = weight_decay

        branch_hidden = branch_hidden or [128, 128]
        trunk_hidden = trunk_hidden or [128, 128]

        # ── Branch network ──
        # Input: flattened sensor window (window_size * n_vars)
        branch_input_dim = window_size * n_vars
        self.branch = _build_mlp(
            branch_input_dim, branch_hidden, rank,
            activation=activation, dropout=dropout,
        )

        # ── Task-specific output ──
        if task == "classification":
            # Direct linear head from branch embedding to class logits
            self.head = nn.Linear(rank, n_classes)
            # Trunk not used for classification
            self.trunk = None
            self._n_queries = n_classes
        elif task == "forecasting":
            # Trunk encodes horizon query positions
            # Query input: normalized time position (1D)
            self.trunk = _build_mlp(
                1, trunk_hidden, rank,
                activation=activation, dropout=dropout,
            )
            # Bias term for each query position
            self.output_bias = nn.Parameter(torch.zeros(horizon))
            self._n_queries = horizon
            self.head = None
        elif task == "anomaly":
            # Trunk encodes (timestep, variable) reconstruction positions
            # Query input: 2D position (normalized_t, normalized_v)
            self.trunk = _build_mlp(
                2, trunk_hidden, rank,
                activation=activation, dropout=dropout,
            )
            self.output_bias = nn.Parameter(torch.zeros(window_size * n_vars))
            self._n_queries = window_size * n_vars
            self.head = None
        else:
            msg = f"Unknown task: {task!r}"
            raise ValueError(msg)

    def _get_query_positions(self, device: torch.device) -> torch.Tensor:
        """Build normalized query position tensor.

        Returns:
            For forecasting: ``(horizon, 1)`` normalized time positions.
            For anomaly: ``(window*n_vars, 2)`` (time, variable) positions.
        """
        if self.task == "forecasting":
            # Normalized positions in [0, 1]
            positions = torch.linspace(0, 1, self.horizon, device=device).unsqueeze(-1)
            return positions
        elif self.task == "anomaly":
            t_pos = torch.linspace(0, 1, self.window_size, device=device)
            v_pos = torch.linspace(0, 1, self.n_vars, device=device)
            # Create grid: (window*n_vars, 2)
            grid_t, grid_v = torch.meshgrid(t_pos, v_pos, indexing="ij")
            positions = torch.stack([grid_t.flatten(), grid_v.flatten()], dim=-1)
            return positions
        msg = "Query positions only for forecasting/anomaly tasks"
        raise RuntimeError(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through branch/trunk + inner product.

        Args:
            x: Input tensor ``(batch, window, n_vars)``.

        Returns:
            - classification: ``(batch, n_classes)`` logits
            - forecasting: ``(batch, horizon)`` predictions
            - anomaly: ``(batch, window, n_vars)`` reconstruction
        """
        batch_size = x.shape[0]

        # Flatten input for branch network
        x_flat = x.reshape(batch_size, -1)  # (batch, window*n_vars)
        branch_emb = self.branch(x_flat)  # (batch, rank)

        if self.task == "classification":
            return self.head(branch_emb)  # (batch, n_classes)

        # Get trunk embeddings for query positions
        query_pos = self._get_query_positions(x.device)  # (n_queries, input_dim)
        trunk_emb = self.trunk(query_pos)  # (n_queries, rank)

        # Inner product: (batch, rank) @ (rank, n_queries) → (batch, n_queries)
        output = torch.matmul(branch_emb, trunk_emb.T) + self.output_bias

        if self.task == "anomaly":
            # Reshape to (batch, window, n_vars)
            output = output.view(batch_size, self.window_size, self.n_vars)

        return output

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        """Create AdamW optimizer."""
        lr = self.lr
        wd = self.weight_decay

        if cfg is not None:
            if hasattr(cfg, "model") and hasattr(cfg.model, "training"):
                lr = getattr(cfg.model.training, "lr", lr)
                wd = getattr(cfg.model.training, "weight_decay", wd)
            elif hasattr(cfg, "training"):
                lr = getattr(cfg.training, "lr", lr)
                wd = getattr(cfg.training, "weight_decay", wd)

        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)
