"""GRU model for 5-day forward stock volatility forecasting."""

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore

    class _ModuleStub:
        pass

    class _NNStub:
        Module = _ModuleStub

    nn = _NNStub()  # type: ignore


class GRUVolatilityModel(nn.Module):
    """Multi-layer GRU regressor predicting strictly positive 5-day volatility.

    Capacity-matched with ``LSTMVolatilityModel``: accepts ``(B, 30, 22)``
    and outputs scalar predictions of shape ``(B,)``.
    """

    def __init__(
        self,
        input_size: int = 22,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        head_hidden_size: int = 32,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required to instantiate GRUVolatilityModel. "
                "Run model training/testing in Google Colab."
            )
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.head_hidden_size = head_hidden_size

        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_size, 1),
            nn.Softplus(),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Compute forward pass returning strictly positive predictions of shape (B,)."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor (B, T, F), got shape {tuple(x.shape)}.")
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        out = self.head(last_hidden).squeeze(-1)
        return out
