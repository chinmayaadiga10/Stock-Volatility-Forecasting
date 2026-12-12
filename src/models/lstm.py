"""LSTM model for 5-day forward stock volatility forecasting."""

from typing import Optional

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


class LSTMVolatilityModel(nn.Module):
    """Multi-layer LSTM regressor predicting strictly positive 5-day volatility.

    Accepts input sequences of shape ``(B, seq_len, input_size)`` (default
    ``(B, 30, 22)``) and outputs scalar predictions of shape ``(B,)``.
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
                "PyTorch is required to instantiate LSTMVolatilityModel. "
                "Run model training/testing in Google Colab."
            )
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.head_hidden_size = head_hidden_size

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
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
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        out = self.head(last_hidden).squeeze(-1)
        return out
