"""Transformer Encoder model for 5-day forward stock volatility forecasting."""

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


class TransformerVolatilityModel(nn.Module):
    """Transformer Encoder regressor predicting strictly positive 5-day volatility.

    Projects 22-dimensional daily features to ``d_model=64``, adds learnable
    positional encodings for up to ``max_seq_len=30`` time steps, applies
    ``num_layers=2`` Transformer Encoder layers with GELU activation, normalizes
    the final time-step representation, and outputs scalar predictions ``(B,)``.
    """

    def __init__(
        self,
        input_size: int = 22,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        max_seq_len: int = 30,
        head_hidden_size: int = 32,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required to instantiate TransformerVolatilityModel. "
                "Run model training/testing in Google Colab."
            )
        super().__init__()
        self.input_size = input_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.max_seq_len = max_seq_len
        self.head_hidden_size = head_hidden_size

        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        nn.init.normal_(self.pos_encoding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, head_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_size, 1),
            nn.Softplus(),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Compute forward pass returning strictly positive predictions of shape (B,)."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor (B, T, F), got shape {tuple(x.shape)}.")
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}."
            )

        h = self.input_proj(x) + self.pos_encoding[:, :seq_len, :]
        h = self.transformer_encoder(h)
        last_hidden = self.norm(h[:, -1, :])
        out = self.head(last_hidden).squeeze(-1)
        return out
