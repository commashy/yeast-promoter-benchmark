import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualDilatedConvBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm1d(channels)
        self.act1 = nn.GELU()
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding="same",
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.BatchNorm1d(channels)
        self.act2 = nn.GELU()
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding="same",
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(self.act1(self.norm1(x)))
        x = self.dropout(x)
        x = self.conv2(self.act2(self.norm2(x)))
        return x + residual


class _PaperConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=8, padding="same"),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PaperCNNRegressor(nn.Module):
    def __init__(
        self,
        seq_len: int,
        channels: int = 128,
        hidden_dim: int = 128,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(4, channels, kernel_size=8, padding="same"),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            _PaperConvBlock(channels),
            _PaperConvBlock(channels),
            _PaperConvBlock(channels),
            _PaperConvBlock(channels),
            _PaperConvBlock(channels),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 4, seq_len)
            feature_dim = self.features(dummy).flatten(1).shape[1]

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_outputs),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(input_ids, num_classes=4).float().transpose(1, 2)
        x = self.features(x)
        return self.head(x)


class MultiScaleCNNRegressor(nn.Module):
    def __init__(
        self,
        seq_len: int,
        channels: int = 128,
        hidden_dim: int = 256,
        kernel_sizes: tuple[int, ...] = (5, 9, 15, 21),
        num_blocks: int = 4,
        dropout: float = 0.1,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        del seq_len

        self.stem_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(4, channels, kernel_size=kernel_size, padding="same"),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for kernel_size in kernel_sizes
            ]
        )
        self.stem_projection = nn.Sequential(
            nn.Conv1d(channels * len(kernel_sizes), channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.stem_dropout = nn.Dropout(dropout)
        self.feature_blocks = nn.Sequential(
            *[
                _ResidualDilatedConvBlock(
                    channels=channels,
                    kernel_size=5,
                    dilation=2 ** min(block_idx, 3),
                    dropout=dropout,
                )
                for block_idx in range(num_blocks)
            ]
        )
        self.pool_norm = nn.LayerNorm(channels * 2)
        self.head = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(input_ids, num_classes=4).float().transpose(1, 2)
        multi_scale_features = [branch(x) for branch in self.stem_branches]
        x = torch.cat(multi_scale_features, dim=1)
        x = self.stem_projection(x)
        x = self.stem_dropout(x)
        x = self.feature_blocks(x)
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        pooled = self.pool_norm(pooled)
        return self.head(pooled)


class MultiScaleTransformerRegressor(nn.Module):
    def __init__(
        self,
        seq_len: int,
        channels: int = 192,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        hidden_dim: int = 256,
        kernel_sizes: tuple[int, ...] = (5, 9, 15, 21),
        num_blocks: int = 3,
        transformer_pool_length: int = 64,
        dropout: float = 0.1,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        del seq_len

        self.stem_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(4, channels, kernel_size=kernel_size, padding="same"),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for kernel_size in kernel_sizes
            ]
        )
        self.stem_projection = nn.Sequential(
            nn.Conv1d(channels * len(kernel_sizes), channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.stem_dropout = nn.Dropout(dropout)
        self.feature_blocks = nn.Sequential(
            *[
                _ResidualDilatedConvBlock(
                    channels=channels,
                    kernel_size=5,
                    dilation=2 ** min(block_idx, 3),
                    dropout=dropout,
                )
                for block_idx in range(num_blocks)
            ]
        )
        self.token_projection = nn.Conv1d(channels, d_model, kernel_size=1)
        self.sequence_pool = nn.AdaptiveAvgPool1d(transformer_pool_length)
        self.position_embedding = nn.Embedding(transformer_pool_length, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_norm = nn.LayerNorm(d_model * 2)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(input_ids, num_classes=4).float().transpose(1, 2)
        multi_scale_features = [branch(x) for branch in self.stem_branches]
        x = torch.cat(multi_scale_features, dim=1)
        x = self.stem_projection(x)
        x = self.stem_dropout(x)
        x = self.feature_blocks(x)
        x = self.token_projection(x)
        x = self.sequence_pool(x).transpose(1, 2)

        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.position_embedding(positions)
        x = self.encoder(x)
        x = self.final_norm(x)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1)
        pooled = self.pool_norm(pooled)
        return self.head(pooled)


class MultiScaleResidualAttentionRegressor(nn.Module):
    def __init__(
        self,
        seq_len: int,
        channels: int = 192,
        d_model: int = 192,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        hidden_dim: int = 256,
        kernel_sizes: tuple[int, ...] = (5, 9, 15, 21),
        num_blocks: int = 5,
        transformer_pool_length: int = 128,
        dropout: float = 0.1,
        residual_delta_scale: float = 0.1,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        del seq_len

        self.stem_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(4, channels, kernel_size=kernel_size, padding="same"),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for kernel_size in kernel_sizes
            ]
        )
        self.stem_projection = nn.Sequential(
            nn.Conv1d(channels * len(kernel_sizes), channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.stem_dropout = nn.Dropout(dropout)
        self.feature_blocks = nn.Sequential(
            *[
                _ResidualDilatedConvBlock(
                    channels=channels,
                    kernel_size=5,
                    dilation=2 ** min(block_idx, 3),
                    dropout=dropout,
                )
                for block_idx in range(num_blocks)
            ]
        )

        self.cnn_pool_norm = nn.LayerNorm(channels * 2)
        self.cnn_head = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )

        self.token_projection = nn.Conv1d(channels, d_model, kernel_size=1)
        self.sequence_pool = nn.AdaptiveAvgPool1d(transformer_pool_length)
        self.position_embedding = nn.Embedding(transformer_pool_length, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.attention_pool_norm = nn.LayerNorm(d_model * 2)
        self.delta_head = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )
        self.delta_scale = nn.Parameter(torch.tensor(float(residual_delta_scale)))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(input_ids, num_classes=4).float().transpose(1, 2)
        multi_scale_features = [branch(x) for branch in self.stem_branches]
        x = torch.cat(multi_scale_features, dim=1)
        x = self.stem_projection(x)
        x = self.stem_dropout(x)
        features = self.feature_blocks(x)

        cnn_pooled = torch.cat([features.mean(dim=-1), features.amax(dim=-1)], dim=1)
        cnn_pooled = self.cnn_pool_norm(cnn_pooled)
        cnn_pred = self.cnn_head(cnn_pooled)

        tokens = self.token_projection(features)
        tokens = self.sequence_pool(tokens).transpose(1, 2)
        seq_len = tokens.shape[1]
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        tokens = tokens + self.position_embedding(positions)
        tokens = self.encoder(tokens)
        tokens = self.final_norm(tokens)
        attention_pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=1)
        attention_pooled = self.attention_pool_norm(attention_pooled)
        delta_pred = self.delta_head(attention_pooled)
        return cnn_pred + self.delta_scale * delta_pred


class SmallTransformerRegressor(nn.Module):
    def __init__(
        self,
        seq_len: int,
        vocab_size: int = 4,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_outputs),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.encoder(x)
        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        return self.head(pooled)


class EmbeddingMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        bottleneck_dim: int = 64,
        dropout: float = 0.1,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, num_outputs),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)


def build_sequence_model(model_name: str, seq_len: int, **kwargs) -> nn.Module:
    if model_name == "paper_cnn":
        return PaperCNNRegressor(seq_len=seq_len, **kwargs)
    if model_name == "multiscale_cnn":
        return MultiScaleCNNRegressor(seq_len=seq_len, **kwargs)
    if model_name == "multiscale_transformer":
        return MultiScaleTransformerRegressor(seq_len=seq_len, **kwargs)
    if model_name == "multiscale_residual_attention":
        return MultiScaleResidualAttentionRegressor(seq_len=seq_len, **kwargs)
    if model_name == "small_transformer":
        return SmallTransformerRegressor(seq_len=seq_len, **kwargs)
    raise ValueError(f"Unsupported sequence model: {model_name}")
