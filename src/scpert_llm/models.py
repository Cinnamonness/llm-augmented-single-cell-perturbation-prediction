from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    denom = np.sqrt(np.sum(y_true**2, axis=1) * np.sum(y_pred**2, axis=1)) + 1e-8
    cosine = float(np.mean(np.sum(y_true * y_pred, axis=1) / denom))
    return {"mse": mse, "mae": mae, "cosine_similarity": cosine}


@dataclass
class PCARidgeModel:
    n_components: int = 32
    alpha: float = 1.0
    pca: Any = None
    regressor: Any = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        sklearn_decomposition = __import__("sklearn.decomposition", fromlist=["PCA"])
        sklearn_linear = __import__("sklearn.linear_model", fromlist=["Ridge"])
        self.pca = sklearn_decomposition.PCA(n_components=min(self.n_components, y_train.shape[1]))
        y_latent = self.pca.fit_transform(y_train)
        self.regressor = sklearn_linear.Ridge(alpha=self.alpha)
        self.regressor.fit(x_train, y_latent)

    def predict(self, x: np.ndarray) -> np.ndarray:
        latent = self.regressor.predict(x)
        return self.pca.inverse_transform(latent)


class _TorchMLP:
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int]) -> None:
        import torch

        layers = []
        current = input_dim
        for hidden_dim in hidden_dims:
            layers.append(torch.nn.Linear(current, hidden_dim))
            layers.append(torch.nn.ReLU())
            current = hidden_dim
        layers.append(torch.nn.Linear(current, output_dim))
        self.model = torch.nn.Sequential(*layers)


def _train_regressor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: list[int],
    epochs: int,
    learning_rate: float,
    weight_decay: float,
) -> Any:
    import torch

    network = _TorchMLP(x_train.shape[1], y_train.shape[1], hidden_dims).model
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    x_train_tensor = torch.from_numpy(x_train).float()
    y_train_tensor = torch.from_numpy(y_train).float()
    x_val_tensor = torch.from_numpy(x_val).float()
    y_val_tensor = torch.from_numpy(y_val).float()

    best_state = None
    best_val = float("inf")
    for _ in range(epochs):
        network.train()
        optimizer.zero_grad()
        loss = loss_fn(network(x_train_tensor), y_train_tensor)
        loss.backward()
        optimizer.step()

        network.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(network(x_val_tensor), y_val_tensor).item())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}

    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    return network


@dataclass
class MLPDeltaModel:
    hidden_dims: list[int]
    epochs: int
    learning_rate: float
    weight_decay: float
    network: Any = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> None:
        self.network = _train_regressor(
            x_train,
            y_train,
            x_val,
            y_val,
            self.hidden_dims,
            self.epochs,
            self.learning_rate,
            self.weight_decay,
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.network(torch.from_numpy(x).float()).cpu().numpy()


@dataclass
class AutoencoderDeltaModel:
    encoder_hidden_dims: list[int]
    latent_dim: int
    epochs: int
    learning_rate: float
    weight_decay: float
    autoencoder: Any = None
    latent_regressor: Any = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> None:
        import torch

        encoder_layers = []
        current = y_train.shape[1]
        for hidden_dim in self.encoder_hidden_dims:
            encoder_layers.extend([torch.nn.Linear(current, hidden_dim), torch.nn.ReLU()])
            current = hidden_dim
        encoder_layers.append(torch.nn.Linear(current, self.latent_dim))

        decoder_layers = [torch.nn.Linear(self.latent_dim, current), torch.nn.ReLU()]
        reverse_hidden = list(reversed(self.encoder_hidden_dims[:-1]))
        current_decoder = current
        for hidden_dim in reverse_hidden:
            decoder_layers.extend([torch.nn.Linear(current_decoder, hidden_dim), torch.nn.ReLU()])
            current_decoder = hidden_dim
        decoder_layers.append(torch.nn.Linear(current_decoder, y_train.shape[1]))

        encoder = torch.nn.Sequential(*encoder_layers)
        decoder = torch.nn.Sequential(*decoder_layers)
        self.autoencoder = torch.nn.ModuleDict({"encoder": encoder, "decoder": decoder})

        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_fn = torch.nn.MSELoss()
        y_train_tensor = torch.from_numpy(y_train).float()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            latent = self.autoencoder["encoder"](y_train_tensor)
            reconstruction = self.autoencoder["decoder"](latent)
            loss = loss_fn(reconstruction, y_train_tensor)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            z_train = self.autoencoder["encoder"](torch.from_numpy(y_train).float()).cpu().numpy()
            z_val = self.autoencoder["encoder"](torch.from_numpy(y_val).float()).cpu().numpy()
        self.latent_regressor = _train_regressor(
            x_train,
            z_train,
            x_val,
            z_val,
            hidden_dims=[max(self.latent_dim * 2, 32)],
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            latent = self.latent_regressor(torch.from_numpy(x).float())
            reconstructed = self.autoencoder["decoder"](latent)
            return reconstructed.cpu().numpy()
