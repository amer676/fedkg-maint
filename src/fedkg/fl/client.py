"""Flower ClientApp: one simulated factory. It loads only its own data and trains locally."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedkg.config import get_device
from fedkg.data.partition import client_names, load_client, task_of
from fedkg.engine import predict, train
from fedkg.eval.metrics import compute_metrics
from fedkg.models import build_model


def make_client_app(cfg: dict) -> ClientApp:
    app = ClientApp()
    train_names, _ = client_names(cfg)
    task = task_of(cfg)

    def _setup(msg: Message, context: Context):
        torch.set_num_threads(1)  # several simulated clients share the CPU
        pid = int(context.node_config["partition-id"])
        data = load_client(cfg, train_names[pid])
        model = build_model(cfg, data.n_features)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
        return pid, data, model

    @app.train()
    def train_fn(msg: Message, context: Context) -> Message:
        pid, data, model = _setup(msg, context)
        config = msg.content["config"]
        server_round = int(config.get("server-round", 0))
        t = cfg["train"]
        loss = train(model, data.X_train, data.y_train, task, cfg["fl"]["local_epochs"], t["batch_size"], t["lr"],
                     get_device(cfg), seed=cfg["seed"] + 1000 * server_round + pid,
                     proximal_mu=float(config.get("proximal-mu", 0.0)))
        metrics = MetricRecord({"train_loss": loss, "num-examples": len(data.y_train), "unit-weight": 1})
        return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}), reply_to=msg)

    @app.evaluate()
    def evaluate_fn(msg: Message, context: Context) -> Message:
        """Score the global model on this client's own test split."""
        _, data, model = _setup(msg, context)
        m = compute_metrics(task, data.y_test, predict(model, data.X_test, task, get_device(cfg)))
        metrics = MetricRecord({**m, "num-examples": len(data.y_test), "unit-weight": 1})
        return Message(RecordDict({"metrics": metrics}), reply_to=msg)

    return app
