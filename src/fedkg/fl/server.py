"""Flower ServerApp: runs the strategy and scores the global model on the held-out client each round."""

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from fedkg.config import get_device, set_seed
from fedkg.data.partition import ClientData, client_names, task_of
from fedkg.engine import predict
from fedkg.eval.metrics import compute_metrics
from fedkg.fl.strategies import build_strategy
from fedkg.models import build_model
from fedkg.privacy.dp import privacy_spent


def make_server_app(cfg: dict, heldout: ClientData, history: dict) -> ServerApp:
    """`history` is filled in place with per-round held-out metrics and the final weights."""
    app = ServerApp()
    task, device = task_of(cfg), get_device(cfg)
    num_clients = len(client_names(cfg)[0])

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        set_seed(cfg["seed"])
        model = build_model(cfg, heldout.n_features)
        strategy = build_strategy(cfg, num_clients)

        def heldout_eval(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            model.load_state_dict(arrays.to_torch_state_dict())
            m = compute_metrics(task, heldout.y_test, predict(model, heldout.X_test, task, device))
            history["rounds"].append({"round": server_round, **m})
            return MetricRecord(m)

        result = strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(model.state_dict()),
            num_rounds=cfg["fl"]["num_rounds"],
            train_config=ConfigRecord({"lr": cfg["train"]["lr"]}),
            evaluate_fn=heldout_eval,
        )
        history["final_state_dict"] = result.arrays.to_torch_state_dict()
        history["client_eval"] = {str(r): dict(m) for r, m in result.evaluate_metrics_clientapp.items()}
        history["privacy"] = privacy_spent(strategy)

    return app
