"""Supplied training code, plotting, and notebook controls for Homework 7.

The notebook supplies the data and student-editable run-summary function.
"""

import ast
from html import escape
from numbers import Integral

import ipywidgets as widgets
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import display
from plotly.colors import qualitative
from plotly.subplots import make_subplots
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def parse_architecture(value):
    """Return positive layer sizes from inputs such as 32 or '32, 16'."""
    message = "Use positive whole-number layer sizes, such as 32 or 32,16."
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (SyntaxError, ValueError):
            raise ValueError(message) from None
    if isinstance(value, Integral) and not isinstance(value, bool):
        value = (value,)
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(message)
    if any(
        isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
        for size in value
    ):
        raise ValueError(message)
    return tuple(int(size) for size in value)


def train_network(
    X_train, y_train, X_valid, y_valid, X_plot, *,
    learning_rate=0.1, hidden_layer_sizes=(32,), epochs=2000,
    batch_size=None, random_state=210, record_every=20, scale_x=True,
):
    """Train on original input coordinates, optionally standardizing them first."""
    hidden_layer_sizes = parse_architecture(hidden_layer_sizes)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('The learning rate must be finite and positive.')
    if epochs < 1 or record_every < 1:
        raise ValueError('epochs and record_every must be positive integers.')
    if batch_size is None:
        batch_size = len(X_train)
    if batch_size < 1 or batch_size > len(X_train):
        raise ValueError('batch_size must be between 1 and the training-set size.')
    if not isinstance(scale_x, (bool, np.bool_)):
        raise ValueError('scale_x must be True or False.')

    if scale_x:
        # Fit on training data only; use the same transformation for predictions.
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_valid = scaler.transform(X_valid)
        X_plot = scaler.transform(X_plot)

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation='relu',
        solver='sgd',
        learning_rate='constant',
        learning_rate_init=learning_rate,
        batch_size=batch_size,
        alpha=0,
        momentum=0,
        nesterovs_momentum=False,
        early_stopping=False,
        random_state=random_state,
    )

    rows = []
    checkpoint_epochs = []
    predictions = []
    status = 'Completed epoch budget.'
    last_curve = None

    for epoch in range(1, epochs + 1):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                model.partial_fit(X_train, y_train)
                # These are MSE values, rather than sklearn's internal loss_.
                train_mse = float(((model.predict(X_train) - y_train)**2).mean())
                valid_mse = float(((model.predict(X_valid) - y_valid)**2).mean())
                curve = model.predict(X_plot)
        except FloatingPointError:
            status = f'Stopped at epoch {epoch}: numerical failure.'
            break

        if (
            not np.isfinite(train_mse + valid_mse)
            or not np.isfinite(curve).all()
            or max(train_mse, valid_mse) > 1e6
        ):
            status = f'Stopped at epoch {epoch}: loss became too large.'
            break

        rows.append((epoch, train_mse, valid_mse))
        last_curve = curve.copy()
        if epoch == 1 or epoch % record_every == 0 or epoch == epochs:
            checkpoint_epochs.append(epoch)
            predictions.append(last_curve)

    history = pd.DataFrame(rows, columns=['epoch', 'train_mse', 'valid_mse'])
    # Preserve the last successful epoch if training stopped between checkpoints.
    if len(history) and checkpoint_epochs[-1] != int(history.iloc[-1]['epoch']):
        checkpoint_epochs.append(int(history.iloc[-1]['epoch']))
        predictions.append(last_curve)

    return {
        'history': history,
        'checkpoint_epochs': np.array(checkpoint_epochs, dtype=int),
        'predictions': np.array(predictions).reshape(-1, len(X_plot)),
        'settings': {
            'learning_rate': learning_rate,
            'hidden_layer_sizes': hidden_layer_sizes,
            'batch_size': batch_size,
            'epoch_budget': epochs,
            'random_state': random_state,
            'scale_x': bool(scale_x),
        },
        'status': status,
    }


def _values(array):
    """Use plain lists for reliable Plotly updates across notebook frontends."""
    return np.asarray(array).ravel().tolist()


def _add_data_traces(figure, data, **subplot):
    figure.add_scatter(
        x=_values(data["x_train"]), y=_values(data["y_train"]),
        mode="markers", name="Training data",
        marker=dict(color="#2563eb", opacity=0.45, size=5), **subplot,
    )
    figure.add_scatter(
        x=_values(data["x_valid"]), y=_values(data["y_valid"]),
        mode="markers", name="Validation data",
        marker=dict(color="#f97316", opacity=0.65, size=5, symbol="diamond"),
        **subplot,
    )
    figure.add_scatter(
        x=_values(data["x_plot"]), y=_values(data["y_true"]),
        mode="lines", name="sin(x)",
        line=dict(color="black", dash="dash"), **subplot,
    )


def plot_data(data):
    """Plot the fixed training data, validation data, and true function."""
    figure = go.Figure()
    _add_data_traces(figure, data)
    figure.update_layout(
        template="plotly_white", height=350,
        xaxis_title="x", yaxis_title="y",
        margin=dict(l=45, r=20, t=25, b=45),
    )
    return figure


def plot_runs(runs):
    """Compare recorded runs, using one color per run and dashed validation."""
    figure = go.Figure()
    for number, run in enumerate(runs, start=1):
        settings = run["settings"]
        color = qualitative.Plotly[(number - 1) % len(qualitative.Plotly)]
        architecture = parse_architecture(settings["hidden_layer_sizes"])
        coordinates = "scaled x" if settings.get("scale_x", True) else "original x"
        label = (
            f"Run {number}: rate={settings['learning_rate']}, "
            f"layers={architecture}, batch={settings['batch_size']}, "
            f"seed={settings['random_state']}, {coordinates}"
        )
        history = run["history"]
        for column, suffix, dash in [
            ("train_mse", "training", "solid"),
            ("valid_mse", "validation", "dash"),
        ]:
            figure.add_scatter(
                x=_values(history["epoch"]), y=_values(history[column]),
                mode="lines", name=f"{label} ({suffix})",
                legendgroup=str(number), line=dict(color=color, dash=dash),
            )
    figure.update_layout(
        template="plotly_white", height=450,
        xaxis_title="Epoch", yaxis_title="MSE", yaxis_type="log",
    )
    return figure


def make_dashboard(
    train_network, data, initial_run, *, summarize_run, target_mse=0.12,
):
    """Build controls and replay saved predictions; return the UI and its state."""
    settings = initial_run["settings"]
    style = {"description_width": "initial"}
    learning_rate = widgets.FloatText(
        value=settings["learning_rate"], description="Learning rate:", style=style,
        layout=widgets.Layout(width="300px"),
    )
    architecture = widgets.Text(
        value=", ".join(map(str, parse_architecture(settings["hidden_layer_sizes"]))),
        description="Hidden layers:", placeholder="32 or 32,16", style=style,
        layout=widgets.Layout(width="300px"),
    )
    epochs = widgets.IntText(
        value=settings["epoch_budget"], description="Max epochs:", style=style,
        layout=widgets.Layout(width="300px"),
    )
    n_train = len(data["X_train"])
    initial_batch = settings["batch_size"]
    batch_size = widgets.Text(
        value="full" if initial_batch in (None, n_train) else str(initial_batch),
        description="Batch size:", placeholder="full or a positive integer",
        style=style, layout=widgets.Layout(width="300px"),
    )
    random_state = widgets.IntText(
        value=settings["random_state"], description="Random seed:", style=style,
        layout=widgets.Layout(width="300px"),
    )
    scale_x = widgets.Checkbox(
        value=settings.get("scale_x", True), description="Scale x coordinates",
        indent=False, layout=widgets.Layout(width="230px"),
    )
    train_button = widgets.Button(description="Train", button_style="primary")
    epoch_slider = widgets.SelectionSlider(
        options=[1], value=1, description="Epoch:",
        continuous_update=False,
        layout=widgets.Layout(width="100%", max_width="650px"),
    )
    status = widgets.HTML()
    summary = widgets.Output()
    figure = go.FigureWidget(make_subplots(
        rows=1, cols=2,
        subplot_titles=["Fitted function", "Mean Squared Error"],
        horizontal_spacing=0.12,
    ))
    _add_data_traces(figure, data, row=1, col=1)
    figure.add_scatter(
        x=[], y=[], mode="lines", name="Network prediction",
        line=dict(color="#7c3aed", width=3), row=1, col=1,
    )
    for name, color in [("Training MSE", "#2563eb"), ("Validation MSE", "#f97316")]:
        figure.add_scatter(
            x=[], y=[], mode="lines", name=name,
            line=dict(color=color), row=1, col=2,
        )
    for name, color in [("Selected training", "#2563eb"), ("Selected validation", "#f97316")]:
        figure.add_scatter(
            x=[], y=[], mode="markers", name=name, showlegend=False,
            marker=dict(color=color, size=10), row=1, col=2,
        )
    plot_x = _values(data["x_plot"])
    figure.update_xaxes(
        title_text="x", range=[min(plot_x), max(plot_x)], row=1, col=1,
    )
    figure.update_yaxes(title_text="y", row=1, col=1)
    figure.update_xaxes(title_text="Epoch", row=1, col=2)
    figure.update_yaxes(title_text="MSE (log scale)", type="log", row=1, col=2)
    figure.update_layout(
        template="plotly_white", height=440,
        margin=dict(l=50, r=25, t=55, b=90),
        legend=dict(orientation="h", y=-0.22),
    )

    controls = {
        "learning_rate": learning_rate,
        "hidden_layer_sizes": architecture,
        "epochs": epochs,
        "batch_size": batch_size,
        "random_state": random_state,
        "scale_x": scale_x,
        "train": train_button,
        "epoch": epoch_slider,
    }
    state = {
        "run": initial_run, "runs": [], "controls": controls,
        "figure": figure, "target_mse": target_mse, "updating": False,
    }

    def show_epoch(change=None):
        if state["updating"] or state["run"]["history"].empty:
            return
        run = state["run"]
        epoch = epoch_slider.value
        index = int(np.flatnonzero(run["checkpoint_epochs"] == epoch)[0])
        row = run["history"].loc[run["history"]["epoch"] == epoch].iloc[0]
        with figure.batch_update():
            # Always send matching x and y arrays, including after retraining.
            figure.data[3].x = plot_x
            figure.data[3].y = _values(run["predictions"][index])
            figure.data[6].x = [epoch]
            figure.data[6].y = [float(row["train_mse"])]
            figure.data[7].x = [epoch]
            figure.data[7].y = [float(row["valid_mse"])]
            figure.layout.title = (
                f"Epoch {epoch}: training MSE = {row['train_mse']:.4f}"
            )

    def load_run(run):
        state["updating"] = True
        try:
            state["run"] = run
            state["runs"].append(run)
            history = run["history"]
            epoch_slider.options = _values(run["checkpoint_epochs"]) or [1]
            epoch_slider.value = epoch_slider.options[-1]
            epoch_slider.disabled = history.empty
        finally:
            state["updating"] = False
        with figure.batch_update():
            figure.data[4].x = _values(history["epoch"])
            figure.data[4].y = _values(history["train_mse"])
            figure.data[5].x = _values(history["epoch"])
            figure.data[5].y = _values(history["valid_mse"])
            if history.empty:
                for index in (3, 6, 7):
                    figure.data[index].x = []
                    figure.data[index].y = []
                figure.layout.title = run["status"]
            else:
                show_epoch()
        coordinates = "scaled x" if run["settings"].get("scale_x", True) else "original x"
        status.value = (
            f"<b>Run {len(state['runs'])} ({coordinates})</b>: {escape(run['status'])}"
        )
        with summary:
            summary.clear_output(wait=True)
            display(pd.DataFrame([summarize_run(run, target_mse)]))

    def read_settings():
        rate = learning_rate.value
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Learning rate must be a finite number greater than zero.")
        layers = parse_architecture(architecture.value)
        if epochs.value < 1:
            raise ValueError("Max epochs must be a positive integer.")
        batch_text = batch_size.value.strip()
        if batch_text.lower() == "full":
            batch = None
        else:
            try:
                batch = int(batch_text)
            except ValueError:
                raise ValueError("Batch size must be 'full' or a positive integer.") from None
            if not 1 <= batch <= n_train:
                raise ValueError(f"Batch size must be between 1 and {n_train}, or 'full'.")
        if not 0 <= random_state.value <= 2**32 - 1:
            raise ValueError("Random seed must be an integer from 0 through 4294967295.")
        return dict(
            learning_rate=rate, hidden_layer_sizes=layers,
            epochs=epochs.value, batch_size=batch, random_state=random_state.value,
            scale_x=scale_x.value,
        )

    def train_clicked(button):
        train_button.disabled = True
        try:
            try:
                kwargs = read_settings()
            except ValueError as error:
                status.value = f"<b>Check settings:</b> {escape(str(error))}"
                return
            status.value = "Training..."
            run = train_network(
                data["X_train"], data["y_train"],
                data["X_valid"], data["y_valid"], data["X_plot"], **kwargs,
            )
            load_run(run)
        except Exception:
            status.value = "<b>Training failed.</b> See the notebook traceback for details."
            raise
        finally:
            train_button.disabled = False

    epoch_slider.observe(show_epoch, names="value")
    train_button.on_click(train_clicked)
    load_run(initial_run)
    ui = widgets.VBox([
        widgets.HBox([learning_rate, architecture], layout=widgets.Layout(flex_flow="row wrap")),
        widgets.HBox([epochs, batch_size], layout=widgets.Layout(flex_flow="row wrap")),
        widgets.HBox([random_state, scale_x, train_button], layout=widgets.Layout(flex_flow="row wrap")),
        status, epoch_slider, figure, summary,
    ])
    return ui, state
