import plotly.graph_objects as go
import torch
import typer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from mnist_mlops.model import MyAwesomeModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def visualize(model_checkpoint: str, figure_name: str = "embeddings.html") -> None:
    """Visualize model predictions."""
    model: torch.nn.Module = MyAwesomeModel().to(DEVICE)
    model.load_state_dict(torch.load(model_checkpoint))
    model.eval()
    model.fc = torch.nn.Identity()

    test_images = torch.load("data/processed/test_images.pt")
    test_target = torch.load("data/processed/test_target.pt")
    test_dataset = torch.utils.data.TensorDataset(test_images, test_target)

    embeddings, targets = [], []
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(test_dataset, batch_size=32):
            images, target = batch
            images = images.to(DEVICE)
            predictions = model(images)
            embeddings.append(predictions)
            targets.append(target)
        embeddings = torch.cat(embeddings).cpu().numpy()
        targets = torch.cat(targets).numpy()

    if embeddings.shape[1] > 500:  # Reduce dimensionality for large embeddings
        pca = PCA(n_components=100)
        embeddings = pca.fit_transform(embeddings)
    tsne = TSNE(n_components=2)
    embeddings = tsne.fit_transform(embeddings)

    fig = go.Figure()
    for i in range(10):
        mask = targets == i
        fig.add_trace(
            go.Scatter(x=embeddings[mask, 0], y=embeddings[mask, 1], mode="markers", name=str(i), marker=dict(size=8))
        )

    fig.update_layout(
        title="t-SNE Visualization of Model Embeddings",
        xaxis_title="t-SNE 1",
        yaxis_title="t-SNE 2",
        width=1000,
        height=1000,
    )
    fig.write_html(f"reports/figures/{figure_name}")


if __name__ == "__main__":
    typer.run(visualize)
