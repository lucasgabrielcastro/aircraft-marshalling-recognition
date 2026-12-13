# Avaliação no teste e comparação dos modelos (acurácia, F1 macro, matriz de confusão, erros)

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score


def predict(model, dataloader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            all_probs.append(model(x.to(device)).softmax(dim=1).cpu())
            all_labels.append(y)
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return probs, probs.argmax(axis=1), labels


def compute_metrics(labels, predictions):
    return {
        "acurácia": accuracy_score(labels, predictions),
        "F1 macro": f1_score(labels, predictions, average="macro"),
    }


def evaluate_models(models, dataloader, device):
    # models: {nome: modelo}
    results = {}
    for name, model in models.items():
        probs, predictions, labels = predict(model, dataloader, device)
        results[name] = {"probs": probs, "predictions": predictions, "labels": labels,
                         **compute_metrics(labels, predictions)}
    return results


def comparison_table(results, extra=None):
    # tabela em markdown; extra = {nome: {coluna: valor}} pra colunas a mais (ex: nº de parâmetros)
    extra = extra or {}
    extra_columns = sorted({column for values in extra.values() for column in values})
    columns = ["modelo", "acurácia", "F1 macro"] + extra_columns
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for name, r in results.items():
        row = [name, f"{r['acurácia']:.1%}", f"{r['F1 macro']:.3f}"]
        row += [f"{extra.get(name, {}).get(c, '')}" for c in extra_columns]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def plot_confusion_matrices(results, classes, normalize="true"):
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        ConfusionMatrixDisplay.from_predictions(r["labels"], r["predictions"], labels=range(len(classes)),
                                                display_labels=classes, normalize=normalize, cmap="Blues",
                                                values_format=".2f", ax=ax, colorbar=False)
        ax.set_title(f"{name}\nF1 macro {r['F1 macro']:.3f}")
        ax.set_xlabel("previsto")
        ax.set_ylabel("real")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()


def per_class_report(result, classes):
    return classification_report(result["labels"], result["predictions"], labels=range(len(classes)),
                                 target_names=classes, digits=3, zero_division=0)


def most_confused_pairs(result, classes, k=5):
    # pares (real, previsto) que mais aparecem nos erros
    labels, predictions = result["labels"], result["predictions"]
    wrong = labels != predictions
    pairs, counts = np.unique(np.stack([labels[wrong], predictions[wrong]], axis=1), axis=0, return_counts=True)
    order = counts.argsort()[::-1][:k]
    return [(classes[pairs[i][0]], classes[pairs[i][1]], int(counts[i])) for i in order]


def failure_cases(result, k=10):
    # erros em que o modelo estava mais confiante -> (índice, real, previsto, confiança)
    labels, predictions, probs = result["labels"], result["predictions"], result["probs"]
    wrong = np.flatnonzero(labels != predictions)
    confidence = probs[wrong, predictions[wrong]]
    order = confidence.argsort()[::-1][:k]
    return [(int(wrong[i]), int(labels[wrong[i]]), int(predictions[wrong[i]]), float(confidence[i])) for i in order]


def plot_trajectories(x, points, num_coords, title="", ax=None, names=None):
    # trajetória (x, y) de alguns pontos ao longo da janela; o ponto preto é o início
    x = np.asarray(x)
    ax = ax or plt.gca()
    for j, p in enumerate(points):
        xs, ys = x[:, p * num_coords], x[:, p * num_coords + 1]
        ax.plot(xs, ys, marker=".", markersize=3, label=names[j] if names else f"ponto {p}")
        ax.scatter(xs[0], ys[0], marker="o", color="black", s=15, zorder=3)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()   # no MediaPipe o y cresce pra baixo (o if é pra não desinverter com sharey)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax
