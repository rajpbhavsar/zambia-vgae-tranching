"""Figure_layout_audit finds collisions as they appear in the PDF and ignores intended placements."""
import pytest

matplotlib = pytest.importorskip("matplotlib")   # plotting dependency of the figure scripts only
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from revision.scripts import figure_layout_audit as LA  # noqa: E402


def _kinds(F):
    return [f["kind"] for f in F]


def test_clean_figure_has_no_findings():
    fig, ax = plt.subplots(figsize=(3, 2)); ax.plot([0, 1], [0, 1]); ax.set_title("clean"); ax.grid(False)
    assert LA.audit(fig) == []
    plt.close(fig)


def test_overlapping_texts_found():
    fig, ax = plt.subplots(figsize=(3, 2)); ax.axis("off")
    ax.text(0.5, 0.5, "first label", ha="center"); ax.text(0.52, 0.5, "second label", ha="center")
    assert "text-text" in _kinds(LA.audit(fig))
    plt.close(fig)


def test_text_on_gridline_found_but_not_inside_bar():
    fig, ax = plt.subplots(figsize=(3, 2)); ax.set_xlim(0, 100); ax.set_ylim(-1, 2); ax.grid(True, axis="x"); ax.set_axisbelow(True)
    ax.barh(1, 90, height=0.8); ax.text(45, 1, "inside bar", ha="center", va="center", color="white")      # gridlines hidden under the bar
    ax.text(10, 0, "over gridlines", va="center")                                                        # crosses x = 20, 40 gridlines
    F = LA.audit(fig)
    assert any(f["kind"] == "text-artist" and f["text"] == "over gridlines" and "gridline" in f["hits"] for f in F)
    assert not any(f.get("text") == "inside bar" for f in F)
    plt.close(fig)


def test_legend_hidden_by_later_axes_found():
    """The Fig 8 case: a legend in one axes running under the background of an axes added after it."""
    fig = plt.figure(figsize=(3, 3)); lg_ax = fig.add_axes([0.1, 0.55, 0.8, 0.4]); lg_ax.axis("off")
    lg_ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", label=f"entry {i}\nsecond line") for i in range(4)], loc="upper left")
    other = fig.add_axes([0.1, 0.05, 0.8, 0.55]); other.plot([0, 1], [0, 1])
    F = LA.audit(fig)
    assert "legend-axes" in _kinds(F) or any("occluded" in k for f in F if f["kind"] == "text-artist" for k in f["hits"])
    plt.close(fig)
