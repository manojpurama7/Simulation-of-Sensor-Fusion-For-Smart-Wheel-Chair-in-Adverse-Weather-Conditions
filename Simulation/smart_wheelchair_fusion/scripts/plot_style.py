"""Shared look of all figures (matplotlib).

Colours follow the entity, never the rank: a mode keeps its colour in every
figure.  The four mode colours were checked for colour-vision-deficiency
separation and contrast on a white page; markers differ as well, so the
series can be told apart without colour.  The yellow of the fifth mode has
low contrast on white, which is why every line also carries a value label and
every figure has a table next to it.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1B2430"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

MODE_STYLE = {
    # mode: (label, colour, marker)
    "lidar_only": ("LiDAR only", "#00899C", "o"),
    "lidar_adaptive": ("LiDAR only, weather-adaptive", "#eda100", "v"),
    "radar_only": ("Radar only", "#C2570C", "s"),
    "fused_naive": ("Fusion, equal weights", "#6250d6", "^"),
    "fused_adaptive": ("Fusion, weather-adaptive", "#B23A48", "D"),
}
MODE_ORDER = ["lidar_only", "lidar_adaptive", "radar_only", "fused_naive", "fused_adaptive"]

# Variants of the proposed method (sensitivity checks), drawn in grey with their own dash and marker
VARIANT_STYLE = {
    # map: (label, line style, marker)
    "fused_adaptive@fog_estimated": ("Fog density estimated by the chair", "--", "o"),
    "fused_adaptive@alpha_x0.5": ("Assumed fog density x 0.5", ":", "s"),
    "fused_adaptive@alpha_x2": ("Assumed fog density x 2", "-.", "^"),
    "fused_adaptive@radar_pessimistic": ("Pessimistic radar", (0, (5, 1)), "v"),
}
VARIANT_ORDER = list(VARIANT_STYLE)


def label_of(mode: str) -> str:
    """Readable name of a map: 'Fusion, weather-adaptive' or 'Fusion, weather-adaptive: pessimistic radar'."""
    if mode in MODE_STYLE:
        return MODE_STYLE[mode][0]
    if mode in VARIANT_STYLE:
        return f"{MODE_STYLE['fused_adaptive'][0]}: {VARIANT_STYLE[mode][0].lower()}"
    base, _, variant = mode.partition("@")
    return f"{MODE_STYLE[base][0]} ({variant})" if base in MODE_STYLE and variant else mode

# one hue, light to dark, for the ordered fog levels 0..4
FOG_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
FOG_ALPHA = [0.0, 0.03, 0.06, 0.10, 0.20]
FOG_LABELS = ["0\nclear", "1\n100 m", "2\n50 m", "3\n30 m", "4\n15 m"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.0,
        "lines.markersize": 7.5,
        "lines.markeredgecolor": SURFACE,
        "lines.markeredgewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def fog_axis(ax, label: bool = True) -> None:
    """Categorical x axis: fog level with its visibility underneath."""
    ax.set_xticks(range(5))
    ax.set_xticklabels(FOG_LABELS)
    ax.set_xlim(-0.3, 4.3)
    ax.grid(axis="x", visible=False)
    if label:
        ax.set_xlabel("Fog level and visibility (meteorological optical range)")
