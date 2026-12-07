"""The look of the plots in the notebooks and the docs: the website's font and colors."""

from pathlib import Path

FONTS = Path(__file__).parent / "fonts"  # IBM Plex Sans (SIL Open Font License, see OFL.txt there)

SEISMIC, ACOUSTIC = "#0047ff", "#e8590c"  # the two sensors
COLORS = [SEISMIC, ACOUSTIC, "#0d9488", "#8f4b25", "#9d5cc1", "#e880d1", "#514295"]  # classes; any two stay apart for color-blind readers
BLUES = ["#ffffff", "#d6e2ff", "#4f7df5", "#0a39cc"]  # shares, from 0 to 1
GRAY = "#8a8a93"  # lines that belong to neither sensor
INK, MUTED, RULE = "#0a0a0a", "#52525b", "#d4d4d8"  # titles, labels, axes


def use_plot_style():
    """Draw the plots that follow in the website's style.

    Figures 8 inches wide fit the website's text column, where their text is about as large as the page's.
    """
    import matplotlib as mpl
    from matplotlib import font_manager

    for font in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.family": ["IBM Plex Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": 600,
        "axes.titlelocation": "center",
        "axes.titlecolor": INK,
        "axes.labelsize": 10,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "axes.formatter.use_mathtext": False,
        "xtick.color": RULE,
        "ytick.color": RULE,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.minor.size": 0,
        "figure.titlesize": 11,
        "figure.titleweight": 600,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK,
        "lines.linewidth": 1.0,
    })
