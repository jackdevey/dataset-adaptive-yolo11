import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from matplotlib.ticker import FuncFormatter, MaxNLocator

FIGSIZE = (3.2, 2.25)
FONT_LABEL = 10
FONT_TICK = 10

plt.rcParams.update(
    {
        "font.size": FONT_TICK,
        "axes.labelsize": FONT_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
    }
)

# Short names for long class labels
LABEL_MAP = {
    "pedestrian": "ped.",
    "awning-tricycle": "awn.-tri.",
    "Person_sitting": "Pers. sit.",
    "life_saving_appliances": "life-saving",
}


IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".dng", ".mpo"}


def load_dataset(dataset: Path, root_override: Path | None = None):
    """Return (class_names, [training-image sources]) from a YOLO data.yaml."""
    yaml_path = (
        dataset
        if dataset.is_file()
        else next(p for p in dataset.iterdir() if p.suffix in {".yaml", ".yml"})
    )
    cfg = yaml.safe_load(yaml_path.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]

    # Dataset root: --root, else data.yaml 'path' (relative to the yaml), else yaml dir
    if root_override is not None:
        root = root_override
    elif cfg.get("path"):
        root = Path(cfg["path"])
        if not root.is_absolute():
            root = (yaml_path.parent / root).resolve()
    else:
        root = yaml_path.parent

    train = cfg["train"]
    train = train if isinstance(train, list) else [train]
    sources = []
    for t in train:
        p = Path(t)
        if not p.is_absolute():
            p = (root / t).resolve()
            # Ultralytics fallback for Roboflow-style '../train/images'
            if not p.exists() and str(t).startswith("../"):
                p = (root / str(t)[3:]).resolve()
        sources.append(p)
    missing = [s for s in sources if not s.exists()]
    if missing:
        raise FileNotFoundError(
            f"Training source(s) not found: {missing}. Pass --root to set the dataset root."
        )
    return names, sources


def train_images(sources):
    """Yield training image paths from directories or .txt image lists."""
    for src in sources:
        if src.is_dir():
            yield from (p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
        else:  # .txt file listing image paths
            for line in src.read_text().splitlines():
                line = line.strip()
                if line:
                    p = Path(line)
                    yield p if p.is_absolute() else (src.parent / p).resolve()


def img2label(img: Path) -> Path:
    """Map an image path to its label path using the Ultralytics convention."""
    s = img.as_posix()
    a, b = "/images/", "/labels/"
    i = s.rfind(a)
    if i == -1:
        raise ValueError(f"No '/images/' segment in image path: {img}")
    return Path(s[:i] + b + s[i + len(a) :]).with_suffix(".txt")


def collect_areas(sources, n_classes: int):
    """Return {class_id: [area_percent, ...]} from the training-split labels only."""
    areas = defaultdict(list)
    for img in train_images(sources):
        f = img2label(img)
        if not f.exists():  # image with no objects
            continue
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if 0 <= cid < n_classes:
                areas[cid].append(float(parts[3]) * float(parts[4]) * 100)
    return areas


def compact_count(value, _pos):
    """Format annotation counts compactly (e.g. 1500 -> 1.5k, 20000 -> 20k)."""
    if value >= 1000:
        k = value / 1000
        return f"{k:.0f}k" if k == int(k) else f"{k:.1f}k"
    return f"{value:.0f}"


def labels_overlap(fig, ax, gap_px=2):
    """True if any horizontal x tick labels touch their neighbours."""
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
    return any(a.x1 + gap_px > b.x0 for a, b in zip(boxes, boxes[1:]))


def plot(class_names, areas, out_stem: Path):
    ids = [i for i in range(len(class_names)) if areas[i]]
    labels = [LABEL_MAP.get(class_names[i], class_names[i]) for i in ids]
    data = [areas[i] for i in ids]
    counts = [len(a) for a in data]
    x = range(1, len(ids) + 1)

    # constrained layout fits the labels inside FIGSIZE
    fig, ax1 = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax2 = ax1.twinx()

    # Background bars: annotation counts (right-hand axis)
    ax2.bar(x, counts, width=0.72, alpha=0.10, zorder=1)
    ax2.set_ylim(0, max(counts) * 1.10)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax2.yaxis.set_major_formatter(FuncFormatter(compact_count))
    ax2.tick_params(axis="y", length=2.5, width=0.6, pad=2)
    ax2.set_ylabel("Number of annotations", labelpad=2)

    # Foreground boxplots: box area (% of image)
    line = dict(linewidth=0.8)
    bp = ax1.boxplot(
        data,
        positions=x,
        widths=0.42,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(linewidth=1.3),
        boxprops=line,
        whiskerprops=line,
        capprops=line,
        zorder=3,
    )
    for box in bp["boxes"]:
        box.set_facecolor("white")

    ax1.set_yscale("log")
    ax1.set_ylabel("Bounding-box area (%)", labelpad=2)
    ax1.set_xticks(list(x), labels)
    if labels_overlap(fig, ax1):  # only rotate when horizontal labels collide
        ax1.set_xticks(list(x), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax1.tick_params(length=2.5, width=0.6, pad=2)
    ax1.set_xlim(0.5, len(ids) + 0.5)
    ax1.grid(axis="y", alpha=0.15, linewidth=0.5)

    # Boxplots drawn above bars
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    ax1.spines[["top", "right"]].set_visible(False)
    ax2.spines[["top", "left", "bottom"]].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    for s in ("left", "bottom"):
        ax1.spines[s].set_linewidth(0.6)

    pdf = out_stem.parent / f"{out_stem.name}.pdf"
    png = out_stem.parent / f"{out_stem.name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    plt.close(fig)
    print(f"Saved {pdf}\nSaved {png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path, help="YOLO dataset dir or data.yaml")
    p.add_argument("outdir", type=Path, help="Output directory (created if missing)")
    p.add_argument("--name", required=True, help="Output file stem, e.g. visdrone")
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Dataset root, if data.yaml 'path' does not resolve (e.g. Ultralytics datasets_dir)",
    )
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    names, sources = load_dataset(args.dataset, args.root)
    areas = collect_areas(sources, len(names))
    print(f"Training annotations counted: {sum(len(a) for a in areas.values()):,}")
    plot(names, areas, args.outdir / args.name)


if __name__ == "__main__":
    main()
