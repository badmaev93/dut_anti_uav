import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO


def run_demo(
    weights_path: Path = Path("weights/best.pt"),
    source_dir: Path = Path("demo_images"),
    output_dir: Path = Path("demo_results"),
    imgsz: int = 640,
    conf: float = 0.25,
    show: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in source_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    model = YOLO(str(weights_path))
    results = model.predict(
        source=[str(p) for p in image_paths],
        imgsz=imgsz,
        conf=conf,
        verbose=False,
    )

    cols = 3
    rows = (len(results) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.5 * rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for idx, (img_path, result) in enumerate(zip(image_paths, results)):
        plotted = result.plot(line_width=3)
        cv2.imwrite(str(output_dir / img_path.name), plotted)
        rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
        ax = axes_list[idx]
        ax.imshow(rgb)
        ax.set_title(f"{img_path.name} (UAV: {len(result.boxes)})", fontsize=11)
        ax.axis("off")

    for idx in range(len(results), len(axes_list)):
        axes_list[idx].axis("off")

    plt.tight_layout()
    fig.savefig(output_dir / "predictions_grid.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_demo(show="--no-show" not in sys.argv)
