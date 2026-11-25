"""Command line: `livernoduleclf app` (local viewer), `livernoduleclf predict` (one case) and `livernoduleclf models`."""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import webbrowser
from pathlib import Path

from . import dicom, liverseg, pipeline
from .app import limit_threads
from .bundle import MODELS_DIR, Bundle, available


def _bundle(name_or_dir: str, models_dir) -> Bundle:
    folder = Path(name_or_dir)
    return Bundle(folder if (folder / "manifest.json").is_file() else Path(models_dir) / name_or_dir)


def _pairs(items, option: str) -> dict:
    """SEQ=PATH arguments as a dictionary."""
    pairs = {}
    for item in items:
        sequence, separator, path = item.partition("=")
        if not separator or not path:
            raise SystemExit(f"{option} expects SEQUENCE=PATH, got: {item}")
        pairs[sequence] = Path(path)
    return pairs


def _volume(sequence: str, path: Path, out: Path) -> Path:
    """An image argument as a volume file: the file itself, or a DICOM series folder converted to
    `<out>/<sequence>.nii.gz` (liver masks are named after the image file, so the names must differ)."""
    if path.is_file():
        return path
    volumes = dicom.convert(dicom.scan(path), out / sequence)
    if len(volumes) != 1:
        raise SystemExit(f"{path} holds {len(volumes)} volumes; give a volume file or the folder of a single series")
    converted = Path(volumes[0].path).replace(out / f"{sequence}.nii.gz")
    (out / sequence).rmdir()
    return converted


def run_app(args) -> None:
    import uvicorn

    from .app.server import create_app

    app = create_app(args.models_dir, args.work_dir, device=args.device, threads=args.threads)
    port = args.port
    if not port:
        with socket.socket() as probe:              # let the system pick a free port
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/?token={app.state.token}"
    print(_compute_line(app.state.session.compute), flush=True)
    print(f"livernoduleclf app: {url}\nResearch use only. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def _compute_line(compute: dict) -> str:
    return f"Liver segmentation runs on: {compute['name']}" + (f"\n  {compute['advice']}" if compute["advice"] else "")


def run_check(args) -> None:
    """Print what is installed and what liver segmentation will run on; fails when something needed is missing."""
    import platform

    import dcm2niix
    import radiomics
    import torch

    from . import __version__

    print(f"livernoduleclf {__version__} | Python {platform.python_version()} on {platform.system()}")
    converter = any(Path(dcm2niix.bin + ending).is_file() for ending in ("", ".exe"))     # the program is dcm2niix.exe on Windows
    print(f"PyRadiomics {radiomics.__version__} | PyTorch {torch.__version__} | dcm2niix {'found' if converter else 'MISSING'}")
    models = available(args.models_dir)
    print(f"Models: {len(models)} in {args.models_dir}")
    print(_compute_line(liverseg.compute()))
    if not models or not converter:
        raise SystemExit("The installation is incomplete.")
    print("The installation is complete.")


def run_predict(args) -> None:
    limit_threads(args.threads)
    model = _bundle(args.bundle, args.models_dir)
    values = json.loads(Path(args.clinical).read_text())
    out = Path(args.out)
    processing = None
    if model.sequences:
        if not (args.source and args.mask):
            raise SystemExit("this model uses images: give --image for each sequence, --source and --mask")
        images = {sequence: _volume(sequence, path, out / "volumes")
                  for sequence, path in _pairs(args.image, "--image").items()}
        case = pipeline.Case(out, images, args.source, Path(args.mask))

        def progress(fraction: float, message: str) -> None:
            print(f"[{fraction:4.0%}] {message}", file=sys.stderr)

        try:
            processing = pipeline.process(case, model, args.device, liver_masks=_pairs(args.liver, "--liver") or None,
                                          progress=progress)
        except ValueError as error:                 # e.g. an image is missing for a required sequence
            raise SystemExit(str(error)) from None
    prediction = pipeline.predict(model, values, (processing or {}).get("features"))
    pipeline.save(out, model, values, prediction, processing)
    print(f"Probability of malignancy: {prediction.probability:.1%}")
    print(f"Risk group: {model.risk_group(prediction.probability)}")
    print(f"Results written to {out.resolve()}")
    print("Research use only. Not for clinical decisions.")


def run_models(args) -> None:
    names = available(args.models_dir)
    if not names:
        print(f"No model bundles in {args.models_dir}")
    for name in names:
        model = _bundle(name, args.models_dir)
        provisional = " [provisional]" if "provisional" in str(model.manifest.get("status", "")).lower() else ""
        print(f"{name}{provisional}\n  {model.label}{f' ({model.classifier})' if model.classifier else ''}\n"
              f"  sequences: {', '.join(model.sequences) or 'none (no images needed)'}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="livernoduleclf", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command):
        command.add_argument("--models-dir", default=MODELS_DIR, help="folder of model bundles (default: %(default)s)")
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="for liver segmentation")
        command.add_argument("--threads", type=int, help="CPU threads for image processing (default: at most 4)")

    app = commands.add_parser("app", help="start the local viewer and segmentation app in the browser")
    app.add_argument("--port", type=int, default=0, help="default: a free port")
    app.add_argument("--work-dir", default=Path.home() / "livernoduleclf_cases", help="where cases are kept (default: %(default)s)")
    app.add_argument("--no-browser", action="store_true", help="only print the address")
    common(app)
    app.set_defaults(run=run_app)

    predict = commands.add_parser("predict", help="predict one case from files")
    predict.add_argument("--bundle", required=True, metavar="NAME_OR_DIR")
    predict.add_argument("--clinical", required=True, metavar="values.json", help="clinical and semantic inputs by variable name")
    predict.add_argument("--image", action="append", default=[], metavar="SEQ=PATH", help="volume file or DICOM series folder")
    predict.add_argument("--source", metavar="SEQ", help="sequence the lesion mask was drawn on")
    predict.add_argument("--mask", metavar="PATH", help="lesion mask on the grid of the source image")
    predict.add_argument("--liver", action="append", default=[], metavar="SEQ=PATH", help="precomputed liver mask")
    predict.add_argument("--out", default="livernoduleclf_result", metavar="DIR", help="default: %(default)s")
    common(predict)
    predict.set_defaults(run=run_predict)

    models = commands.add_parser("models", help="list the model bundles")
    models.add_argument("--models-dir", default=MODELS_DIR)
    models.set_defaults(run=run_models)

    check = commands.add_parser("check", help="check the installation and say what liver segmentation will run on")
    check.add_argument("--models-dir", default=MODELS_DIR)
    check.set_defaults(run=run_check)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
