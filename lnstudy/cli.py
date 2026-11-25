"""Command line entry point: `lnstudy <step> --config <experiment>/config.yaml`."""
from __future__ import annotations

import argparse

from . import common


def _cohort(exp):
    from . import cohort
    cohort.build(exp)


def _register(exp):
    from . import register
    register.run(exp)


def _register_report(exp):
    from . import register
    register.report(exp)
    register.contact_sheets(exp)


def _extract(exp):
    from . import extract
    extract.run(exp)


def _select(exp):
    from . import selection
    selection.run(exp)


def _nested_cv(exp):
    from . import modeling
    modeling.nested_cv(exp)


def _freeze(exp):
    from . import modeling
    modeling.freeze(exp)


def _final(exp):
    from . import modeling
    modeling.final(exp)


def _bundles(exp):
    from . import modeling
    modeling.export_bundles(exp)


def _report(exp):
    from . import report
    report.run(exp)


def _second_reader(exp):
    from . import second_reader
    second_reader.run(exp)


def _second_reader_report(exp):
    from . import second_reader
    second_reader.report(exp)


STEPS = {
    "cohort": (_cohort, "Build the lesion table, reference standard, study IDs and development/test split"),
    "register": (_register, "Transfer lesion masks across sequences and validate against reader-drawn masks"),
    "register-report": (_register_report, "Registration accuracy tables and contact sheets of transfers to review"),
    "extract": (_extract, "Extract 3D radiomics from drawn and transferred masks"),
    "select": (_select, "TabPFN-guided feature selection in five folds with a three-of-five vote; later steps use the packaged lists"),
    "nested-cv": (_nested_cv, "Nested CV of every model and classifier on the development set, with the fixed feature lists"),
    "freeze": (_freeze, "Fix the primary model and the test-set analysis from development results; unlocks the test set"),
    "final": (_final, "Tune and refit every model on the development set, score the test set once, write bundles"),
    "bundles": (_bundles, "Rewrite the release-format bundles from the saved final models (also done by `final`)"),
    "report": (_report, "Performance tables for development (out-of-fold) and test sets, the analyses of the primary model, figures"),
    "second-reader": (_second_reader, "Radiomics from a second reader's masks and their overlap with the first reader's"),
    "second-reader-report": (_second_reader_report, "Agreement between readers: masks, radiomic features, the primary model with each reader's masks"),
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="lnstudy", description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    for name, (_, text) in STEPS.items():
        sub.add_parser(name, help=text).add_argument("--config", help=f"experiment config file (default: ${common.CONFIG_ENV})")
    args = parser.parse_args(argv)
    STEPS[args.step][0](common.load(args.config))


if __name__ == "__main__":
    main()
