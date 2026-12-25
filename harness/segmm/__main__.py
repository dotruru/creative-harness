"""`python -m harness.segmm dev` runs the SegMM picture run and writes docs/results/segmm-dev.md.
`status` says which input files are present and whole. `report` writes the report again from
the saved results. Nothing here downloads a file."""
import argparse
import json


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m harness.segmm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="say which input files are present and whole")
    sub.add_parser("report", help="write the report again from the results the last dev run saved")
    d = sub.add_parser("dev", help="run the SegMM picture run on the development viewers and write the report")
    d.add_argument("--n-jobs", type=int, default=6)
    d.add_argument("--n-boot", type=int, default=1000)
    d.add_argument("--power-sims", type=int, default=100)
    d.add_argument("--check-sims", type=int, default=0, help="simulated samples for the full-rule power check")
    d.add_argument("--shuffles", type=int, default=None, help="placebo shuffles for Gate 3 (default: the framework's 20)")
    d.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from harness.segmm import pipeline

    if a.cmd == "status":
        print(json.dumps(pipeline.inputs_status(part_bytes=pipeline.PART_BYTES), indent=1))
    elif a.cmd == "report":
        pipeline.write_report()
    else:
        extra = {} if a.shuffles is None else {"n_shuffles": a.shuffles}
        pipeline.run(n_jobs=a.n_jobs, n_boot=a.n_boot, power_sims=a.power_sims, check_sims=a.check_sims, seed=a.seed, **extra)


if __name__ == "__main__":
    main()
