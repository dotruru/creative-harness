"""`python -m harness.kuairand dev` runs the development pipeline and writes
docs/results/kuairand-dev.md. `python -m harness.kuairand fetch` downloads the approved files."""
import argparse


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m harness.kuairand")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download KuaiRand-1K, the captions file and the two candidate models")
    f.add_argument("what", nargs="?", default="all", choices=["all", "data", "models"])
    d = sub.add_parser("dev", help="run the development pipeline on KuaiRand-1K and write the report")
    d.add_argument("--n-jobs", type=int, default=6)
    d.add_argument("--n-boot", type=int, default=1000)
    d.add_argument("--power-sims", type=int, default=100)
    d.add_argument("--check-sims", type=int, default=0, help="simulated samples for the full-rule power check")
    d.add_argument("--shuffles", type=int, default=None, help="placebo shuffles for Gate 3 (default: the framework's 20)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--stop-after", choices=["embed"], default=None)
    sub.add_parser("report", help="write the report again from the results the last dev run saved")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        from harness.kuairand import fetch

        fetch.main(a.what)
    elif a.cmd == "report":
        from harness.kuairand import pipeline

        pipeline.write_report()
    else:
        from harness.kuairand import pipeline

        extra = {} if a.shuffles is None else {"n_shuffles": a.shuffles}
        pipeline.run(n_jobs=a.n_jobs, n_boot=a.n_boot, power_sims=a.power_sims, check_sims=a.check_sims,
                     seed=a.seed, stop_after=a.stop_after, **extra)


if __name__ == "__main__":
    main()
