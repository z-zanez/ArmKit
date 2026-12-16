import argparse
import json
from pathlib import Path

from .codegen import CEmitter, LLVMEmitter
from .ir import Kernel
from .lowering import lower
from .target import Target


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m aks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("target", help="inspect current host capabilities without changing vector length")
    profile = commands.add_parser("profile", help="run a trusted program once under Linux perf stat")
    profile.add_argument("--output", type=Path, required=True, help="new directory for counters and raw logs")
    profile.add_argument("--event", action="append", help="perf event; repeat to select several counters")
    profile.add_argument("--timeout", type=float, default=60, help="maximum command seconds")
    profile.add_argument("program", nargs=argparse.REMAINDER, help="-- executable [arguments]")
    check = commands.add_parser("check", help="check installed source, replay and deployment workflows")
    check.add_argument("--output", type=Path, required=True, help="new directory for the check report")
    check.add_argument("--native", action="store_true", help="also compile and execute both backends on Linux SVE/SME")
    emit = commands.add_parser("emit", help="verify Tile IR and emit LLVM IR or C")
    emit.add_argument("input", type=Path)
    emit.add_argument("--backend", choices=["llvm", "c"], default="llvm")
    emit.add_argument("--bindings", default="{}", help='JSON shape bindings, e.g. {"M":16}')
    emit.add_argument("--output", type=Path)
    inspect = commands.add_parser("inspect", help="validate and inspect an operator bundle without loading native code")
    inspect.add_argument("directory", type=Path)
    build = commands.add_parser("build", help="compile concrete Tile IR into a reusable operator bundle")
    build.add_argument("input", type=Path)
    build.add_argument("--backend", choices=["llvm", "c"], default="llvm")
    build.add_argument("--bindings", default="{}")
    build.add_argument("--schedule", default="{}", help="JSON Schedule fields")
    build.add_argument("--output", required=True, type=Path)
    calibrate = commands.add_parser("calibrate-gemm", help="fit saved public tuning reports without compiling or timing")
    calibrate.add_argument("input", type=Path, help="symbolic Kernel JSON template")
    calibrate.add_argument("reports", nargs='+', type=Path, help="checksum-protected tuning report files")
    calibrate.add_argument("--max-relative-error", type=float, default=.35)
    calibrate.add_argument("--output", required=True, type=Path)
    model_info = commands.add_parser("inspect-model", help="inspect frozen GEMM calibration without executing kernels")
    model_info.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    if args.command == "profile":
        from .profiling import DEFAULT_EVENTS, profile_command
        program = args.program[1:] if args.program[:1] == ['--'] else args.program
        if not program:
            parser.error('profile requires -- executable [arguments]')
        report = profile_command(program, args.output, events=args.event or DEFAULT_EVENTS, timeout=args.timeout)
        print(json.dumps(dict(status=report['status'], report=str(args.output / 'report.json'))))
        return 0 if report['status'] == 'complete' else 2 if report['status'] in ('unavailable', 'incomplete') else 1
    if args.command == "check":
        from .selftest import run_checks
        report = run_checks(args.output, native=args.native)
        print(json.dumps({key: report[key] for key in ('status', 'mode', 'checks')}, indent=2))
        return 0 if report['status'] == 'passed' else 2 if report['status'] == 'blocked' else 1
    if args.command == "target":
        print(json.dumps(Target.host().to_dict(), indent=2))
        return
    if args.command == "inspect":
        from .bundle import OperatorBundle
        print(json.dumps(OperatorBundle(args.directory).manifest, indent=2))
        return
    if args.command == "inspect-model":
        from .calibrated_gemm import CalibratedGemmModel
        model = CalibratedGemmModel.load(args.input)
        print(json.dumps({'sha256': model.digest, 'model': model.data}, indent=2))
        return
    if args.command == "calibrate-gemm":
        from .calibrated_gemm import CalibratedGemmModel
        from .runtime import Compiler
        from .tuning import load_tuning_report
        if args.output.exists():
            raise FileExistsError(args.output)
        kernel = Kernel.from_json(args.input.read_text(encoding='utf-8'))
        reports = [load_tuning_report(path) for path in args.reports]
        # This inspector only lowers metadata under the recorded identity.
        # fit checks package/toolchain equality; no compiler discovery is needed.
        inspector = Compiler.__new__(Compiler)
        inspector.identity = reports[0]['context']['toolchain']
        model = CalibratedGemmModel.fit(kernel, reports, compiler=inspector,
                                       max_relative_error=args.max_relative_error)
        model.save(args.output)
        print(json.dumps(dict(path=str(args.output), sha256=model.digest,
                             domains=len(model.data['domains']), reports=len(reports))))
        return
    kernel = Kernel.from_json(args.input.read_text(encoding="utf-8"))
    bindings = json.loads(args.bindings)
    if not isinstance(bindings, dict): parser.error("bindings must be a JSON object")
    kernel = kernel.specialize(bindings)
    if args.command == "build":
        from .bundle import export_bundle
        from .runtime import Compiler
        from .schedule import Schedule
        fields = json.loads(args.schedule)
        if not isinstance(fields, dict): parser.error("schedule must be a JSON object")
        schedule = Schedule(**fields)
        compiler = Compiler()
        if schedule.threads > 1:
            from .pool import NativePool
            with NativePool(schedule.threads, compiler=compiler) as pool:
                executable = compiler.build(kernel, backend=args.backend, schedule=schedule, pool=pool)
                print(export_bundle(executable, args.output))
        else:
            print(export_bundle(compiler.build(kernel, backend=args.backend, schedule=schedule), args.output))
        return
    source = (LLVMEmitter() if args.backend == "llvm" else CEmitter()).emit(lower(kernel))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(source, encoding="utf-8")
    else:
        print(source, end="")


if __name__ == "__main__": raise SystemExit(main())
