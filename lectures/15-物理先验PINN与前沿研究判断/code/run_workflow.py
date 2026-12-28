# -*- coding: utf-8 -*-
"""科研工作流 fixture：真实执行 before / correct / intentional_bad 三版并记录。

    python "code/run_workflow.py" --out "运行/L15-工作流"

任务：为诊断输出增加 K/s 列并保持冻结物理/划分。
产物：runs/<版>/diagnostics_export.csv、diffs/*.diff、workflow_record.json、workflow.json。
bad 版是**教学构造**（漏 20/t0 尺度），保留其真实测试失败，不伪造 exit 0。
三版预期：before run0/test1、good 0/0、bad 0/1；任一不符即整体失败（exit 2），不标 fixture 完成。
"""
from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402

FIX = HERE / 'workflow_fixture'
WEIGHTS = HERE / 'outputs' / 'train' / 'weights' / 'step5000_balanced.json'
PROTECTED = [HERE]
EXPECT = {'before': (0, 1), 'after_good': (0, 0), 'after_bad': (0, 1)}


def run(cmd, cwd):
    t0 = time.perf_counter()
    argv = [sys.executable, '-X', 'utf8'] + [str(c) for c in cmd]
    try:
        p = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True,
                           encoding='utf-8', errors='strict')
    except UnicodeDecodeError as exc:
        raise core.DataError(f'子进程输出不是 UTF-8，拒绝以替代字符掩盖：{exc}') from None
    return {'command': subprocess.list2cmdline(argv), 'argv': argv,
            'exit': p.returncode,
            'stdout': p.stdout.strip().splitlines(),
            'stderr': p.stderr.strip().splitlines(),
            'elapsed_s': round(time.perf_counter() - t0, 3)}


def diff_text(a, b, label):
    al = a.read_text(encoding='utf-8').splitlines(keepends=True)
    bl = b.read_text(encoding='utf-8').splitlines(keepends=True)
    d = difflib.unified_diff(al, bl, fromfile='before/diagnose_export.py',
                             tofile=f'{label}/diagnose_export.py', n=3)
    return ''.join(d)


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    core.load_protocol(HERE / 'protocol.json')
    if not WEIGHTS.exists():
        core.safe_print(f'缺冻结权重：{WEIGHTS}', file=sys.stderr)
        return 2
    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2

    def build(stage):
        stage = Path(stage)
        (stage / 'runs').mkdir()
        (stage / 'diffs').mkdir()
        result = {}
        for name in ('before', 'after_good', 'after_bad'):
            rel_out = f'runs/{name}'
            run_dir = stage / rel_out
            r = run([FIX / name / 'diagnose_export.py', '--weights', WEIGHTS,
                     '--out', rel_out], stage)
            csv = run_dir / 'diagnostics_export.csv'
            if not csv.exists():
                raise core.DataError(f'{name} 未产出 diagnostics_export.csv（exit {r["exit"]}）')
            t = run([FIX / 'tests' / 'test_export.py', '--csv', f'{rel_out}/diagnostics_export.csv'],
                    stage)
            want_run, want_test = EXPECT[name]
            if r['exit'] != want_run or t['exit'] != want_test:
                raise core.DataError(
                    f'{name} 预期 run{want_run}/test{want_test} 不符：'
                    f'实际 run{r["exit"]}/test{t["exit"]}')
            result[name] = {
                'source': {'path': (FIX / name / 'diagnose_export.py').relative_to(HERE).as_posix(),
                           'bytes': (FIX / name / 'diagnose_export.py').stat().st_size,
                           'sha256': core.sha256(FIX / name / 'diagnose_export.py')},
                'run': r, 'test': t,
                'csv': {'path': csv.relative_to(stage).as_posix(),
                        'bytes': csv.stat().st_size, 'sha256': core.sha256(csv)},
                'expected': {'before': 'run 0, test 1（缺 K/s 列）',
                             'after_good': 'run 0, test 0',
                             'after_bad': 'run 0, test 1（数值漏 20/t0；不是运行失败）'}[name],
            }
        (stage / 'diffs' / 'before_to_good.diff').write_text(
            diff_text(FIX / 'before' / 'diagnose_export.py',
                      FIX / 'after_good' / 'diagnose_export.py', 'after_good'), encoding='utf-8')
        (stage / 'diffs' / 'before_to_bad.diff').write_text(
            diff_text(FIX / 'before' / 'diagnose_export.py',
                      FIX / 'after_bad' / 'diagnose_export.py', 'after_bad'), encoding='utf-8')
        core.write_json(stage / 'workflow_record.json', {
            'task': '为诊断输出增加 K/s 列且保持冻结物理/划分',
            'acceptance': ['K/s 列存在', '861 行', '逐行 r_K_per_s = 20*R（t0=1 s）',
                           '不改协议/点表/权重'],
            'fixture_role': '教学构造；bad 版故意漏 20/t0 尺度，用于课堂审查，不是真实科研失败',
            'input_weights': {'path': str(WEIGHTS.resolve()),
                              'bytes': WEIGHTS.stat().st_size,
                              'sha256': core.sha256(WEIGHTS)},
            'protocol_sha256': core.sha256(HERE / 'protocol.json'),
            'data_points': [{'path': p.relative_to(HERE).as_posix(),
                             'sha256': core.sha256(p)}
                            for p in sorted((HERE / 'data').glob('*.csv'))],
            'runs': result,
            'diffs': {p.name: {'bytes': p.stat().st_size, 'sha256': core.sha256(p)}
                      for p in sorted((stage / 'diffs').iterdir()) if p.is_file()},
            'tool_versions': {'python': sys.version.split()[0],
                              'numpy': __import__('numpy').__version__},
            'environment': 'Windows CPU, offline, no GitHub/HPC/robot/account',
            'limits': '测试只核列与 20 倍关系；不核 PDE 物理正确性、不核训练是否收敛',
        })
        outs = sorted(p for p in stage.rglob('*') if p.is_file())
        core.write_json(stage / 'workflow.json', core.run_context(
            Path(__file__), sys.argv[1:],
            [HERE / 'protocol.json', WEIGHTS] + sorted((HERE / 'data').glob('*.csv')),
            [Path(__file__), HERE / 'core' / 'lec15_core.py',
             HERE / 'core' / 'lec15_data.py',
             FIX / 'before' / 'diagnose_export.py',
             FIX / 'after_good' / 'diagnose_export.py',
             FIX / 'after_bad' / 'diagnose_export.py',
             FIX / 'tests' / 'test_export.py'], outs,
            {'elapsed_s': time.perf_counter() - t0,
             'expectations': EXPECT}, base=stage, started_at=started_iso))

    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    print(f'published {target}')
    return 0



if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
