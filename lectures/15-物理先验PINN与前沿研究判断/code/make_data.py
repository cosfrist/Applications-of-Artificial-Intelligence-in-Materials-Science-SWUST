# -*- coding: utf-8 -*-
"""生成训练/诊断点表（确定性，无随机）。作者生成用，学生不需要运行。

    python "code/make_data.py" --out "运行/L15-点表"      # 必须全新目录
    python "code/make_data.py" --check "code/data"        # 只核现有正式点表

不再默认重写 code/data：正式点表是冻结输入，任何覆盖都必须显式给新目录。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402
import lec15_data as data_io         # noqa: E402

PROTECTED = [HERE]


def manifest(root):
    loaded = data_io.load_points(root)
    return {
        'protocol_sha256': core.sha256(HERE / 'protocol.json'),
        'training_rows': len(loaded['train_rows']),
        'diagnostic_rows': {k: len(v) for k, v in loaded['diag'].items()},
        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': core.sha256(p)}
                  for p in sorted(Path(root).glob('*.csv'))},
        'note': '固定教学点表；诊断点与训练点不重合，不是新封存 test',
    }


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', help='全新输出目录')
    ap.add_argument('--check', help='只核已有点表目录，不写任何文件')
    args = ap.parse_args(argv)
    core.load_protocol(HERE / 'protocol.json')
    if args.check:
        root = Path(args.check).resolve()
        info = manifest(root)
        core.safe_print(f'点表通过：{info["training_rows"]} 训练行，'
                        f'诊断 {info["diagnostic_rows"]}')
        return 0
    if not args.out:
        core.safe_print('必须给 --out（全新目录）或 --check（只核）', file=sys.stderr)
        return 2
    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2
    train = data_io.build_training()
    diag = data_io.build_diag()

    def build(stage):
        data_io.write_points(stage, train, diag)
        info = manifest(stage)
        core.write_json(stage / 'points_manifest.json', info)

    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    info = json.loads((target / 'points_manifest.json').read_text(encoding='utf-8'))
    print('training', info['training_rows'], 'diag', info['diagnostic_rows'])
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
