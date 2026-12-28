# -*- coding: utf-8 -*-
"""acquisition_check.py 的短别名，便于课堂单行命令复制。"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import acquisition_check  # noqa: E402

if __name__ == '__main__':
    # 短别名要复制直接入口的异常边界：acquisition_check.main() 被导入时不会执行
    # 原模块的 __main__ 分支，坏协议/写盘失败若不在此收口就会变成 Traceback。
    # 只兜 DataError/OSError；其它未预期编程异常仍原样抛出，便于定位。
    try:
        raise SystemExit(acquisition_check.main())
    except acquisition_check.core.DataError as exc:
        acquisition_check.core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        acquisition_check.core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
