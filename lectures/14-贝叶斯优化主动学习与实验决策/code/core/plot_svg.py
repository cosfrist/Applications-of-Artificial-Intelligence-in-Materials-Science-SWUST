# -*- coding: utf-8 -*-
"""极简离线 SVG 绘图（无第三方依赖）：均值线、置信带、散点、坐标轴、图例。"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Microsoft YaHei, SimHei, Arial, sans-serif"


def _domain(vals, pad=0.05):
    lo, hi = min(vals), max(vals)
    if hi == lo:
        hi, lo = hi + 1.0, lo - 1.0
    d = hi - lo
    return lo - pad * d, hi + pad * d


def _ticks(lo, hi, n=6):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def svg_plot(path, series, x_label, y_label, title, width=960, height=440,
             x_range=None, y_range=None, x_ticks=None, x_fmt='{:.2f}',
             x_tick_labels=None, y_ticks=None, y_fmt='{:.2f}', labels=None,
             band_legend=None, footnote=None, left_margin=72):
    """series: [{'name','points':[(x,y)],'color','width','dash','marker'}] 或
    {'name','band':[(x,lo,hi)],'color','opacity'}"""
    path = Path(path)
    # 标题与图例各占一行：title baseline 30，legend baseline 64，绘图区 top=82。
    # 同时把总高度加 36，保持绘图区高度不被压缩。
    left, right, bottom = left_margin, 24, 74
    extra_top = 36
    top = 46 + extra_top
    height = height + extra_top
    xs, ys = [], []
    for s in series:
        if 'points' in s:
            xs += [p[0] for p in s['points']]
            ys += [p[1] for p in s['points']]
        else:
            xs += [p[0] for p in s['band']]
            ys += [p[1] for p in s['band']] + [p[2] for p in s['band']]
    if not xs:
        raise ValueError('没有可绘制的数据')
    x0, x1 = x_range if x_range else _domain(xs)
    y0, y1 = y_range if y_range else _domain(ys)
    W, H = width - left - right, height - top - bottom

    def sx(x):
        return left + (x - x0) / (x1 - x0) * W

    def sy(y):
        return top + (y1 - y) / (y1 - y0) * H

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="{FONT}">',
           f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
           f'<text x="{left}" y="30" font-size="20" font-weight="bold" fill="#0E3F8C">{escape(title)}</text>']
    for t in (y_ticks if y_ticks is not None else _ticks(y0, y1)):
        y = sy(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+W}" y2="{y:.1f}" stroke="#E6EBF2"/>')
        out.append(f'<text x="{left-8}" y="{y+4:.1f}" font-size="12" fill="#3A4759" '
                   f'text-anchor="end">{y_fmt.format(t)}</text>')
    xt = list(x_ticks) if x_ticks is not None else _ticks(x0, x1)
    for k, t in enumerate(xt):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+H}" stroke="#F2F5FA"/>')
        lab = (x_tick_labels[k] if x_tick_labels is not None and k < len(x_tick_labels)
               else x_fmt.format(t))
        out.append(f'<text x="{x:.1f}" y="{top+H+20}" font-size="12" fill="#3A4759" '
                   f'text-anchor="middle">{escape(str(lab))}</text>')
    out.append(f'<line x1="{left}" y1="{top+H}" x2="{left+W}" y2="{top+H}" stroke="#B8C2D0"/>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+H}" stroke="#B8C2D0"/>')
    out.append(f'<text x="{left+W/2:.1f}" y="{top+H+46}" font-size="14" fill="#3A4759" '
               f'text-anchor="middle">{escape(x_label)}</text>')
    out.append(f'<text x="18" y="{top+H/2:.1f}" font-size="14" fill="#3A4759" '
               f'transform="rotate(-90 18 {top+H/2:.1f})" text-anchor="middle">{escape(y_label)}</text>')
    for s in series:
        if 'band' in s:
            pts = [(sx(x), sy(hi)) for x, lo, hi in s['band']] + \
                  [(sx(x), sy(lo)) for x, lo, hi in reversed(s['band'])]
            poly = ' '.join(f'{px:.1f},{py:.1f}' for px, py in pts)
            out.append(f'<polygon points="{poly}" fill="{s["color"]}" '
                       f'fill-opacity="{s.get("opacity", 0.16)}" stroke="none"/>')
    for s in series:
        if 'points' not in s:
            continue
        pts = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in s['points'])
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get('dash') else ''
        out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" '
                   f'stroke-width="{s.get("width", 2.0)}"{dash}/>')
        if s.get('marker'):
            for x, y in s['points']:
                out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{s["color"]}"/>')
    for (lx0, ly0, txt, col) in (labels or []):
        out.append(f'<text x="{sx(lx0):.1f}" y="{sy(ly0)-10:.1f}" font-size="12" '
                   f'fill="{col}" text-anchor="middle">{escape(txt)}</text>')
    if footnote:
        out.append(f'<text x="{left}" y="{height - 8}" font-size="12" fill="#3A4759">'
                   f'{escape(footnote)}</text>')
    # 图例：单独一行，位于标题下方、绘图区上方
    lx, ly = left, 54
    for txt, col, op in (band_legend or []):
        out.append(f'<rect x="{lx}" y="{ly}" width="26" height="12" fill="{col}" '
                   f'fill-opacity="{op}"/>')
        out.append(f'<text x="{lx+32}" y="{ly+10}" font-size="12" fill="#3A4759">{escape(txt)}</text>')
        lx += 34 + max(80, len(txt) * 13)
    for s in series:
        if 'band' in s:
            continue
        if s.get('marker'):
            out.append(f'<circle cx="{lx+13}" cy="{ly+6}" r="4" fill="{s["color"]}"/>')
        else:
            out.append(f'<line x1="{lx}" y1="{ly+6}" x2="{lx+26}" y2="{ly+6}" '
                       f'stroke="{s["color"]}" stroke-width="{s.get("width", 2.0)}"'
                       + (f' stroke-dasharray="{s["dash"]}"' if s.get('dash') else '') + '/>')
        out.append(f'<text x="{lx+32}" y="{ly+10}" font-size="12" fill="#3A4759">{escape(s["name"])}</text>')
        lx += 34 + max(80, len(s['name']) * 13)
    out.append('</svg>')
    path.write_text('\n'.join(out), encoding='utf-8')
    return path
