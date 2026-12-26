#!/usr/bin/env python3
"""从已有的 MovieLens-1M ratings.dat 生成 ReChorus 序列推荐所需的 TSV。"""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from bisect import bisect_right
from collections import Counter
from random import Random

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "MovieLens_1M"
RAW = DATA / "ml-1m" / "ratings.dat"
MOVIES = RAW.with_name("movies.dat")
FILES = ("train.csv", "dev.csv", "test.csv", "user2newid.json", "item2newid.json")
NEG = 99


def read_ratings():
    with RAW.open(encoding="ascii") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                u, i, r, t = map(int, line.strip().split("::"))
                if not (1 <= u <= 6040 and 1 <= i <= 3952 and 1 <= r <= 5 and t > 0):
                    raise ValueError("编号、评分或时间戳超出 MovieLens-1M 范围")
            except ValueError as exc:
                raise ValueError(f"{RAW} 第 {line_no} 行格式错误，{exc}") from exc
            yield u, i, r, t


def split_data(offset):
    pos = []
    total = 0
    for total, (u, i, rating, t) in enumerate(read_ratings(), 1):
        if rating >= 4:
            pos.append((u, i, t))
    while pos:
        users = Counter(row[0] for row in pos)
        items = Counter(row[1] for row in pos)
        if min(users.values()) >= 5 and min(items.values()) >= 5:
            break
        pos = [row for row in pos if users[row[0]] >= 5 and items[row[1]] >= 5]
    if not pos:
        raise ValueError("5-core 过滤后没有正例，请检查 ratings.dat")

    # 再读一次以确定第 0 天，纳入保留用户及物品的低分记录。
    def day(t):
        return (t + offset * 3600) // 86400

    first_day = day(min(t for u, i, _, t in read_ratings() if u in users and i in items))
    span = day(max(t for _, _, t in pos)) - first_day
    cut1, cut2 = int(span * 0.8), int(span * 0.9)
    train = [row for row in pos if day(row[2]) - first_day <= cut1]
    train_users = {u for u, _, _ in train}
    train_items = {i for _, i, _ in train}
    dev, test = [], []
    for row in pos:
        u, i, t = row
        d = day(t) - first_day
        if d > cut1 and u in train_users and i in train_items:
            (dev if d <= cut2 else test).append(row)
    if not (train and dev and test):
        raise ValueError("划分或冷启动过滤后存在空集合，请检查数据及时间范围")
    print(f"原始评分 {total}，5-core 正例 {len(pos)}，UTC{offset:+d}，分界日 {cut1}/{cut2}")
    return (train, dev, test), first_day


def remap(parts):
    # 按原 notebook 的字符串字典序编号，0 留给 padding。
    def mapping(col):
        ids = sorted({row[col] for row in parts[0]}, key=str)
        return {old: new for new, old in enumerate(ids, 1)}

    users, items = mapping(0), mapping(1)
    for rows in parts:
        for index, (u, i, t) in enumerate(rows):
            rows[index] = (users[u], items[i], t)
    return users, items


def candidate_stream(items, seed):
    """复现 NumPy RandomState 的单整数 MT19937 初始化和有界整数采样。"""
    state = [seed]
    for index in range(1, 624):
        prev = state[-1]
        state.append((1812433253 * (prev ^ (prev >> 30)) + index) & 0xffffffff)
    rng = Random(0)
    rng.setstate((3, tuple(state + [624]), None))
    mask = (1 << (len(items) - 1).bit_length()) - 1
    while True:
        index = rng.getrandbits(32) & mask
        if index < len(items):
            yield items[index]


def sample(rows, items, clicks, seed):
    # 先生成整批候选再补采，维持原程序的随机数消费顺序。
    stream = candidate_stream(items, seed)
    negatives = [[next(stream) for _ in range(NEG)] for _ in rows]
    for row, (uid, _, _) in zip(negatives, rows):
        known = clicks[uid]
        if len(items) - len(known) < NEG:
            raise ValueError(f"用户 {uid} 不足 {NEG} 个可用负例")
        used = set()
        for j in range(NEG):
            while row[j] in known or row[j] in used:
                row[j] = next(stream)
            used.add(row[j])
    return negatives


def write_metadata(folder, items):
    """用训练集 ID 对齐影片信息，保持原 demo 的类别组合和标题编码。"""
    movies = {}
    with MOVIES.open(encoding="latin-1") as stream:
        for line in stream:
            original, title, genre = line.rstrip("\r\n").split("::")
            if int(original) in items:
                movies[items[int(original)]] = (title, genre)
    if len(movies) != len(items):
        raise ValueError("movies.dat 缺少已映射的电影")
    titles = {v: n for n, v in enumerate(sorted({t for t, g in movies.values()}), 1)}
    genres = {v: n for n, v in enumerate(sorted({g for t, g in movies.values()}), 1)}
    with (folder / "item_meta.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["item_id", "i_genre_c", "i_title_c"])
        for iid, (title, genre) in sorted(movies.items()):
            writer.writerow([iid, genres[genre], titles[title]])


def add_context(rows, first_day, offset):
    # Unix 纪元为星期四。时间戳本身仍保留原始秒数。
    for u, i, t in rows:
        local = t + offset * 3600
        day = local // 86400
        hour = local // 3600 % 24
        period = bisect_right((5, 9, 11, 13, 16, 18, 20, 22), hour) or 8
        yield u, i, t, hour, (day + 3) % 7, period, day - first_day


def prepare(folder, offset):
    parts, first_day = split_data(offset)
    users, items = remap(parts)
    if MOVIES.is_file():
        write_metadata(folder, items)
    train, dev, test = parts
    # 保留训练集首次出现的物品顺序，时间相同时保留原始文件行序。
    pool = list(dict.fromkeys(i for _, i, _ in train))
    clicks = [set() for _ in range(len(users) + 1)]
    for phase, rows in enumerate(parts):
        rows.sort(key=lambda row: row[2])
        for uid, iid, _ in rows:
            if iid in clicks[uid]:
                raise ValueError(f"重复的 MovieLens 用户和电影组合 {uid}/{iid}")
            clicks[uid].add(iid)
        if phase == 0:
            if len(rows) <= len(users) or any(len(s) == len(pool) for s in clicks[1:]):
                raise ValueError("训练集没有有效前缀或有用户无法采样训练负例")
    if not (train[-1][2] < dev[0][2] <= dev[-1][2] < test[0][2]):
        raise ValueError("划分时间顺序异常")

    for name, mapping in zip(FILES[3:], (users, items)):
        (folder / name).write_text(json.dumps(mapping), encoding="utf-8")
    for seed, (name, rows) in enumerate(zip(FILES[:3], parts)):
        negatives = sample(rows, pool, clicks, seed) if seed else None
        with (folder / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            fields = ["user_id", "item_id", "time", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
            writer.writerow(fields + (["neg_items"] if seed else []))
            context = add_context(rows, first_day, offset)
            if seed:
                for row, neg in zip(context, negatives):
                    writer.writerow([*row, neg])
            else:
                writer.writerows(context)
        print(f"{name} 共 {len(rows)} 行，用户 {len({r[0] for r in rows})}，物品 {len({r[1] for r in rows})}")


def preprocess_movielens(utc_offset=8, check_only=False):
    """从脚本同级 data 目录读入。检查模式只在临时目录写入，结束即清理。"""
    if not -12 <= utc_offset <= 14:
        raise ValueError("UTC 时差超出范围")
    for path in (RAW, MOVIES):
        if path.resolve() != path:
            raise ValueError(f"数据路径含符号链接，请检查 {path}")
    if not RAW.is_file():
        raise FileNotFoundError(f"找不到原始文件 {RAW}")
    outputs = FILES + (("item_meta.csv",) if MOVIES.is_file() else ())
    if not check_only:
        existing = [name for name in outputs if os.path.lexists(DATA / name)]
        if existing:
            raise FileExistsError(f"为避免覆盖，已停止。已有文件 {', '.join(existing)}")
    print(f"输入文件 {RAW}")
    with TemporaryDirectory(dir=DATA, prefix=".ml1m-") as temp:
        folder = Path(temp)
        prepare(folder, utc_offset)
        if check_only:
            from audit_grocery import audit
            report = audit(folder)
            print(json.dumps(report["issues"], ensure_ascii=False, indent=2))
            if report["status"] != "PASS":
                raise ValueError("数据审计发现异常，请检查以上项目")
            print("审计 PASS，未保留临时输出")
            return
        # 同一文件系统硬链接不会覆盖已有文件。发布失败时只撤回本次创建的文件。
        published = []
        try:
            for name in outputs[3:] + outputs[:3]:
                os.link(folder / name, DATA / name)
                published.append(name)
        except (OSError, KeyboardInterrupt):
            for name in published:
                if (folder / name).samefile(DATA / name):
                    (DATA / name).unlink()
            raise
    print(f"完成，输出目录 {DATA}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utc-offset", type=int, default=8, choices=range(-12, 15),
                        help="按固定 UTC 时差划分自然日，默认北京时间 +8")
    parser.add_argument("--check-only", action="store_true", help="临时生成并审计，不保留结果")
    args = parser.parse_args()
    try:
        preprocess_movielens(args.utc_offset, args.check_only)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"预处理失败，{exc}\n")


if __name__ == "__main__":
    main()
