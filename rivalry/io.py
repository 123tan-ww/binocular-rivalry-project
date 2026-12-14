"""按列名读写实验数据。先写临时文件，再替换完整结果。"""

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def output_file(path):
    stream = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="",
                                suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    # 只有部分动力学状态有周期等字段，列名要取所有条件的并集。
    columns = list(dict.fromkeys(col for row in rows for col in row))
    with output_file(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with output_file(path) as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
