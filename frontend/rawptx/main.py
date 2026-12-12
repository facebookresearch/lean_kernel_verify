# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""rawptx: LKV host adapter for embedded-PTX implementations (references/frontend_rawptx.md).

rawptx dump --case CASE.json --out DIR [--src SRC] [--inputs a,b]
rawptx to_kir --dump-root DIR --case CASE.json [--jobs N]
rawptx record --case CASE.json --out DIR [--src SRC] [--inputs a,b] [--repeats 2]
                                    on a GPU: the contents launches read stale (record.py)
rawptx exec SCRIPT.py [args...]     run a script in this binary's environment
"""

import runpy
import sys


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "exec":
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")
        return
    if cmd == "dump":
        from . import dump  # noqa: PLC0415

        sys.argv = ["rawptx dump", *rest]
        dump.main()
        return
    if cmd == "to_kir":
        from . import assemble  # noqa: PLC0415

        sys.argv = ["rawptx to_kir", *rest]
        assemble.main()
        return
    if cmd in ("record", "record-gpu"):
        from . import record  # noqa: PLC0415

        sys.argv = [f"rawptx {cmd}", *rest]
        (record.main if cmd == "record" else record.main_gpu)()
        return
    raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()
