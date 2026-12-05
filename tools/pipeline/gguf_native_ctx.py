#!/usr/bin/env python3
# 读取 GGUF 文件头部的 <arch>.context_length 元数据并打印到 stdout。
# 供 tools/pipeline/serve_common.sh 在启动校验时获知模型原生上下文；
# 解析失败或缺失时不输出任何内容（调用方按空值回退默认行为）。
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
INT_FMT = {4: '<I', 5: '<i', 10: '<Q', 11: '<q'}


def main():
    path = sys.argv[1]
    f = open(path, 'rb')

    def rstr():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n)

    if f.read(4) != b'GGUF':
        return
    _ver, _ntensors, nkv = struct.unpack('<IQQ', f.read(20))
    if nkv > 65536:
        return
    for _ in range(nkv):
        key = rstr()
        vtype = struct.unpack('<I', f.read(4))[0]
        if vtype == 8:
            rstr()
        elif vtype == 9:
            etype = struct.unpack('<I', f.read(4))[0]
            count = struct.unpack('<Q', f.read(8))[0]
            if etype == 8:
                for _i in range(count):
                    rstr()
            else:
                f.seek(count * SIZES[etype], 1)
        elif vtype in INT_FMT and key.endswith(b'.context_length'):
            print(struct.unpack(INT_FMT[vtype], f.read(SIZES[vtype]))[0])
            return
        else:
            f.seek(SIZES[vtype], 1)
    f.close()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        pass
