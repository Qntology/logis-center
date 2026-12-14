"""CFB 를 직접 읽는 독립 재현판 — 쓰는 사람이 검증하면 자기 직렬화를 인정한 셈이라
디렉토리/FAT 체인을 별도 코드로 되읽어 스트림을 복원한다."""
import struct, zlib


def read_cfb(data: bytes):
    assert data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "bad signature"
    minor, major = struct.unpack_from("<HH", data, 8)
    byte_order, sshift, mshift = struct.unpack_from("<HHH", data, 12)
    assert byte_order == 0xFFFE, "not little endian"
    SSZ = 1 << sshift
    n_fat = struct.unpack_from("<I", data, 0x1C)[0]
    first_dir = struct.unpack_from("<I", data, 0x20)[0]
    cutoff = struct.unpack_from("<I", data, 0x28)[0]
    n_mini = struct.unpack_from("<I", data, 0x2C)[0]
    n_difat = struct.unpack_from("<I", data, 0x34)[0]
    difat = [struct.unpack_from("<I", data, 0x3C + 4 * i)[0] for i in range(109)]
    fat_sects = [s for s in difat[:n_fat] if s < 0xFFFFFFF8]
    fat = []
    for s in fat_sects:
        base = 512 + s * SSZ
        for i in range(SSZ // 4):
            fat.append(struct.unpack_from("<I", data, base + 4 * i)[0])

    def sect(n):
        return data[512 + n * SSZ: 512 + (n + 1) * SSZ]

    # directory
    dirs, s = [], first_dir
    while s != 0xFFFFFFFF and s < len(fat):
        blk = sect(s)
        for i in range(0, len(blk), 128):
            e = blk[i:i + 128]
            nlen = struct.unpack_from("<H", e, 64)[0]
            if nlen == 0:
                continue
            name = e[:nlen - 2].decode("utf-16-le", "replace")
            dirs.append({"name": name, "type": e[66],
                         "start": struct.unpack_from("<I", e, 116)[0],
                         "size": struct.unpack_from("<Q", e, 120)[0]})
        s = fat[s]
    out = {}
    for d in dirs:
        if d["type"] != 2:
            continue
        buf = b""
        s = d["start"]
        guard = 0
        while s not in (0xFFFFFFFF, 0xFFFFFFFE) and guard < 100000:
            buf += sect(s)
            s = fat[s]
            guard += 1
        out[d["name"]] = buf[: d["size"]]
    return {"major": major, "SSZ": SSZ, "cutoff": cutoff, "n_fat": n_fat,
            "n_mini": n_mini, "n_difat": n_difat, "dirs": dirs, "streams": out}


def raw_deflate(b: bytes) -> bytes:
    return zlib.decompress(b, -15)
