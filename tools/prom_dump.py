#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dump a GA100 (CMP 170HX) PROM -- VBIOS + InfoROM -- through BAR0 using 32-bit loads only.

Writes into <outdir>:
  prom-<bdf>.bin      1 MiB PROM window at BAR0 + 0x300000 (contains the VBIOS image used by
                      tools/parse_vbios_power_tables.py and tools/build_vbios_overrides.py)
  inforom-<bdf>.bin   the InfoROM carve-out inside it
  summary-<bdf>.json  sizes, SHA-256, InfoROM object census

Nothing is written to the device. BAR0 is mapped read/write only because Python's ctypes needs a writable
buffer to issue true 32-bit loads (the PROM window does not tolerate byte-wide reads); the script only reads.
Needs root. Run it while the GPU is idle.

!!! These dumps are NVIDIA firmware tied to your board: keep them private, never commit them (.gitignore
!!! already excludes *.bin), and only feed them to the local tools of this repository.

Usage:
  sudo python3 tools/prom_dump.py 0000:e1:00.0 ./dump
"""
import argparse
import collections
import ctypes
import hashlib
import json
import mmap
import os
import sys

PROM = 0x300000
PROM_SIZE = 0x100000
ROM_WINDOW = 0xE218
CARVEOUT = 0x118238
BLOCK = 128


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bdf", help="PCI address, e.g. 0000:e1:00.0")
    ap.add_argument("outdir")
    a = ap.parse_args()
    bdf = a.bdf.lower() if a.bdf.count(":") == 2 else "0000:" + a.bdf.lower()
    os.makedirs(a.outdir, exist_ok=True)
    fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource0", os.O_RDWR | os.O_SYNC)
    size = os.fstat(fd).st_size
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    words = (ctypes.c_uint32 * (size // 4)).from_buffer(m)
    rd = lambda off: words[off // 4]
    boot0, window, carve = rd(0), rd(ROM_WINDOW), rd(CARVEOUT)
    info = {"bdf": bdf, "bar0_size": size, "boot0": hex(boot0), "rom_window": hex(window), "carveout": hex(carve)}
    prom = bytearray()
    for i in range(0, PROM_SIZE, 4):
        prom += rd(PROM + i).to_bytes(4, "little")
    del rd
    del words
    m.close()
    os.close(fd)

    with open(os.path.join(a.outdir, f"prom-{bdf}.bin"), "wb") as fh:
        fh.write(prom)
    info["prom_sha256"] = hashlib.sha256(prom).hexdigest()
    info["prom_all_ff"] = prom.count(0xFF) == len(prom)
    if info["prom_all_ff"]:
        print("!! PROM window reads all 0xFF: dump is useless (GPU not initialised / window disabled)", file=sys.stderr)

    off = ((carve >> 8) & 0xFFF) << 12
    sz = ((carve >> 20) & 0xFFF) << 12
    woff = (window & 0xFFF) << 8
    info.update(inforom_flash_offset=hex(off), inforom_size=hex(sz), window_offset=hex(woff))
    ifr = bytes(prom[off - woff: off - woff + sz])
    with open(os.path.join(a.outdir, f"inforom-{bdf}.bin"), "wb") as fh:
        fh.write(ifr)
    info["inforom_magic"] = ifr[:4].decode("latin1")
    info["inforom_version"] = int.from_bytes(ifr[4:8], "little")

    objs = collections.defaultdict(lambda: {"live": 0, "obsolete": 0, "bad_checksum": 0, "newest_version": None, "sizes": set()})
    erased = 0
    for b in range(BLOCK, len(ifr), BLOCK):
        blk = ifr[b:b + BLOCK]
        flags, name = blk[0], blk[1:4]
        if blk == b"\xff" * BLOCK:
            erased += 1
            continue
        try:
            tag = name.decode("ascii")
        except UnicodeDecodeError:
            continue
        if not tag.isalnum():
            continue
        o = objs[tag]
        o["sizes"].add(blk[6])
        if (flags & 1) or not (flags & 2):
            o["obsolete"] += 1
            continue
        if not (flags & 8) and sum(blk) & 0xFF:
            o["bad_checksum"] += 1
            continue
        o["live"] += 1
        if o["newest_version"] is None or blk[7] > o["newest_version"]:
            o["newest_version"] = blk[7]
    info["inforom_blocks_erased"] = erased
    info["objects"] = {k: {**v, "sizes": sorted(v["sizes"])} for k, v in sorted(objs.items())}
    with open(os.path.join(a.outdir, f"summary-{bdf}.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps({k: info[k] for k in info if k != "objects"}))
    print(f"next: python3 tools/parse_vbios_power_tables.py --summary {os.path.join(a.outdir, f'prom-{bdf}.bin')}")


if __name__ == "__main__":
    main()
