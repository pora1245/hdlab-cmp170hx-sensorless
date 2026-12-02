#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read a HALTED GA100 PMU falcon's TRACEPC ring (the PC history right before it halted).

The 7 hex words the kernel prints with NVIDIA Xid 62 ("PMU halted") are the halt PC followed by this
trace ring, e.g.  Xid 62: 00021459 00020f55 0001d33e 0001ce62 00001ce8 0001dab6 00000011
Reading TRACEPC from the stopped falcon lets you match a live card against a logged Xid payload, and
compare failure signatures across boots/cards (see README, "Xid 62 signatures").

What it touches: BAR0 is mapped read/write because selecting a TRACEPC slot requires writing the TRACEIDX
selector register (falcon base + 0x148). The original TRACEIDX value is restored afterwards. Nothing else is
written. The script REFUSES to run if the falcon is not halted (CPUCTL bit 4), so a running PMU is never
disturbed. Needs root.

Usage:
  sudo python3 diag/pmu_trace.py 0000:e1:00.0            # PMU falcon at 0x10a000
  sudo python3 diag/pmu_trace.py 0000:e1:00.0 --base 0x10a000
"""
import argparse
import ctypes
import mmap
import os
import sys

REGS = [(0x008, "IRQSTAT"), (0x040, "MAILBOX0"), (0x044, "MAILBOX1"), (0x0D8, "0x0d8"), (0x138, "0x138"),
        (0x140, "0x140"), (0x144, "0x144"), (0x15C, "0x15c")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bdf", help="PCI address, e.g. 0000:e1:00.0")
    ap.add_argument("--base", default="0x10a000", help="falcon base in BAR0 (PMU = 0x10a000)")
    a = ap.parse_args()
    bdf = a.bdf.lower() if a.bdf.count(":") == 2 else "0000:" + a.bdf.lower()
    base = int(a.base, 16)
    fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource0", os.O_RDWR | os.O_SYNC)
    size = os.fstat(fd).st_size
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    w = (ctypes.c_uint32 * (size // 4)).from_buffer(m)
    R = lambda o: w[(base + o) // 4]
    try:
        cpuctl = R(0x100)
        print(f"{bdf} falcon@{base:#x} CPUCTL={cpuctl:#x} halted={bool(cpuctl & 0x10)}")
        if not cpuctl & 0x10:
            print("not halted: refusing to touch TRACEIDX (nothing to read; the PMU is running)")
            return 1
        for o, n in REGS:
            print(f"  {n:9s} {R(o):#010x}")
        ti = R(0x148)
        cnt, mx = (ti >> 24) & 0xFF, (ti >> 16) & 0xFF
        print(f"TRACEIDX={ti:#x} count={cnt} maxidx={mx}")
        pcs = []
        try:
            for i in range(cnt):
                w[(base + 0x148) // 4] = (ti & ~0xFF) | i
                pcs.append(R(0x14C))
        finally:
            w[(base + 0x148) // 4] = ti                   # restore selector
        print("TRACEPC (index 0 = newest):", " ".join(f"{p:#07x}" for p in pcs))
        print("as Xid-62-style words      :", " ".join(f"{p:08x}" for p in pcs))
        print("compare with: journalctl -k | grep 'Xid' | grep ' 62,'")
        return 0
    finally:
        del R
        del w
        m.close()
        os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
