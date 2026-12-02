#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only NVIDIA Xid 62 / "PMU halted" triage for CMP 170HX (GA100): PMU state + PMGR I2C port registers.

For each PCI device it maps BAR0 READ-ONLY and prints
  * PMU falcon CPUCTL (0x10a100): bit 4 set = the PMU has HALTED (what the kernel reports as Xid 62)
  * PMGR I2C controller ports 0..3 (0xd000 + port*0x20): cntl / addr / timing / data of the LAST transaction

The dead-INA3221 signature (seen on every failing card, never on healthy cards in ~4,300 samples):
    PMU CPUCTL bit4 set (e.g. 0x50)  AND  port 2 cntl = 0x200000b0 (bit 29 only = NACK)  AND  addr low byte 0x40
    -> the PMU addressed the INA3221 power monitor (7-bit 0x40) on I2C port 2 (= the board's I2CC bus) and got
       no ACK; it halts, the driver logs Xid 62 and later "RmInitAdapter failed (0x62:0x40:2130)".
Healthy card: PMU running (0x40/0x60), port 2 cntl 0x000000b0 (idle) or 0xe00000b0 (in flight), addr 0x3040.

Works while the driver is loaded (even with the GPU "fallen off" NVML), no writes, no driver interaction.
Needs root (BAR0 resource0 access).

Usage:
  sudo python3 diag/i2creg.py 0000:e1:00.0 0000:81:00.0
  sudo python3 diag/i2creg.py 0000:81:00.0 --samples 2000 --interval 0.002   # port-2 state histogram
"""
import argparse
import collections
import mmap
import os
import sys
import time

PMU_CPUCTL = 0x10A100
I2C_BASE, I2C_STRIDE = 0xD000, 0x20
NACK_CNTL = 0x200000B0
INA3221_ADDR = 0x40


class Bar0:
    def __init__(self, bdf):
        self.fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource0", os.O_RDONLY | os.O_SYNC)
        self.m = mmap.mmap(self.fd, 0x200000, mmap.MAP_SHARED, mmap.PROT_READ)

    def rd(self, off):
        return int.from_bytes(self.m[off:off + 4], "little")

    def close(self):
        self.m.close()
        os.close(self.fd)


def norm(bdf):
    b = bdf.strip().lower()
    return "0000:" + b if b.count(":") == 1 else b


def snapshot(bar):
    ports = []
    for p in range(4):
        b = I2C_BASE + p * I2C_STRIDE
        ports.append(dict(port=p, cntl=bar.rd(b), addr=bar.rd(b + 4), tim=bar.rd(b + 8), data=bar.rd(b + 0xC)))
    return bar.rd(PMU_CPUCTL), ports


def verdict(cpuctl, p2):
    halted = bool(cpuctl & 0x10)
    nack = p2["cntl"] == NACK_CNTL and (p2["addr"] & 0xFF) == INA3221_ADDR
    if halted and nack:
        return "XID62-INA3221: PMU halted after an I2C NACK from the INA3221 (port 2, addr 0x40) -> sensor-bus fault"
    if halted:
        return "PMU HALTED, but port 2 does not show the INA3221 NACK signature -> different Xid 62 cause"
    if nack:
        return "PMU running but last port-2 transaction was a NACK from 0x40 -> marginal sensor bus, watch closely"
    return "OK: PMU running, no INA3221 NACK on port 2"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bdf", nargs="+", help="PCI address(es), e.g. 0000:e1:00.0")
    ap.add_argument("--samples", type=int, default=1, help="sample port 2 repeatedly and print a state histogram")
    ap.add_argument("--interval", type=float, default=0.002)
    a = ap.parse_args()
    rc = 0
    for bdf in map(norm, a.bdf):
        try:
            bar = Bar0(bdf)
        except OSError as e:
            print(f"{bdf}: cannot map BAR0 ({e.strerror}); run as root, check the BDF")
            rc = 2
            continue
        cpuctl, ports = snapshot(bar)
        print(f"{bdf}  PMU_CPUCTL={cpuctl:#x} ({'HALTED' if cpuctl & 0x10 else 'running'})")
        for p in ports:
            mark = "   <-- NACK @0x40 (INA3221)" if p["port"] == 2 and p["cntl"] == NACK_CNTL and (p["addr"] & 0xFF) == INA3221_ADDR else ""
            print(f"    port{p['port']} cntl={p['cntl']:08x} addr={p['addr']:08x} tim={p['tim']:08x} data={p['data']:08x}{mark}")
        v = verdict(cpuctl, ports[2])
        print("  verdict:", v)
        if v.startswith(("XID62", "PMU HALTED")):
            rc = max(rc, 1)
        if a.samples > 1:
            hist = collections.Counter()
            for _ in range(a.samples):
                hist[bar.rd(I2C_BASE + 2 * I2C_STRIDE)] += 1
                time.sleep(a.interval)
            print(f"  port2 cntl histogram over {a.samples} samples:",
                  ", ".join(f"{k:#010x}: {v} ({100.0 * v / a.samples:.1f}%)" for k, v in hist.most_common()))
            if hist.get(NACK_CNTL):
                print("  !! 0x200000b0 (NACK) observed - never seen on a healthy card")
        bar.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
