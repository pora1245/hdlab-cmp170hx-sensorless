#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Scan a CMP 170HX's I2C port 2 (the board's I2CC bus) from the HOST via i2c-dev and list responders.

The nvidia open kernel module exposes each GPU's PMGR I2C ports as Linux adapters named
"NVIDIA i2c adapter <port> at <bus>:00.0". Port 2 carries the VRM controller and the INA3221 power monitor:
    healthy card : 0x23 0x24 0x25 0x26 0x40   (0x25 = MP2888B NVVDD VRM, 0x40 = INA3221) -- every time
    failing card : nothing at all (whole bus dead), or addresses ACK but data reads 0xFF (stuck-high SDA)
This is how a dead SENSOR CHIP (only 0x40 missing) is told apart from a dead BUS (everything missing):
on all failing cards we saw, the bus was the problem (solder/flux at the VFI tap point), not the chip.

Only useful when the GPU is initialised (i.e. booted with the sensor bypass if its INA3221 kills the PMU).
Each address gets one SMBus "receive byte" (a read, no writes). Needs root and `modprobe i2c-dev`.
The PMU firmware also uses this bus; a host scan is harmless in practice but do it on an idle GPU.

Usage:
  sudo modprobe i2c-dev
  sudo python3 diag/i2cscan.py --bus e1            # one card (PCI bus number, hex)
  sudo python3 diag/i2cscan.py --all --repeat 5    # every NVIDIA adapter 2, five passes
"""
import argparse
import ctypes
import fcntl
import glob
import os
import re
import sys

I2C_SLAVE_FORCE, I2C_SMBUS = 0x0706, 0x0720
EXPECTED = ["0x23", "0x24", "0x25", "0x26", "0x40"]


class SmbusData(ctypes.Union):
    _fields_ = [("byte", ctypes.c_ubyte), ("word", ctypes.c_ushort), ("block", ctypes.c_ubyte * 34)]


class SmbusArgs(ctypes.Structure):
    _fields_ = [("rw", ctypes.c_ubyte), ("cmd", ctypes.c_ubyte), ("size", ctypes.c_uint), ("data", ctypes.POINTER(SmbusData))]


def pci_bus(s):
    """'e1', 'e1:00.0' or '0000:e1:00.0' -> 'e1'."""
    s = s.strip().lower()
    return s.split(":")[-2] if ":" in s else s


def adapters(port=2):
    out = []
    for p in sorted(glob.glob("/sys/bus/i2c/devices/i2c-*")):
        try:
            n = open(p + "/name").read().strip()
        except OSError:
            continue
        m = re.match(r"NVIDIA i2c adapter %d at ([0-9a-f]{2}):00\.0" % port, n)
        if m:
            out.append((int(p.rsplit("-", 1)[1]), m.group(1)))
    return out


def scan(bus):
    fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
    hit = []
    try:
        for addr in range(0x08, 0x78):
            try:
                fcntl.ioctl(fd, I2C_SLAVE_FORCE, addr)
                d = SmbusData()
                fcntl.ioctl(fd, I2C_SMBUS, SmbusArgs(1, 0, 1, ctypes.pointer(d)))     # read, receive-byte
                hit.append("0x%02x" % addr)
            except OSError:
                pass
    finally:
        os.close(fd)
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bus", action="append", help="PCI bus of the GPU (hex, e.g. e1); repeatable")
    g.add_argument("--all", action="store_true", help="every 'NVIDIA i2c adapter 2' (all NVIDIA GPUs!)")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    found = adapters()
    if not found:
        sys.exit("no 'NVIDIA i2c adapter 2' found: is i2c-dev loaded and the GPU initialised?")
    want = None if a.all else {pci_bus(b) for b in a.bus}
    rc = 0
    for bus, pci in found:
        if want is not None and pci not in want:
            continue
        for i in range(a.repeat):
            hit = scan(bus)
            ok = hit == EXPECTED
            print(f"{pci}:00.0 (i2c-{bus}) pass {i + 1}: port2 responders {hit}  "
                  + ("OK" if ok else f"!! expected {EXPECTED}" + (" -> WHOLE BUS DEAD" if not hit else "")))
            rc = rc or (0 if ok else 1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
