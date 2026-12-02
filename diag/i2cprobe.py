#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Probe the INA3221 power monitor on a CMP 170HX's I2C port 2 from the host (read-only SMBus word reads).

For address 0x40 (and the other three INA3221 strap addresses 0x41..0x43) it reads
  0xFE manufacturer ID  -> 0x5449 ("TI")         0xFF die ID -> 0x3220 (INA3221)
  0x02/0x04/0x06 bus voltage ch1..3 (8 mV/LSB)  -> ~12.16-12.19 V on a healthy card (12 V input rails)
  0x01/0x03/0x05 shunt voltage ch1..3 (40 uV/LSB) -> a few mV at idle
A healthy card answers 0x40 with TI/0x3220 and ~12.17 V on every read. A card with the dead-sensor-bus fault
either does not answer at all, or ACKs the address but returns 0xFFFF (SDA stuck high), e.g. 0/20 reads OK.

Only reads registers; never writes the configuration register. Needs root + `modprobe i2c-dev`, and the GPU
must be initialised (booted with the sensor bypass if its INA3221 halts the PMU).

Usage:
  sudo python3 diag/i2cprobe.py --bus e1 --repeat 20
"""
import argparse
import ctypes
import fcntl
import glob
import os
import re
import sys

I2C_SLAVE_FORCE, I2C_SMBUS = 0x0706, 0x0720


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


def read_word(fd, addr, reg):
    fcntl.ioctl(fd, I2C_SLAVE_FORCE, addr)
    d = SmbusData()
    fcntl.ioctl(fd, I2C_SMBUS, SmbusArgs(1, reg, 3, ctypes.pointer(d)))           # read, word-data
    v = d.word
    return ((v & 0xFF) << 8) | (v >> 8)                                            # INA3221 is big-endian


def s16(x):
    return x - 65536 if x > 32767 else x


def probe(fd, addr):
    mfr, die = read_word(fd, addr, 0xFE), read_word(fd, addr, 0xFF)
    vbus = [(read_word(fd, addr, r) >> 3) * 8 / 1000 for r in (2, 4, 6)]
    shunt = [(s16(read_word(fd, addr, r)) >> 3) * 40 for r in (1, 3, 5)]
    return mfr, die, vbus, shunt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bus", action="append", help="PCI bus of the GPU (hex, e.g. e1); repeatable")
    g.add_argument("--all", action="store_true", help="every 'NVIDIA i2c adapter 2'")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--addr", default="0x40,0x41,0x42,0x43")
    a = ap.parse_args()
    want = None if a.all else {pci_bus(b) for b in a.bus}
    addrs = [int(x, 16) for x in a.addr.split(",")]
    found = adapters()
    if not found:
        sys.exit("no 'NVIDIA i2c adapter 2' found: is i2c-dev loaded and the GPU initialised?")
    rc = 0
    for bus, pci in found:
        if want is not None and pci not in want:
            continue
        fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
        try:
            good = 0
            for i in range(a.repeat):
                out = []
                for addr in addrs:
                    try:
                        mfr, die, vbus, shunt = probe(fd, addr)
                        ok = mfr == 0x5449 and die == 0x3220
                        good += ok and addr == 0x40
                        out.append(f"0x{addr:02x}: mfr=0x{mfr:04x} die=0x{die:04x} bus_V={vbus} shunt_uV={shunt}"
                                   + ("" if ok else "  !! not an INA3221 answer (0xFFFF = stuck-high data)"))
                    except OSError as e:
                        out.append(f"0x{addr:02x}: no answer ({e.strerror})")
                print(f"{pci}:00.0 #{i + 1} | " + " ; ".join(out))
            print(f"{pci}:00.0 INA3221@0x40 valid reads: {good}/{a.repeat}")
            rc = rc or (0 if good == a.repeat else 1)
        finally:
            os.close(fd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
