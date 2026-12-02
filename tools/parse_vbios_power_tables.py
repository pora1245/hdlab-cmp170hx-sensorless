#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only parser for NVIDIA GA100 (CMP 170HX / A100-class) VBIOS power tables.

Input is the 1 MiB PROM dump written by tools/prom_dump.py (or any dump that contains the VBIOS image).
Nothing is written anywhere; the dump is only read.

What it decodes (all offsets are *image-relative*, i.e. relative to the first valid NVIDIA 0x55AA/PCIR
ROM header inside the dump -- that is also the offset space used by romOverride entries):

  * BIT header and tokens; VBIOS version from BIT 'B' (e.g. 92.00.6D.00.0A)
  * BIT 'P' (performance/power) token v2 table pointers:
      +0x00 performance (P-state) table      -> P-state entries (id 0x0f = P0, 0x07 = P8, 0xff = unused)
      +0x28 power DEVICE table              -> sensor devices (class 0x01 = INA3221 on CMP 170HX)
      +0x2C power POLICY table              -> policy rows (TGP, rail power, connector current, NVVDD ...)
      +0x3C power CHANNEL table + relations -> channels (class 1 = sensor rail, 2 = sum, 3 = estimated)
  * the "extended image" checksum region used by romOverride (sum of bytes must be 0 mod 256)

Usage:
  python3 tools/parse_vbios_power_tables.py prom-0000:e1:00.0.bin            # JSON to stdout
  python3 tools/parse_vbios_power_tables.py prom.bin --summary                # short human table

The module is also imported by tools/build_vbios_overrides.py.
"""
import argparse
import json
import struct
import sys

PERF_PTR, PWR_DEVICE_PTR, PWR_POLICY_PTR, PWR_CHANNEL_PTR = 0x00, 0x28, 0x2C, 0x3C

# Known layout facts for the CMP 170HX VBIOS family this project was verified on.
# ext_range: image-relative [start, end) of the region whose byte sum must be 0 (checksum byte = end-1).
KNOWN_VBIOS = {
    "92.00.6D.00.0A": dict(ext_range=(0x26000, 0x41A00)),
}


class VbiosError(Exception):
    pass


def find_image_base(blob):
    """Offset of the first 0x55AA ROM header whose PCIR structure has vendor 0x10DE."""
    pos = 0
    while True:
        pos = blob.find(b"\x55\xaa", pos)
        if pos < 0 or pos + 0x1A > len(blob):
            raise VbiosError("no NVIDIA PCI expansion ROM header (55AA + PCIR, vendor 10DE) found")
        pc = struct.unpack_from("<H", blob, pos + 0x18)[0]
        if blob[pos + pc:pos + pc + 4] == b"PCIR" and struct.unpack_from("<H", blob, pos + pc + 4)[0] == 0x10DE:
            return pos
        pos += 1


def parse_bit(img):
    bit = img.find(b"\xff\xb8BIT\x00")
    if bit < 0:
        raise VbiosError("BIT header not found")
    _ver, hs, ts, tc = struct.unpack_from("<HBBB", img, bit + 6)
    tokens = {}
    for i in range(tc):
        o = bit + hs + i * ts
        tid, tver, size, ptr = struct.unpack_from("<BBHH", img, o)
        key = chr(tid) if 32 < tid < 127 else hex(tid)
        tokens[key] = dict(id=tid, version=tver, size=size, ptr=ptr)
    return bit, tokens


def bios_version(img, tokens):
    """(dotted string, 5 header bytes) from BIT 'B': u32 version (LE) + u8 OEM version."""
    b = tokens.get("B")
    if not b:
        raise VbiosError("BIT 'B' (BIOSDATA) token missing")
    v = struct.unpack_from("<I", img, b["ptr"])[0]
    oem = img[b["ptr"] + 4]
    raw = bytes(((v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF, oem))
    return ".".join("%02X" % x for x in raw), raw


def p_table(img, tokens, off):
    p = tokens.get("P")
    if not p or p["version"] != 2:
        raise VbiosError("BIT 'P' token v2 missing (only the v2 layout is supported)")
    return struct.unpack_from("<I", img, p["ptr"] + off)[0]


def perf_table(img, tokens):
    t = p_table(img, tokens, PERF_PTR)
    ver, hs, bes, n, ces, cec = img[t:t + 6]
    es = bes + ces * cec
    entries = []
    for i in range(n):
        o = t + hs + i * es
        e = img[o:o + es]
        clocks = [e[bes + k * ces: bes + (k + 1) * ces] for k in range(cec)]
        entries.append(dict(i=i, at=o, pstate_id=e[0], raw=e.hex(),
                            clocks=[dict(raw=c.hex(), nom_mhz=struct.unpack_from("<H", c, 0)[0] & 0x3FFF,
                                         min_mhz=struct.unpack_from("<H", c, 2)[0] & 0x3FFF,
                                         min_flags=struct.unpack_from("<H", c, 2)[0] >> 14) for c in clocks]))
    return dict(at=t, version=ver, header=hs, base_entry=bes, count=n, clock_entry=ces, clock_count=cec,
                entry=es, entries=entries)


def device_table(img, tokens):
    t = p_table(img, tokens, PWR_DEVICE_PTR)
    ver, hs, es, n = img[t:t + 4]
    ents = [dict(i=i, at=t + hs + i * es, cls=img[t + hs + i * es], raw=img[t + hs + i * es:t + hs + (i + 1) * es].hex())
            for i in range(n)]
    return dict(at=t, version=ver, header=hs, entry=es, count=n, entries=ents)


def channel_table(img, tokens):
    t = p_table(img, tokens, PWR_CHANNEL_PTR)
    ver, hs, es, n, rsz, rcnt = img[t:t + 6]
    rbase = t + hs + es * n
    rels = [img[rbase + rsz * i: rbase + rsz * (i + 1)] for i in range(rcnt)]
    chans = []
    for i in range(n):
        o = t + hs + es * i
        e = img[o:o + es]
        c = dict(i=i, at=o, cls=e[0], rail=e[1], dev_index=e[14], provider=e[15], raw=e.hex())
        if e[0] == 2:                               # summation channel: relation index range [e14, e15]
            a, b = e[14], e[15]
            c["sum_of"] = ([(r[1], round(struct.unpack_from("<i", r, 2)[0] / 4096, 4)) for r in rels[a:b + 1]]
                           if b < rcnt else "bad-relation-range")
        chans.append(c)
    return dict(at=t, version=ver, header=hs, entry=es, count=n, rel_size=rsz, rel_count=rcnt, channels=chans)


def policy_table(img, tokens):
    t = p_table(img, tokens, PWR_POLICY_PTR)
    ver, hs, es, n = img[t:t + 4]
    hdr = img[t:t + hs]
    rows = []
    for i in range(n):
        o = t + hs + es * i
        lo, de, hi = struct.unpack_from("<III", img, o + 2)
        rows.append(dict(i=i, at=o, byte0=img[o], type=img[o] & 0x0F, unit="mA" if img[o] & 0x10 else "mW",
                         channel=img[o + 1], min=lo, default=de, max=hi, raw=img[o:o + es].hex()))
    return dict(at=t, version=ver, header=hs, entry=es, count=n, header_hex=hdr.hex(),
                tgp_index=hdr[10] if hs > 10 else None, rows=rows)


def ext_range(img, version, override=None):
    """Checksum region (image-relative). Validated: the unmodified region must sum to 0 mod 256."""
    if override:
        lo, hi = override
    elif version in KNOWN_VBIOS:
        lo, hi = KNOWN_VBIOS[version]["ext_range"]
    else:
        raise VbiosError(f"unknown VBIOS {version}: pass --ext-range START:END after verifying it yourself")
    if hi > len(img) or sum(img[lo:hi]) % 256 != 0:
        raise VbiosError(f"extended-image checksum region {lo:#x}..{hi:#x} does not sum to 0 in this dump "
                         "(wrong VBIOS, wrong image base, or a corrupted/patched dump)")
    return lo, hi


def load_image(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    base = find_image_base(blob)
    return blob, base, blob[base:]


def parse(path):
    blob, base, img = load_image(path)
    bit, tokens = parse_bit(img)
    ver, raw = bios_version(img, tokens)
    out = dict(file_size=len(blob), image_base=hex(base), bit=hex(bit), vbios_version=ver, override_header=raw.hex(),
               tokens={k: dict(version=v["version"], size=v["size"], ptr=hex(v["ptr"])) for k, v in tokens.items()})
    try:
        lo, hi = ext_range(img, ver)
        out["ext_checksum_region"] = dict(start=hex(lo), end=hex(hi), checksum_byte=hex(hi - 1), ok=True)
    except VbiosError as e:
        out["ext_checksum_region"] = dict(ok=False, error=str(e))
    perf = perf_table(img, tokens)
    dev = device_table(img, tokens)
    ch = channel_table(img, tokens)
    pol = policy_table(img, tokens)
    hexify = lambda d: {k: (hex(v) if k == "at" else v) for k, v in d.items()}
    out["perf_table"] = dict({k: (hex(v) if k == "at" else v) for k, v in perf.items() if k != "entries"},
                             entries=[dict(hexify(e), clocks=e["clocks"]) for e in perf["entries"]])
    out["power_device_table"] = dict({k: (hex(v) if k == "at" else v) for k, v in dev.items() if k != "entries"},
                                     entries=[hexify(e) for e in dev["entries"]])
    out["power_channel_table"] = dict({k: (hex(v) if k == "at" else v) for k, v in ch.items() if k != "channels"},
                                      channels=[hexify(c) for c in ch["channels"] if c["cls"] or c["rail"]])
    out["power_policy_table"] = dict({k: (hex(v) if k == "at" else v) for k, v in pol.items() if k != "rows"},
                                     rows=[hexify(r) for r in pol["rows"]])
    return out


def summary(d):
    print(f"VBIOS {d['vbios_version']}  image base {d['image_base']}  romOverride header {d['override_header']}")
    e = d["ext_checksum_region"]
    print("checksum region:", f"{e['start']}..{e['end']} (byte {e['checksum_byte']}) OK" if e["ok"] else e["error"])
    print("\npower devices:")
    for x in d["power_device_table"]["entries"]:
        print(f"  [{x['i']}] @{x['at']} class={x['cls']:#04x}" + ("  <- INA3221 (enabled)" if x["cls"] == 1 else ""))
    print("\npower channels (non-empty):")
    for c in d["power_channel_table"]["channels"]:
        extra = f" sum_of={c['sum_of']}" if "sum_of" in c else (f" dev={c['dev_index']} provider={c['provider']}" if c["cls"] == 1 else "")
        print(f"  ch{c['i']:<2} @{c['at']} class={c['cls']} rail={c['rail']:#04x}{extra}")
    print("\npower policy rows (type 0 = disabled):")
    tgp = d["power_policy_table"]["tgp_index"]
    for r in d["power_policy_table"]["rows"]:
        if r["type"] or r["max"]:
            unit = "A" if r["unit"] == "mA" else "W"
            print(f"  row{r['i']:<2} @{r['at']} type={r['type']} ch={r['channel']:<2} "
                  f"min/def/max = {r['min']/1000:g}/{r['default']/1000:g}/{r['max']/1000:g} {unit}"
                  + ("   <- TGP (never disable)" if r["i"] == tgp else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prom", help="PROM/VBIOS dump (e.g. prom-0000:e1:00.0.bin from tools/prom_dump.py)")
    ap.add_argument("--summary", action="store_true", help="short human-readable summary instead of JSON")
    a = ap.parse_args()
    try:
        d = parse(a.prom)
    except VbiosError as e:
        sys.exit(f"error: {e}")
    if a.summary:
        summary(d)
    else:
        print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
