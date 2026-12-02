#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build VBIOS romOverride files for NVIDIA CMP 170HX (GA100) cards from YOUR OWN card's PROM dump.

No VBIOS bytes ship with this project. Every override is derived deterministically from the dump you pass
in (tools/prom_dump.py), checked against the expected original bytes, and re-checksummed.

Two bundles are produced:

  healthy/      ecc, p8, chk-p8
                The same three entries gpu-unlock delivers for a normal unlocked card:
                  ecc     1-byte flag at BIT 'i' + 0x43 (0x00 -> 0x01), outside the checksummed region
                  p8      P-state table entry 0 (unused, id 0xff) <- copy of the P0 entry re-tagged as P8 (id 0x07)
                          with the min-clock field of the programmable clock domains lowered to 135 MHz
                  chk-p8  checksum byte for that image

  candidate-k/  ecc, e1-pwrdev, e1-pwrch, J1, J2, J3, K-chk          ("Candidate K" sensorless bundle)
                For a card whose INA3221 (PMU I2C port 2, addr 0x40) is dead -> Xid 62 / "PMU halted" /
                RmInitAdapter failed (0x62:0x40:2130). (The "e1-" prefix is historical: the first card it
                was built for sat on PCI bus e1.)
                  e1-pwrdev  power DEVICE entry of the INA3221 (class 0x01) -> class 0x00 (PMU stops polling it)
                  e1-pwrch   its sensor channels (class 1) -> class 3 "estimated", sensor fields cleared
                  J1, J2, J3 power POLICY rows 3,4,5 (rail power) and 8,9 (connector current) -> type 0,
                             split so that every entry payload is <= 75 bytes. This is what lifts the
                             "SW Power Cap" (reason 0x4) 210 MHz lock caused by the bypass alone.
                  K-chk      checksum byte for that image
                Kept on purpose: row 2 TGP (disabling it makes GSP_INIT fail with 0x40), row 13 NVVDD 270 A,
                thermal policies. P8 is NOT part of Candidate K.

  99-cmp170hx-sensorless.conf    modprobe.d snippet (NVreg_RegistryBinaryFilePerDevice) that hands the
                                 bundles to the nvidia module per PCI device, plus SHA256SUMS + manifest.json.

romOverride entry format (verified on hardware):
  5 B VBIOS version (92 00 6D 00 0A for 92.00.6D.00.0A) + 3 B image offset (LE) + 2 B length (BE) + data
Rules (verified on hardware): an entry with more than 75 data bytes is SILENTLY IGNORED; the sum of the
extended image (0x26000..0x41a00 on 92.00.6D.00.0A) must be 0 mod 256, fixed via its last byte.

!!! SAFETY: candidate-k blinds the card's own power protection (nvidia-smi reads a dummy ~1.55 W, TGP is
!!! computed from estimates). NEVER boot it without governor/cmp_sensorless_governor.py running and ordered
!!! before any GPU workload. See README "Risks".

Usage:
  sudo python3 tools/prom_dump.py 0000:e1:00.0 ./dump            # read-only BAR0 dump of your card
  python3 tools/build_vbios_overrides.py --prom ./dump/prom-0000:e1:00.0.bin --out ./overrides \\
      --sensorless 0000:e1:00.0 --healthy 0000:81:00.0,0000:a1:00.0,0000:c1:00.0
  sudo cp -r ./overrides/healthy ./overrides/candidate-k /lib/firmware/nvidia/cmp170hx-sensorless/
  sudo cp ./overrides/99-cmp170hx-sensorless.conf /etc/modprobe.d/     # ONLY after the governor is installed
"""
import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_vbios_power_tables as pv  # noqa: E402

MAX_ENTRY_DATA = 75                      # bytes; larger romOverride entries are silently ignored by the loader
P0_ID, P8_ID, UNUSED_ID = 0x0F, 0x07, 0xFF
INA3221_CLASS = 0x01
SENSOR_CHANNEL_CLASS, ESTIMATED_CHANNEL_CLASS = 1, 3
CANDIDATE_K_ROWS = (3, 4, 5, 8, 9)       # rail power (3-5) + connector current (8-9)
NEVER_DISABLE = {2: "TGP (GSP_INIT fails with 0x40)", 13: "NVVDD current 270 A (last VRM-side protection)"}

# Pinned, verified facts per VBIOS version. Other versions: refuse unless --force (then verify by hand!).
PROFILES = {
    "92.00.6D.00.0A": dict(ecc_bit_i_offset=0x43, p8_clock_domains=(0, 1, 3, 5, 9), p8_min_mhz=135,
                           pwrdev_index=1, policy_count=20),
}


class BuildError(Exception):
    pass


def entry(header, off, data):
    if len(data) > MAX_ENTRY_DATA:
        raise BuildError(f"entry @{off:#x} has {len(data)} data bytes > {MAX_ENTRY_DATA} (would be silently ignored)")
    return header + bytes((off & 0xFF, (off >> 8) & 0xFF, (off >> 16) & 0xFF)) + len(data).to_bytes(2, "big") + bytes(data)


def decode_entry(blob):
    off = blob[5] | blob[6] << 8 | blob[7] << 16
    ln = blob[8] << 8 | blob[9]
    return blob[:5], off, blob[10:10 + ln]


def checksum_entry(header, img, ext):
    lo, hi = ext
    chk = hi - 1
    im = bytearray(img)
    im[chk] = 0
    im[chk] = (-sum(im[lo:hi])) % 256
    assert sum(im[lo:hi]) % 256 == 0
    return entry(header, chk, bytes((im[chk],))), im


def apply(img, entries):
    im = bytearray(img)
    for e in entries:
        _, off, data = decode_entry(e)
        im[off:off + len(data)] = data
    return im


def group_rows(rows, row_at, es):
    """Greedy split of policy rows into romOverride entries whose region (first byte of first row .. first byte
    of last row) stays <= MAX_ENTRY_DATA. Consecutive 67-byte rows pair up (68 B); a third would need 135 B."""
    groups, cur = [], []
    for r in sorted(rows):
        if cur and row_at(r) - row_at(cur[0]) + 1 > MAX_ENTRY_DATA:
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    return groups


def build(prom_path, force=False, ext_override=None):
    blob, base, img = pv.load_image(prom_path)
    img = bytearray(img)
    bit, tokens = pv.parse_bit(img)
    version, header = pv.bios_version(img, tokens)
    prof = PROFILES.get(version)
    if prof is None:
        if not force:
            raise BuildError(f"VBIOS {version} is not a verified version ({', '.join(PROFILES)}); refusing. "
                             "Use --force only after checking every offset with parse_vbios_power_tables.py.")
        prof = PROFILES["92.00.6D.00.0A"]
    ext = pv.ext_range(img, version, ext_override)
    if not force and ext_override is None and version not in pv.KNOWN_VBIOS:
        raise BuildError("unknown checksum region")
    lo, hi = ext
    notes = []

    # ---- ecc: BIT 'i' + 0x43
    bi = tokens.get("i")
    if not bi or bi["size"] <= prof["ecc_bit_i_offset"]:
        raise BuildError("BIT 'i' token missing or too short for the ecc flag")
    ecc_off = bi["ptr"] + prof["ecc_bit_i_offset"]
    if img[ecc_off] not in (0x00, 0x01):
        raise BuildError(f"ecc flag @{ecc_off:#x} = {img[ecc_off]:#04x}, expected 0x00/0x01")
    if lo <= ecc_off < hi:
        raise BuildError("ecc flag unexpectedly inside the checksummed region")
    e_ecc = entry(header, ecc_off, b"\x01")

    # ---- p8: perf table entry 0 <- P0 entry re-tagged P8 with lowered min clocks
    perf = pv.perf_table(img, tokens)
    ents = perf["entries"]
    p0 = [e for e in ents if e["pstate_id"] == P0_ID]
    free = [e for e in ents if e["pstate_id"] == UNUSED_ID]
    if any(e["pstate_id"] == P8_ID for e in ents):
        raise BuildError("dump already has a P8 entry (is this an already-patched image?)")
    if not p0 or not free:
        raise BuildError("perf table has no P0 entry or no unused slot")
    src = bytearray(bytes.fromhex(p0[0]["raw"]))
    src[0] = P8_ID
    bes, ces = perf["base_entry"], perf["clock_entry"]
    for k in prof["p8_clock_domains"]:
        o = bes + k * ces + 2
        v = struct.unpack_from("<H", src, o)[0]
        if (v & 0x3FFF) <= prof["p8_min_mhz"]:
            raise BuildError(f"clock domain {k}: min {v & 0x3FFF} MHz already <= {prof['p8_min_mhz']}")
        struct.pack_into("<H", src, o, (v & 0xC000) | prof["p8_min_mhz"])
    e_p8 = entry(header, free[0]["at"], src)
    e_chk_p8, _ = checksum_entry(header, apply(img, [e_p8]), ext)

    # ---- candidate K: power device / channels / policy rows
    dev = pv.device_table(img, tokens)
    di = prof["pwrdev_index"]
    d = dev["entries"][di]
    if d["cls"] != INA3221_CLASS:
        raise BuildError(f"power device [{di}] class {d['cls']:#04x}, expected {INA3221_CLASS:#04x} (INA3221)")
    e_pwrdev = entry(header, d["at"], b"\x00")

    ch = pv.channel_table(img, tokens)
    sens = [c for c in ch["channels"] if c["cls"] == SENSOR_CHANNEL_CLASS and c["dev_index"] == di]
    if not sens:
        raise BuildError(f"no class-1 channels on power device {di}")
    idx = [c["i"] for c in sens]
    if idx != list(range(idx[0], idx[-1] + 1)):
        raise BuildError(f"sensor channels {idx} are not contiguous")
    c0, c1 = sens[0]["at"], sens[-1]["at"] + ch["entry"]
    region = bytearray(img[c0:c1])
    for c in sens:
        o = c["at"] - c0
        region[o] = ESTIMATED_CHANNEL_CLASS      # class 1 (sensor) -> 3 (estimated)
        region[o + 6] = 0                        # sensor-specific field
        region[o + 14] = 0                       # device index
        region[o + 15] = 0                       # provider (INA3221 input) index
    e_pwrch = entry(header, c0, region)
    notes.append(f"sensor channels {idx} on device {di} -> estimated")

    pol = pv.policy_table(img, tokens)
    if pol["count"] != prof["policy_count"]:
        raise BuildError(f"policy table has {pol['count']} rows, expected {prof['policy_count']}")
    for r in CANDIDATE_K_ROWS:
        if r in NEVER_DISABLE:
            raise BuildError(f"refusing to disable row {r}: {NEVER_DISABLE[r]}")
        if pol["rows"][r]["type"] == 0:
            raise BuildError(f"policy row {r} already disabled (already-patched image?)")
    row_at = lambda i: pol["rows"][i]["at"]
    work = apply(img, [e_pwrdev, e_pwrch])
    for r in CANDIDATE_K_ROWS:
        work[row_at(r)] &= 0xF0                 # type nibble -> 0 (disabled), unit flag kept
    j_entries = []
    for g in group_rows(CANDIDATE_K_ROWS, row_at, pol["entry"]):
        a, b = row_at(g[0]), row_at(g[-1]) + 1
        j_entries.append((g, entry(header, a, work[a:b])))
    if len(j_entries) != 3:
        raise BuildError(f"expected 3 policy entries (J1..J3), got {len(j_entries)}")
    e_kchk, final = checksum_entry(header, work, ext)
    for r, why in NEVER_DISABLE.items():
        assert final[row_at(r)] & 0x0F, f"row {r} ({why}) must stay enabled"

    healthy = [("ecc", e_ecc), ("p8", e_p8), ("chk-p8", e_chk_p8)]
    cand_k = [("ecc", e_ecc), ("e1-pwrdev", e_pwrdev), ("e1-pwrch", e_pwrch)] + \
             [(f"J{i + 1}", e) for i, (g, e) in enumerate(j_entries)] + [("K-chk", e_kchk)]
    # final self-verification: applying each bundle yields a checksum-valid image
    for name, bundle in (("healthy", healthy), ("candidate-k", cand_k)):
        im = apply(img, [e for _, e in bundle])
        if sum(im[lo:hi]) % 256 != 0:
            raise BuildError(f"{name}: checksum region does not sum to 0 after applying")
        for n, e in bundle:
            if len(decode_entry(e)[2]) > MAX_ENTRY_DATA:
                raise BuildError(f"{name}/{n} too large")
    info = dict(vbios_version=version, override_header=header.hex(), image_base=hex(base),
                prom_sha256=hashlib.sha256(blob).hexdigest(), ext_checksum_region=[hex(lo), hex(hi)],
                j_groups={f"J{i + 1}": g for i, (g, _) in enumerate(j_entries)}, notes=notes)
    return dict(healthy=healthy, **{"candidate-k": cand_k}), info


def norm(bdf):
    b = bdf.strip().lower()
    if b.count(":") == 1:
        b = "0000:" + b
    if len(b.split(":")[0]) == 8:
        b = b[4:]
    return b


def modprobe_conf(sensorless, healthy, subdir, bundles):
    lines = ["# /etc/modprobe.d/99-cmp170hx-sensorless.conf -- generated by tools/build_vbios_overrides.py",
             "# Per-device VBIOS romOverride entries (paths are relative to /lib/firmware/nvidia/).",
             "# !!! The candidate-k bundle disables the card's own power sensing. Install and ENABLE",
             "# !!! cmp-sensorless-governor.service (ordered before every GPU workload) BEFORE rebooting with this file.",
             "# If another tool (e.g. a gpu-unlock overrides service) also sets NVreg_RegistryBinaryFilePerDevice,",
             "# disable it: only one definition of the parameter takes effect."]
    parts = []
    for bdf in healthy:
        parts.append(f"pci={bdf}")
        parts += [f"romOverride{i:02d}={subdir}/healthy/{n}" for i, (n, _) in enumerate(bundles["healthy"])]
    for bdf in sensorless:
        parts.append(f"pci={bdf}")
        parts += [f"romOverride{i:02d}={subdir}/candidate-k/{n}" for i, (n, _) in enumerate(bundles["candidate-k"])]
    lines.append('options nvidia NVreg_RegistryBinaryFilePerDevice="' + ";".join(parts) + ';"')
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prom", required=True, help="PROM dump of the card (prom-<bdf>.bin from tools/prom_dump.py)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--sensorless", default="", help="comma list of BDFs that get the candidate-k bundle")
    ap.add_argument("--healthy", default="", help="comma list of BDFs that get the healthy bundle")
    ap.add_argument("--compare-prom", action="append", default=[],
                    help="PROM dump of another card that should share these files; must yield identical bytes")
    ap.add_argument("--firmware-subdir", default="cmp170hx-sensorless", help="dir under /lib/firmware/nvidia/")
    ap.add_argument("--ext-range", default="", help="START:END checksum region override (hex), unknown VBIOS only")
    ap.add_argument("--force", action="store_true", help="allow an unverified VBIOS version (expert use only)")
    a = ap.parse_args()
    ext = tuple(int(x, 16) for x in a.ext_range.split(":")) if a.ext_range else None
    try:
        bundles, info = build(a.prom, a.force, ext)
        for other in a.compare_prom:
            ob, oi = build(other, a.force, ext)
            for k in bundles:
                if [e for _, e in bundles[k]] != [e for _, e in ob[k]]:
                    raise BuildError(f"{other}: {k} bundle differs from {a.prom}; build per card instead")
            print(f"compare OK: {other} yields byte-identical bundles")
    except (BuildError, pv.VbiosError) as e:
        sys.exit(f"error: {e}")
    sums = []
    for k, bundle in bundles.items():
        d = os.path.join(a.out, k)
        os.makedirs(d, exist_ok=True)
        for n, e in bundle:
            with open(os.path.join(d, n), "wb") as fh:
                fh.write(e)
            _, off, data = decode_entry(e)
            h = hashlib.sha256(e).hexdigest()
            sums.append(f"{h}  {k}/{n}")
            print(f"{k:12s} {n:10s} {len(e):3d} B  @{off:#07x} len {len(data):2d}  sha256 {h[:16]}…  {e.hex()[:40]}…")
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(sums) + "\n")
    sensorless = [norm(b) for b in a.sensorless.split(",") if b.strip()]
    healthy = [norm(b) for b in a.healthy.split(",") if b.strip()]
    if set(sensorless) & set(healthy):
        sys.exit("error: a BDF cannot be both --sensorless and --healthy")
    if sensorless or healthy:
        conf = modprobe_conf(sensorless, healthy, a.firmware_subdir, bundles)
        with open(os.path.join(a.out, "99-cmp170hx-sensorless.conf"), "w") as fh:
            fh.write(conf)
        print(f"\nwrote {os.path.join(a.out, '99-cmp170hx-sensorless.conf')}")
    info.update(sensorless=sensorless, healthy=healthy, firmware_subdir=a.firmware_subdir,
                files={k: [n for n, _ in v] for k, v in bundles.items()})
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"VBIOS {info['vbios_version']}  checksum region {info['ext_checksum_region']}  J groups {info['j_groups']}")
    if sensorless:
        print("\n!!! candidate-k disables on-card power sensing: run the governor BEFORE any workload (see README).")


if __name__ == "__main__":
    main()
