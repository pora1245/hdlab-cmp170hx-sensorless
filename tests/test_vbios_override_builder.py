# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/build_vbios_overrides.py and tools/parse_vbios_power_tables.py.

No VBIOS ships with this repository, so the main tests run against a *synthetic* GA100-style image that
reproduces the table layout of VBIOS 92.00.6D.00.0A (BIT 'B'/'i'/'P' tokens, P-state, power device,
power channel and power policy tables, extended-image checksum). Random filler everywhere else.

Optional real-hardware check: point CMP_PROM_DUMP at your own 1 MiB PROM dump of a 92.00.6D.00.0A card
(tools/prom_dump.py) and the generated files are compared with the SHA-256 values of the override files
that were verified on real hardware:
    CMP_PROM_DUMP=./dump/prom-0000:e1:00.0.bin python3 -m unittest discover -s tests -v
"""
import hashlib
import os
import random
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_vbios_overrides as bvo  # noqa: E402
import parse_vbios_power_tables as pv  # noqa: E402

# SHA-256 of the override files generated from a real 92.00.6D.00.0A dump and verified on hardware.
REFERENCE_SHA256 = {
    "healthy/ecc": "0150ae1684182a4bbb5c2d5dedce1a99b0af7be8b8deae76b62ae8f71a742795",
    "healthy/p8": "cc5d51d4950bac87660980e12ab622eda70d9d5dfdbe615dfa78bbfd533858f3",
    "healthy/chk-p8": "a28a93f22c8e58e4f9228289aa428cc94c8b925b77f2b84a0aeef458bb377fe8",
    "candidate-k/ecc": "0150ae1684182a4bbb5c2d5dedce1a99b0af7be8b8deae76b62ae8f71a742795",
    "candidate-k/e1-pwrdev": "d95d8440f1148751a5c66d72a830354a3ce9b220e4b9ad9fa499b8b4576afa55",
    "candidate-k/e1-pwrch": "e13861f66a27482083adeb057bf0412f26e0be99002d068e28b5ffae0d11e775",
    "candidate-k/J1": "d8d77bfadd24937824bdf0fbb125267217456b7d2a1301900500665d7ffbce55",
    "candidate-k/J2": "4756e0cea5ebd9fa2d0e06edb33afcceb7305f19b8cb2cdd7e59a7bf314579ed",
    "candidate-k/J3": "08a759d3dd407ff8e225941119aff0ddad2e2af4c1c5be5a848ac69565381b72",
    "candidate-k/K-chk": "dbd2c56f29b73a3b5baa7dac19a62b5ef902b126ce81e73d315abd97feabb2b7",
}

# synthetic layout (image-relative), mirroring the real tables' positions
BASE = 0x5E00
EXT0, EXT1 = 0x26000, 0x41A00
BIT_AT, P_DATA, B_DATA, I_DATA = 0xB0, 0x1DA, 0x138, 0x2EC
PERF, PDEV, PCH, PPOL = 0x3E131, 0x3FCD7, 0x3FE36, 0x40189


def synthetic_prom(version=(0x92, 0x00, 0x6D, 0x00, 0x0A), seed=1):
    rnd = random.Random(seed)
    img = bytearray(rnd.getrandbits(8) for _ in range(0x60000))
    # ROM header + PCIR (vendor 10DE)
    img[0:2] = b"\x55\xaa"
    struct.pack_into("<H", img, 0x18, 0x70)
    img[0x70:0x74] = b"PCIR"
    struct.pack_into("<HH", img, 0x74, 0x10DE, 0x20C2)
    # BIT header: ver, header size 12, token size 6, 3 tokens
    img[BIT_AT:BIT_AT + 6] = b"\xff\xb8BIT\x00"
    struct.pack_into("<HBBB", img, BIT_AT + 6, 0x0100, 12, 6, 3)
    toks = [(ord("B"), 2, 37, B_DATA), (ord("i"), 2, 110, I_DATA), (ord("P"), 2, 232, P_DATA)]
    for k, (tid, ver, size, ptr) in enumerate(toks):
        struct.pack_into("<BBHH", img, BIT_AT + 12 + 6 * k, tid, ver, size, ptr)
    v = version
    struct.pack_into("<I", img, B_DATA, v[0] << 24 | v[1] << 16 | v[2] << 8 | v[3])
    img[B_DATA + 4] = v[4]
    img[I_DATA + 0x43] = 0x00                                  # ecc flag
    for off, ptr in ((0x00, PERF), (0x28, PDEV), (0x2C, PPOL), (0x3C, PCH)):
        struct.pack_into("<I", img, P_DATA + off, ptr)
    # perf table: v0x60, hdr 10, base 5, 4 entries, clock entry 6 x 10
    img[PERF:PERF + 10] = bytes((0x60, 0x0A, 0x05, 0x04, 0x06, 0x0A, 0x00, 0x0F, 0x00, 0x01))
    es = 5 + 6 * 10
    for i in range(4):
        o = PERF + 10 + i * es
        img[o:o + es] = bytes(es)
        img[o] = 0xFF
    p0 = PERF + 10 + 3 * es
    img[p0:p0 + 5] = bytes((0x0F, 0x08, 0x03, 0x00, 0x00))
    clocks = [(645, 210, 0xC000), (615, 615, 0), (1728, 1728, 0xC000), (630, 630, 0x4000), (27, 27, 0xC000),
              (585, 585, 0x4000), (540, 540, 0), (27, 27, 0xC000), (1, 1, 0x4000), (555, 555, 0x8000)]
    for k, (nom, mn, fl) in enumerate(clocks):
        struct.pack_into("<HHH", img, p0 + 5 + 6 * k, nom, fl | mn, 0x01A7)
    # power device table: v0x20, hdr 8, entry 49, 7 entries; [1] = INA3221 (class 1)
    img[PDEV:PDEV + 8] = bytes((0x20, 0x08, 0x31, 0x07, 0, 0, 0, 0))
    for i, cls in enumerate((0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02)):
        img[PDEV + 8 + 49 * i] = cls
    # power channel table: v0x20, hdr 6, entry 22, 20 channels, relation 27 x 15
    img[PCH:PCH + 6] = bytes((0x20, 0x06, 0x16, 0x14, 0x1B, 0x0F))
    for i in range(20):
        o = PCH + 6 + 22 * i
        img[o:o + 22] = bytes(22)
        img[o + 1] = 0xF0 + (i % 16)
    for i, prov in ((4, 0), (5, 1), (6, 2)):
        o = PCH + 6 + 22 * i
        img[o] = 1
        img[o + 6] = 0x2C + i
        img[o + 14] = 1
        img[o + 15] = prov
    o = PCH + 6 + 22 * 19
    img[o], img[o + 14] = 1, 6                                 # NVVDD channel on device 6 (must stay)
    # power policy table: v0x30, hdr 44 (TGP index 2 at hdr[10]), entry 67, 20 rows
    img[PPOL:PPOL + 4] = bytes((0x30, 0x2C, 0x43, 0x14))
    img[PPOL + 10] = 2
    types = {0: 0x0A, 1: 0x04, 2: 0x01, 3: 0x04, 4: 0x04, 5: 0x04, 8: 0x15, 9: 0x15, 13: 0x1A, 15: 0x0A}
    for i in range(20):
        img[PPOL + 44 + 67 * i] = types.get(i, 0x00)
    # extended-image checksum
    img[EXT1 - 1] = 0
    img[EXT1 - 1] = (-sum(img[EXT0:EXT1])) % 256
    return bytes(rnd.getrandbits(8) for _ in range(BASE)).replace(b"\x55\xaa", b"\x00\x00") + bytes(img)


def _write(path, data):
    with open(path, "wb") as fh:
        fh.write(data)


def _read(path):
    with open(path, "rb") as fh:
        return fh.read()


class SyntheticBuilderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.prom = os.path.join(self.tmp.name, "prom.bin")
        _write(self.prom, synthetic_prom())

    def tearDown(self):
        self.tmp.cleanup()

    def test_parser_finds_layout(self):
        d = pv.parse(self.prom)
        self.assertEqual(d["image_base"], hex(BASE))
        self.assertEqual(d["vbios_version"], "92.00.6D.00.0A")
        self.assertEqual(d["override_header"], "92006d000a")
        self.assertTrue(d["ext_checksum_region"]["ok"])
        self.assertEqual(d["power_policy_table"]["tgp_index"], 2)

    def test_bundles_valid(self):
        bundles, info = bvo.build(self.prom)
        _, _, img = pv.load_image(self.prom)
        self.assertEqual([n for n, _ in bundles["healthy"]], ["ecc", "p8", "chk-p8"])
        self.assertEqual([n for n, _ in bundles["candidate-k"]], ["ecc", "e1-pwrdev", "e1-pwrch", "J1", "J2", "J3", "K-chk"])
        for name, bundle in bundles.items():
            for n, e in bundle:
                hdr, off, data = bvo.decode_entry(e)
                self.assertEqual(hdr, bytes.fromhex("92006d000a"))
                self.assertLessEqual(len(data), bvo.MAX_ENTRY_DATA, f"{name}/{n}")
            im = bvo.apply(img, [e for _, e in bundle])
            self.assertEqual(sum(im[EXT0:EXT1]) % 256, 0, f"{name} checksum")
        self.assertEqual(info["j_groups"], {"J1": [3, 4], "J2": [5], "J3": [8, 9]})

    def test_candidate_k_semantics(self):
        bundles, _ = bvo.build(self.prom)
        _, _, img = pv.load_image(self.prom)
        im = bvo.apply(img, [e for _, e in bundles["candidate-k"]])
        row = lambda i: PPOL + 44 + 67 * i
        for r in (3, 4, 5, 8, 9):
            self.assertEqual(im[row(r)] & 0x0F, 0, f"row {r} disabled")
            self.assertEqual(im[row(r)] & 0xF0, img[row(r)] & 0xF0, f"row {r} unit flag kept")
        for r in (0, 1, 2, 13, 15):
            self.assertEqual(im[row(r)], img[row(r)], f"row {r} untouched")
        self.assertEqual(im[PDEV + 8 + 49], 0x00, "INA3221 device disabled")
        for i in (4, 5, 6):
            o = PCH + 6 + 22 * i
            self.assertEqual((im[o], im[o + 6], im[o + 14], im[o + 15]), (3, 0, 0, 0), f"ch{i} estimated")
        self.assertEqual(im[PCH + 6 + 22 * 19], 1, "NVVDD channel kept")
        self.assertEqual(im[I_DATA + 0x43], 1, "ecc flag")

    def test_p8_entry(self):
        bundles, _ = bvo.build(self.prom)
        _, off, data = bvo.decode_entry(dict(bundles["healthy"])["p8"])
        self.assertEqual(off, PERF + 10)
        self.assertEqual(data[0], 0x07)
        for k in (0, 1, 3, 5, 9):
            v = struct.unpack_from("<H", data, 5 + 6 * k + 2)[0]
            self.assertEqual(v & 0x3FFF, 135)
        for k in (2, 4, 6, 7, 8):
            v = struct.unpack_from("<H", data, 5 + 6 * k + 2)[0]
            self.assertNotEqual(v & 0x3FFF, 135)

    def test_refuses_patched_image(self):
        bundles, _ = bvo.build(self.prom)
        blob = bytearray(_read(self.prom))
        for _, e in bundles["candidate-k"]:
            _, off, data = bvo.decode_entry(e)
            blob[BASE + off:BASE + off + len(data)] = data
        p = os.path.join(self.tmp.name, "patched.bin")
        _write(p, bytes(blob))
        with self.assertRaises(bvo.BuildError):
            bvo.build(p)

    def test_refuses_unknown_version(self):
        p = os.path.join(self.tmp.name, "other.bin")
        _write(p, synthetic_prom(version=(0x92, 0x00, 0x6D, 0x00, 0x0B)))
        with self.assertRaises((bvo.BuildError, pv.VbiosError)):
            bvo.build(p)

    def test_refuses_corrupt_checksum(self):
        blob = bytearray(_read(self.prom))
        blob[BASE + EXT0 + 5] ^= 0x01
        p = os.path.join(self.tmp.name, "bad.bin")
        _write(p, bytes(blob))
        with self.assertRaises(pv.VbiosError):
            bvo.build(p)

    def test_entry_size_limit(self):
        hdr = bytes.fromhex("92006d000a")
        self.assertEqual(len(bvo.entry(hdr, 0x1234, bytes(75))), 85)
        with self.assertRaises(bvo.BuildError):
            bvo.entry(hdr, 0x1234, bytes(76))

    def test_modprobe_conf(self):
        bundles, _ = bvo.build(self.prom)
        conf = bvo.modprobe_conf(["0000:e1:00.0"], ["0000:81:00.0"], "cmp170hx-sensorless", bundles)
        line = [l for l in conf.splitlines() if l.startswith("options nvidia")][0]
        self.assertIn('NVreg_RegistryBinaryFilePerDevice="pci=0000:81:00.0;romOverride00=cmp170hx-sensorless/healthy/ecc', line)
        self.assertIn("pci=0000:e1:00.0;romOverride00=cmp170hx-sensorless/candidate-k/ecc", line)
        self.assertIn("romOverride06=cmp170hx-sensorless/candidate-k/K-chk", line)
        self.assertEqual(bvo.norm("E1:00.0"), "0000:e1:00.0")
        self.assertEqual(bvo.norm("00000000:E1:00.0"), "0000:e1:00.0")


@unittest.skipUnless(os.environ.get("CMP_PROM_DUMP"), "set CMP_PROM_DUMP=<your 92.00.6D.00.0A prom dump> to run")
class RealDumpTest(unittest.TestCase):
    def test_matches_hardware_verified_files(self):
        bundles, info = bvo.build(os.environ["CMP_PROM_DUMP"])
        self.assertEqual(info["vbios_version"], "92.00.6D.00.0A")
        got = {f"{k}/{n}": hashlib.sha256(e).hexdigest() for k, b in bundles.items() for n, e in b}
        self.assertEqual(got, REFERENCE_SHA256)


if __name__ == "__main__":
    unittest.main()
