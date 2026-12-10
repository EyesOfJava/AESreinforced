import os, numpy as np, json
from crypto_core import *

std = standard_sbox()
assert list(std[:4]) == [0x63, 0x7C, 0x77, 0x7B] and std[255] == 0x16

pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8).reshape(1, 16)
k128 = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
k256 = k128 + bytes.fromhex("101112131415161718191a1b1c1d1e1f")
assert encrypt_blocks(pt, expand_key(k128, std), std).tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
assert encrypt_blocks(pt, expand_key(k256, std), std).tobytes().hex() == "8ea2b7ca516745bfeafc49904b496089"
print("FIPS-197 AES-128 dan AES-256 (ECB satu blok): lolos")

# CTR terhadap NIST SP 800-38A F.5.1 (AES-128 CTR) -- counter 16 byte penuh, jadi diuji lewat blok keystream
kk = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
ctr = np.frombuffer(bytes.fromhex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff"), dtype=np.uint8).reshape(1, 16)
ks = encrypt_blocks(ctr, expand_key(kk, std), std).tobytes()
p1 = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")
assert bytes(a ^ b for a, b in zip(p1, ks)).hex() == "874d6191b620e3261bef6864990db6ce"
print("NIST SP 800-38A CTR (blok pertama): lolos")

sb = validate_sbox(json.load(open("sbox_qlinear.json"))["sbox"])
rng = np.random.default_rng(0)
for name, box in [("model", sb), ("aes", std)]:
    for kl in (16, 32):
        img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
        blob = encrypt_image(img, "rahasia", box, kl, iterations=1000)
        out, info = decrypt_image(blob, "rahasia", box)
        assert np.array_equal(img, out) and info["key_len"] == kl
print("Roundtrip RGB (S-box model dan standar, kunci 128/256): lolos")
g = rng.integers(0, 256, (20, 20, 1), dtype=np.uint8)
assert np.array_equal(decrypt_image(encrypt_image(g, "x", sb, 32, 1000), "x", sb)[0], g)
# ukuran bukan kelipatan 16 dan satu blok
t = rng.integers(0, 256, (1, 3, 1), dtype=np.uint8)
assert np.array_equal(decrypt_image(encrypt_image(t, "x", sb, 32, 1000), "x", sb)[0], t)
print("Gambar kecil / grayscale: lolos")

blob = encrypt_image(img, "benar", sb, 32, 1000)
def fails(b, pw="benar", box=sb, msg=None):
    try: decrypt_image(b, pw, box)
    except DecryptError as e: return str(e)
    return None
assert "Password salah" in fails(blob, "salah")
bad = bytearray(blob); bad[HEADER.size + 5] ^= 1
assert "Password salah" in fails(bytes(bad))
bad = bytearray(blob); bad[20] ^= 1                      # header (salt) diubah
assert fails(bytes(bad)) is not None
assert "S-box" in fails(blob, box=std)
assert fails(b"abc") is not None and fails(b"XXXX" + blob[4:]) is not None
assert fails(blob[:-1]) is not None
print("Password salah / data diubah / S-box beda / berkas rusak: terdeteksi")

# nonce acak => enkripsi dua kali berbeda; piksel sama => cipher tidak berpola
c1 = encrypt_image(np.zeros((64, 64, 3), np.uint8), "p", sb, 32, 1000)
c2 = encrypt_image(np.zeros((64, 64, 3), np.uint8), "p", sb, 32, 1000)
assert c1 != c2
body = np.frombuffer(c1[HEADER.size:-TAG_LEN], dtype=np.uint8)
p = np.bincount(body, minlength=256) / body.size
print("Entropi cipher dari gambar hitam polos: %.4f (ideal mendekati 8)" % -(p[p > 0] * np.log2(p[p > 0])).sum())

import time
big = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
t0 = time.time(); b = encrypt_image(big, "x", sb, 32); t1 = time.time()
o, _ = decrypt_image(b, "x", sb); t2 = time.time()
assert np.array_equal(o, big)
print("1024x1024 RGB: enkripsi %.1f s, dekripsi %.1f s (termasuk PBKDF2 200k iterasi)" % (t1 - t0, t2 - t1))
