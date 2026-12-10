"""Inti kriptografi: AES-128/256 (varian dengan S-box kustom) mode CTR + HMAC-SHA256.

Hanya untuk eksperimen akademik. S-box kustom membuat ini BUKAN AES standar.
"""
import hashlib, hmac, os, struct
import numpy as np

# ---------------------------------------------------------------- S-box
def gf_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11B
        b >>= 1
    return r


def standard_sbox():
    """S-box AES standar (pembanding), dibangun dari invers GF(2^8) + transformasi affine."""
    inv = [0] + [next(y for y in range(256) if gf_mul(x, y) == 1) for x in range(1, 256)]
    out = []
    for x in range(256):
        b, s = inv[x], 0
        for i in range(8):
            bit = sum(((b >> ((i + k) % 8)) & 1) for k in (0, 4, 5, 6, 7)) & 1
            s |= bit << i
        out.append(s ^ 0x63)
    return np.array(out, dtype=np.uint8)


def validate_sbox(values):
    arr = np.asarray(values)
    if arr.shape != (256,):
        raise ValueError("S-box harus berisi tepat 256 nilai.")
    if not np.issubdtype(arr.dtype, np.integer) or arr.min() < 0 or arr.max() > 255:
        raise ValueError("Nilai S-box harus bilangan bulat 0-255.")
    if len(set(arr.tolist())) != 256:
        raise ValueError("S-box tidak bijective (ada nilai ganda).")
    return arr.astype(np.uint8)


def sbox_fingerprint(sbox):
    return hashlib.sha256(bytes(np.asarray(sbox, dtype=np.uint8))).digest()[:8]


# ---------------------------------------------------------------- AES (vektorisasi)
_M2 = np.array([((x << 1) ^ 0x1B) & 0xFF if x & 0x80 else (x << 1) & 0xFF for x in range(256)], dtype=np.uint8)
_M3 = _M2 ^ np.arange(256, dtype=np.uint8)
_SHIFT = np.array([(i + 4 * (i % 4)) % 16 for i in range(16)])


def expand_key(key, sbox):
    nk = len(key) // 4
    if len(key) not in (16, 32):
        raise ValueError("Kunci harus 16 atau 32 byte.")
    nr = nk + 6
    S = [int(v) for v in sbox]
    w = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (nr + 1)):
        t = w[i - 1][:]
        if i % nk == 0:
            t = [S[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = gf_mul(rcon, 2)
        elif nk > 6 and i % nk == 4:
            t = [S[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    return np.array([sum(w[4 * r:4 * r + 4], []) for r in range(nr + 1)], dtype=np.uint8)


def encrypt_blocks(blocks, round_keys, sbox):
    """Enkripsi banyak blok 16 byte sekaligus. blocks: (n, 16) uint8."""
    nr = len(round_keys) - 1
    s = blocks ^ round_keys[0]
    for r in range(1, nr + 1):
        s = sbox[s][:, _SHIFT]
        if r < nr:
            c = s.reshape(-1, 4, 4)
            a0, a1, a2, a3 = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
            s = np.stack([_M2[a0] ^ _M3[a1] ^ a2 ^ a3,
                          a0 ^ _M2[a1] ^ _M3[a2] ^ a3,
                          a0 ^ a1 ^ _M2[a2] ^ _M3[a3],
                          _M3[a0] ^ a1 ^ a2 ^ _M2[a3]], axis=2).reshape(-1, 16)
        s = s ^ round_keys[r]
    return s


def ctr_xor(data, key, nonce8, sbox, chunk_blocks=1 << 15):
    """Mode CTR: data XOR keystream. Enkripsi dan dekripsi memakai fungsi yang sama."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    rk = expand_key(key, sbox)
    data = np.frombuffer(data, dtype=np.uint8)
    out = np.empty_like(data)
    n_blocks = -(-len(data) // 16)
    prefix = np.frombuffer(nonce8, dtype=np.uint8)
    for start in range(0, n_blocks, chunk_blocks):
        n = min(chunk_blocks, n_blocks - start)
        counters = np.arange(start, start + n, dtype=">u8").view(np.uint8).reshape(n, 8)
        blocks = np.concatenate([np.tile(prefix, (n, 1)), counters], axis=1)
        ks = encrypt_blocks(blocks, rk, sbox).ravel()
        lo, hi = start * 16, min((start + n) * 16, len(data))
        out[lo:hi] = data[lo:hi] ^ ks[:hi - lo]
    return out.tobytes()


# ---------------------------------------------------------------- Format berkas
MAGIC = b"SBX1"
HEADER = struct.Struct(">4sB8s16s8sIIBI")   # magic, panjang kunci, sidik S-box, salt, nonce, tinggi, lebar, kanal, iterasi
TAG_LEN = 32
MAX_PIXELS = 40_000_000


class DecryptError(Exception):
    pass


def derive_keys(password, salt, iterations, key_len):
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, dklen=64)
    return dk[:key_len], dk[32:64]


def encrypt_image(pixels, password, sbox, key_len=32, iterations=200_000):
    """pixels: array uint8 (tinggi, lebar, kanal) dengan kanal 1 atau 3."""
    if pixels.ndim != 3 or pixels.shape[2] not in (1, 3) or pixels.dtype != np.uint8:
        raise ValueError("Gambar harus uint8 dengan 1 atau 3 kanal.")
    if not password:
        raise ValueError("Password tidak boleh kosong.")
    sbox = validate_sbox(sbox)
    h, w, c = pixels.shape
    salt, nonce = os.urandom(16), os.urandom(8)
    enc_key, mac_key = derive_keys(password, salt, iterations, key_len)
    header = HEADER.pack(MAGIC, key_len, sbox_fingerprint(sbox), salt, nonce, h, w, c, iterations)
    ciphertext = ctr_xor(pixels.tobytes(), enc_key, nonce, sbox)
    tag = hmac.new(mac_key, header + ciphertext, hashlib.sha256).digest()
    return header + ciphertext + tag


def parse_header(blob):
    if len(blob) < HEADER.size + TAG_LEN:
        raise DecryptError("Berkas terlalu pendek atau bukan berkas hasil aplikasi ini.")
    magic, key_len, fp, salt, nonce, h, w, c, iters = HEADER.unpack(blob[:HEADER.size])
    if magic != MAGIC:
        raise DecryptError("Format berkas tidak dikenali.")
    if key_len not in (16, 32) or c not in (1, 3) or not (1 <= iters <= 5_000_000):
        raise DecryptError("Header berkas tidak valid.")
    if h < 1 or w < 1 or h * w > MAX_PIXELS or len(blob) != HEADER.size + h * w * c + TAG_LEN:
        raise DecryptError("Ukuran data tidak cocok dengan header.")
    return dict(key_len=key_len, fingerprint=fp, salt=salt, nonce=nonce, h=h, w=w, c=c, iterations=iters)


def decrypt_image(blob, password, sbox):
    sbox = validate_sbox(sbox)
    info = parse_header(blob)
    if info["fingerprint"] != sbox_fingerprint(sbox):
        raise DecryptError("S-box yang dipilih berbeda dari S-box yang dipakai saat enkripsi.")
    enc_key, mac_key = derive_keys(password, info["salt"], info["iterations"], info["key_len"])
    body, tag = blob[:-TAG_LEN], blob[-TAG_LEN:]
    if not hmac.compare_digest(hmac.new(mac_key, body, hashlib.sha256).digest(), tag):
        raise DecryptError("Password salah atau berkas telah diubah/rusak.")
    plain = ctr_xor(body[HEADER.size:], enc_key, info["nonce"], sbox)
    return np.frombuffer(plain, dtype=np.uint8).reshape(info["h"], info["w"], info["c"]).copy(), info
