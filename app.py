import io, json, time
import numpy as np
import streamlit as st
from PIL import Image

from crypto_core import (HEADER, TAG_LEN, DecryptError, decrypt_image, encrypt_image, parse_header,
                         sbox_fingerprint, standard_sbox, validate_sbox)

Image.MAX_IMAGE_PIXELS = 40_000_000
MAX_UPLOAD_MB = 25
SBOX_FILE = "sbox_qlinear.json"

st.set_page_config(page_title="Enkripsi Gambar dengan S-box Hasil RL", page_icon="🔐", layout="wide")


# ------------------------------------------------------------------ S-box
@st.cache_data
def load_model_sbox():
    with open(SBOX_FILE, encoding="utf-8") as f:
        return validate_sbox(json.load(f)["sbox"])


@st.cache_data
def load_standard_sbox():
    return standard_sbox()


def sidebar_sbox():
    st.sidebar.header("Pengaturan")
    source = st.sidebar.radio("Sumber S-box", ["S-box hasil model (Q-learning)", "Unggah S-box (JSON)", "AES standar (pembanding)"])
    if source.startswith("S-box hasil"):
        try:
            sbox, label = load_model_sbox(), "hasil model"
        except Exception as e:
            st.sidebar.error(f"Gagal memuat {SBOX_FILE}: {e}")
            st.stop()
    elif source.startswith("Unggah"):
        up = st.sidebar.file_uploader("Berkas JSON dengan kunci 'sbox' berisi 256 angka", type=["json"])
        if up is None:
            st.sidebar.info("Unggah berkas JSON S-box terlebih dahulu.")
            st.stop()
        try:
            data = json.load(up)
            sbox, label = validate_sbox(data["sbox"] if isinstance(data, dict) else data), "unggahan"
        except Exception as e:
            st.sidebar.error(f"S-box tidak valid: {e}")
            st.stop()
    else:
        sbox, label = load_standard_sbox(), "AES standar"
    st.sidebar.caption(f"S-box aktif: **{label}**  \nSidik jari: `{sbox_fingerprint(sbox).hex()}`")
    with st.sidebar.expander("Lihat tabel S-box (heksadesimal)"):
        st.code("\n".join(" ".join(f"{v:02x}" for v in sbox[16 * r:16 * r + 16]) for r in range(16)))
    key_bits = st.sidebar.radio("Ukuran kunci", [256, 128], help="Hanya berlaku saat enkripsi. Saat dekripsi ukuran dibaca dari berkas.")
    return sbox, key_bits // 8


# ------------------------------------------------------------------ Metrik gambar
def entropy(a):
    p = np.bincount(a.ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def h_corr(a):
    g = a[..., 0].astype(float)
    x, y = g[:, :-1].ravel(), g[:, 1:].ravel()
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")


def to_array(uploaded):
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Berkas lebih dari {MAX_UPLOAD_MB} MB.")
    img = Image.open(uploaded)
    img.load()
    if img.width * img.height > 40_000_000:
        raise ValueError("Resolusi terlalu besar (maksimum 40 megapiksel).")
    mode = "L" if img.mode == "L" else "RGB"        # transparansi (alpha) dibuang
    return np.array(img.convert(mode), dtype=np.uint8)[..., None] if mode == "L" else np.array(img.convert(mode), dtype=np.uint8)


def to_png_bytes(arr):
    img = Image.fromarray(arr[..., 0] if arr.shape[2] == 1 else arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def show_image(arr, caption):
    st.image(arr[..., 0] if arr.shape[2] == 1 else arr, caption=caption, use_container_width=True)


# ------------------------------------------------------------------ Halaman
st.title("🔐 Enkripsi & Dekripsi Gambar")
st.caption("AES-128/256 mode CTR + HMAC-SHA256 dengan S-box hasil reinforcement learning")
st.warning("Aplikasi ini untuk **keperluan akademik**. S-box kustom membuat algoritmanya **bukan AES standar** dan belum "
           "melalui kriptanalisis independen. Jangan dipakai untuk melindungi data yang benar-benar sensitif.", icon="⚠️")

sbox, key_len = sidebar_sbox()
tab_enc, tab_dec = st.tabs(["Enkripsi", "Dekripsi"])

with tab_enc:
    up = st.file_uploader("Pilih gambar (PNG, JPG, BMP)", type=["png", "jpg", "jpeg", "bmp"], key="enc_up")
    pw1 = st.text_input("Password", type="password", key="enc_pw1")
    pw2 = st.text_input("Ulangi password", type="password", key="enc_pw2")
    if st.button("Enkripsi", type="primary", key="enc_btn"):
        if up is None:
            st.error("Pilih gambar terlebih dahulu.")
        elif not pw1:
            st.error("Password tidak boleh kosong.")
        elif pw1 != pw2:
            st.error("Kedua password tidak sama.")
        else:
            try:
                plain = to_array(up)
                t0 = time.time()
                with st.spinner("Mengenkripsi..."):
                    blob = encrypt_image(plain, pw1, sbox, key_len)
                info = parse_header(blob)
                body = np.frombuffer(blob[HEADER.size:-TAG_LEN], dtype=np.uint8).reshape(plain.shape)
                st.session_state["enc"] = dict(plain=plain, cipher=body, blob=blob, name=up.name,
                                               seconds=time.time() - t0, key_bits=info["key_len"] * 8)
            except Exception as e:
                st.session_state.pop("enc", None)
                st.error(f"Enkripsi gagal: {e}")

    r = st.session_state.get("enc")
    if r:
        st.success(f"Selesai dalam {r['seconds']:.2f} detik (AES-{r['key_bits']}, ukuran {r['plain'].shape[1]}×{r['plain'].shape[0]} piksel).")
        c1, c2 = st.columns(2)
        with c1: show_image(r["plain"], "Gambar asli")
        with c2: show_image(r["cipher"], "Gambar terenkripsi (pratinjau)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entropi asli", f"{entropy(r['plain']):.4f}")
        m2.metric("Entropi cipher", f"{entropy(r['cipher']):.4f}", help="Ideal mendekati 8")
        m3.metric("Korelasi horizontal asli", f"{h_corr(r['plain']):.4f}")
        m4.metric("Korelasi horizontal cipher", f"{h_corr(r['cipher']):.4f}", help="Ideal mendekati 0")
        st.download_button("⬇️ Unduh berkas terenkripsi (.sbx)", r["blob"],
                           file_name=r["name"].rsplit(".", 1)[0] + ".sbx", mime="application/octet-stream")
        st.info("Simpan **berkas .sbx** untuk dekripsi. Gambar pratinjau hanya tampilan, bukan berkas untuk didekripsi. "
                "Password tidak dapat dipulihkan. Ukuran gambar tersimpan di header tanpa enkripsi.")

with tab_dec:
    upd = st.file_uploader("Pilih berkas terenkripsi (.sbx)", type=["sbx"], key="dec_up")
    pwd = st.text_input("Password", type="password", key="dec_pw")
    if st.button("Dekripsi", type="primary", key="dec_btn"):
        if upd is None:
            st.error("Pilih berkas .sbx terlebih dahulu.")
        elif not pwd:
            st.error("Password tidak boleh kosong.")
        else:
            try:
                t0 = time.time()
                with st.spinner("Mendekripsi..."):
                    plain, info = decrypt_image(upd.getvalue(), pwd, sbox)
                st.session_state["dec"] = dict(plain=plain, png=to_png_bytes(plain), name=upd.name,
                                               seconds=time.time() - t0, key_bits=info["key_len"] * 8)
            except DecryptError as e:
                st.session_state.pop("dec", None)
                st.error(str(e))
            except Exception as e:
                st.session_state.pop("dec", None)
                st.error(f"Dekripsi gagal: {e}")

    r = st.session_state.get("dec")
    if r:
        st.success(f"Berhasil dalam {r['seconds']:.2f} detik (AES-{r['key_bits']}). Integritas data terverifikasi.")
        show_image(r["plain"], "Gambar hasil dekripsi")
        st.download_button("⬇️ Unduh gambar (PNG)", r["png"], file_name=r["name"].rsplit(".", 1)[0] + "_dekripsi.png", mime="image/png")
        st.caption("Hasil disimpan sebagai PNG (lossless). Jika gambar asli berformat JPG, piksel yang sama dengan hasil decode JPG tersebut.")
