"""
Taşınabilir GozcuAI.exe üretir: tek dosya, kurulum yok, NVIDIA kartı gerekmez.

Önce: python egitim/onnx_cevir.py cikti/onnx
Sonra: python exe/paketle.py         -> cikti/exe/GozcuAI.exe

Exe = küçük başlatıcı (Baslat.cs, Windows'taki csc ile derlenir) + arşiv (Python, gerekli
kütüphaneler, kod, modeller).
"""
import glob
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import zipfile

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.base_prefix
SP = os.path.join(PY, "Lib", "site-packages")
ONNX = os.path.join(KOK, "cikti", "onnx")
# pip install --no-deps --target cikti/ort_dml onnxruntime-directml (geliştirme ortamını bozmadan)
DML = os.path.join(KOK, "cikti", "ort_dml")
CIKTI = os.path.join(KOK, "cikti", "exe")
CSC = r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
PAKETLER = ["cv2", "numpy", "numpy.libs", "onnxruntime", "imageio_ffmpeg", "fast_plate_ocr", "yaml", "_yaml",
            "tqdm", "rich", "markdown_it", "mdurl", "pygments", "colorama", "typing_extensions.py", "google",
            "flatbuffers", "packaging"]
LIB_ATLA = {"site-packages", "test", "idlelib", "tkinter", "ensurepip", "turtledemo", "lib2to3", "__pycache__", "venv",
            "pydoc_data"}
DLL_ATLA = ("_test", "tcl", "tk", "_tkinter", "sqlite3", "_sqlite3")


def ekle(liste, kaynak, hedef, atla=lambda y: False):
    if os.path.isfile(kaynak):
        liste.append((kaynak, hedef))
        return
    for d, alt, dosyalar in os.walk(kaynak):
        alt[:] = [a for a in alt if a not in ("__pycache__", "tests", "test")]
        for f in dosyalar:
            yol = os.path.join(d, f)
            if not f.endswith((".pyi", ".pyc", ".lib", ".h")) and not atla(yol):
                liste.append((yol, os.path.join(hedef, os.path.relpath(yol, kaynak))))


def dosyalar():
    l = []
    for f in ("python.exe", "python3.dll", "python312.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        l.append((os.path.join(PY, f), "python/" + f))
    for f in ("msvcp140.dll", "msvcp140_1.dll"):      # yeni kurulmuş Windows'ta olmayabilir
        l.append((os.path.join(r"C:\Windows\System32", f), "python/" + f))
    for f in os.listdir(os.path.join(PY, "DLLs")):
        if not f.lower().startswith(DLL_ATLA) and not f.endswith(".ico"):
            l.append((os.path.join(PY, "DLLs", f), "python/DLLs/" + f))
    for f in os.listdir(os.path.join(PY, "Lib")):
        if f not in LIB_ATLA:
            ekle(l, os.path.join(PY, "Lib", f), "python/Lib/" + f)
    for p in PAKETLER:
        kaynak = SP
        if p == "onnxruntime" and os.path.isdir(os.path.join(DML, p)):
            kaynak = DML        # DirectML sürümü: her marka ekran kartını kullanır
        if os.path.exists(os.path.join(kaynak, p)):
            ekle(l, os.path.join(kaynak, p), "python/Lib/site-packages/" + p,
                 lambda y: "providers_cuda" in y or "providers_tensorrt" in y
                 or any(f"{os.sep}onnxruntime{os.sep}{k}{os.sep}" in y for k in ("transformers", "tools", "quantization")))
    for p in ("fast_plate_ocr", "imageio_ffmpeg", "rich", "markdown_it_py", "tqdm", "numpy", "onnxruntime"):   # sürüm sorguları için
        for d in glob.glob(os.path.join(SP, p + "-*.dist-info")) if not (p == "onnxruntime" and os.path.isdir(
                os.path.join(DML, p))) else glob.glob(os.path.join(DML, "onnxruntime_directml-*.dist-info")):
            ekle(l, d, "python/Lib/site-packages/" + os.path.basename(d))
    ekle(l, os.path.join(KOK, "ihlal"), "ihlal")
    ekle(l, os.path.join(KOK, "arayuz"), "arayuz")
    l.append((os.path.join(KOK, "calistir.py"), "calistir.py"))
    l.append((os.path.join(KOK, "LICENSE"), "LICENSE"))           # GNU AGPL-3.0, exe ile birlikte dağıtılır
    for m in glob.glob(os.path.join(ONNX, "*.onnx")):
        ad = os.path.splitext(os.path.basename(m))[0]
        l.append((m, ("" if ad == "yolo26s" else "modeller/") + ad + ".pt"))   # içi ONNX; bkz. ihlal/cikarim.py
    for h in ("", "modeller/"):
        l.append((os.path.join(ONNX, "onnx_bilgi.json"), h + "onnx_bilgi.json"))
    for f in glob.glob(os.path.expanduser("~/.cache/fast-plate-ocr/cct-s-v2-global-model/*")):
        l.append((f, "modeller/plaka_ocr/" + os.path.basename(f)))
    return l


def main():
    os.makedirs(CIKTI, exist_ok=True)
    arsiv, stub, exe = (os.path.join(CIKTI, a) for a in ("paket.zip", "stub.exe", "GozcuAI.exe"))
    toplam = 0
    with zipfile.ZipFile(arsiv, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for kaynak, hedef in dosyalar():
            z.write(kaynak, hedef.replace(os.sep, "/"))
            toplam += os.path.getsize(kaynak)
        # Bilgisayardaki başka Python kurulumlarından etkilenmesin
        z.writestr("python/python312._pth", "Lib\nDLLs\nLib\\site-packages\n..\n")
    subprocess.run([CSC, "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/codepage:65001", "/out:" + stub,
                    "/r:System.IO.Compression.dll", "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll",
                    os.path.join(KOK, "exe", "Baslat.cs")], check=True)
    with open(arsiv, "rb") as f:
        ozet = hashlib.file_digest(f, "sha256").hexdigest()[:16]
    with open(exe, "wb") as c:
        for p in (stub, arsiv):
            with open(p, "rb") as f:
                shutil.copyfileobj(f, c, 1 << 20)
        c.write(struct.pack("<q", os.path.getsize(arsiv)) + ozet.encode())
    os.remove(arsiv)
    os.remove(stub)
    print(f"{exe}: {os.path.getsize(exe) / 1e6:.0f} MB (açılınca {toplam / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
