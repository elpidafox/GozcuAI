"""
GözcüAI — kayıttan trafik ihlali tespiti için pencereli program.

Videoyu seçin (veya GozcuAI.bat dosyasının üzerine sürükleyip bırakın):
  1. calistir.py çalışır (ayarlar web arayüzüyle aynı: ihlal/hazirlik.py)  -> rapor.html, kanit/, sonuc.mp4
  2. Bitince çıktı klasörü açılabilir.

Kullanım:
    python gozcu.py                 # pencereyi aç, "Video seç"
    python gozcu.py video.mp4       # videoyu seçili açar ve hemen başlatır
"""

import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from ihlal.hazirlik import AnalizSureci, analiz_komutu, yeni_klasor   # noqa: E402
from ihlal.kaynak import VIDEO_UZANTILARI   # noqa: E402
from ihlal.turler import uzun_ad   # noqa: E402


class Uygulama:
    def __init__(self, kok: tk.Tk, ilk_video: str | None):
        self.kok = kok
        self.kuyruk: queue.Queue = queue.Queue()
        self.surec = AnalizSureci()
        self.calisiyor = False
        self.cikti_klasoru: str | None = None
        self.bas = 0.0      # kalan süre tahmini için

        kok.title("GözcüAI — Trafik İhlali Tespiti")
        kok.geometry("760x560")
        kok.minsize(600, 420)

        ust = ttk.Frame(kok, padding=10)
        ust.pack(fill="x")
        self.video = tk.StringVar(value=ilk_video or "")
        ttk.Label(ust, text="Video:").pack(side="left")
        ttk.Entry(ust, textvariable=self.video).pack(side="left", fill="x", expand=True, padx=6)
        self.sec_dugme = ttk.Button(ust, text="Video seç…", command=self.video_sec)
        self.sec_dugme.pack(side="left")

        secenek = ttk.Frame(kok, padding=(10, 0))
        secenek.pack(fill="x")
        self.sahi = tk.BooleanVar(value=True)
        self.isaretli = tk.BooleanVar(value=True)
        self.sabit = tk.BooleanVar(value=False)
        ttk.Checkbutton(secenek, text="Sabit kamera (MOBESE)",
                        variable=self.sabit).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(secenek, text="Drone: dilimli tespit (daha doğru, daha yavaş)",
                        variable=self.sahi).pack(side="left")
        ttk.Checkbutton(secenek, text="İşaretli video kaydet",
                        variable=self.isaretli).pack(side="left", padx=12)
        self.tr_plaka = tk.BooleanVar(value=True)
        ttk.Checkbutton(secenek, text="Türk plakası",
                        variable=self.tr_plaka).pack(side="left")

        dugmeler = ttk.Frame(kok, padding=10)
        dugmeler.pack(fill="x")
        self.baslat_dugme = ttk.Button(dugmeler, text="Başlat", command=self.baslat)
        self.baslat_dugme.pack(side="left")
        self.durdur_dugme = ttk.Button(dugmeler, text="Durdur", command=self.durdur_bas,
                                       state="disabled")
        self.durdur_dugme.pack(side="left", padx=6)
        self.ac_dugme = ttk.Button(dugmeler, text="Sonuçları aç", command=self.sonuclari_ac,
                                   state="disabled")
        self.ac_dugme.pack(side="left")
        self.plaka_dugme = ttk.Button(dugmeler, text="Plakalar", command=self.plakalari_goster,
                                      state="disabled")
        self.plaka_dugme.pack(side="left", padx=6)

        self.asama = tk.StringVar(value="Hazır")
        ttk.Label(kok, textvariable=self.asama, padding=(10, 0)).pack(anchor="w")
        self.cubuk = ttk.Progressbar(kok, maximum=1.0)
        self.cubuk.pack(fill="x", padx=10, pady=4)

        self.log = tk.Text(kok, height=18, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        self.log.tag_configure("ihlal", foreground="#c0392b")

        kok.protocol("WM_DELETE_WINDOW", self.kapat)
        kok.after(100, self.kuyrugu_isle)
        if ilk_video:
            kok.after(300, self.baslat)

    # --- arayüz ---
    def video_sec(self):
        yol = filedialog.askopenfilename(
            title="Video seç", initialdir=os.path.join(KOK, "videolar"),
            filetypes=[("Video", " ".join("*" + u for u in VIDEO_UZANTILARI)), ("Tümü", "*.*")])
        if yol:
            self.video.set(os.path.normpath(yol))

    def yaz(self, metin: str, etiket: str | None = None):
        self.log.configure(state="normal")
        self.log.insert("end", metin + "\n", etiket or ())
        self.log.see("end")
        self.log.configure(state="disabled")

    def bildir(self, tur: str, veri):
        self.kuyruk.put((tur, veri))

    def kuyrugu_isle(self):
        try:
            while True:
                tur, veri = self.kuyruk.get_nowait()
                if tur == "log":
                    self.yaz(veri, "ihlal" if "[IHLAL]" in veri else None)
                elif tur == "ilerleme":
                    kare, toplam = veri
                    oran = kare / toplam if toplam else 0.0
                    metin = f"İhlaller aranıyor… %{oran * 100:.0f}" if toplam else f"İhlaller aranıyor… {kare} kare"
                    gecen = time.monotonic() - self.bas
                    if 0.02 < oran < 1 and gecen > 5:
                        kalan = gecen * (1 - oran) / oran
                        metin += (f" — ~{kalan / 60:.0f} dk kaldı" if kalan >= 90
                                  else f" — ~{kalan:.0f} sn kaldı")
                    self.asama.set(metin)
                    self.cubuk["value"] = oran
                elif tur == "bitti":
                    self.bitti(veri)
        except queue.Empty:
            pass
        self.kok.after(100, self.kuyrugu_isle)

    def baslat(self):
        video = self.video.get().strip().strip('"')
        if not os.path.isfile(video):
            messagebox.showerror("GözcüAI", "Önce bir video dosyası seçin.")
            return
        ad = re.sub(r"[^\w-]+", "_", os.path.splitext(os.path.basename(video))[0])[:40]
        _, self.cikti_klasoru = yeni_klasor(os.path.join(KOK, "cikti"), ad)
        self.surec = AnalizSureci()
        self.calisiyor = True
        for d, s in ((self.baslat_dugme, "disabled"), (self.sec_dugme, "disabled"),
                     (self.durdur_dugme, "normal"), (self.ac_dugme, "disabled"),
                     (self.plaka_dugme, "disabled")):
            d.configure(state=s)
        self.cubuk["value"] = 0
        self.bas = time.monotonic()
        self.asama.set("Modeller yükleniyor…")
        self.yaz(f"=== {os.path.basename(video)} -> {self.cikti_klasoru}")
        secenek = {"kamera": "sabit" if self.sabit.get() else "drone", "dilim": self.sahi.get(),
                   "video": self.isaretli.get(), "tr": self.tr_plaka.get(), "arayuz": False}
        threading.Thread(target=self.is_parcacigi, args=(self.surec, video, secenek), daemon=True).start()

    def durdur_bas(self):
        self.surec.dur()
        self.asama.set("Durduruluyor…")

    def bitti(self, sonuc: str):
        self.calisiyor = False
        for d, s in ((self.baslat_dugme, "normal"), (self.sec_dugme, "normal"),
                     (self.durdur_dugme, "disabled")):
            d.configure(state=s)
        if self.cikti_klasoru and os.path.isdir(self.cikti_klasoru):
            self.ac_dugme.configure(state="normal")
            if os.path.exists(os.path.join(self.cikti_klasoru, "plakalar.csv")):
                self.plaka_dugme.configure(state="normal")
        self.asama.set(sonuc)
        if sonuc.startswith("Bitti"):
            self.cubuk["value"] = 1.0

    def sonuclari_ac(self):
        if self.cikti_klasoru and os.path.isdir(self.cikti_klasoru):
            os.startfile(self.cikti_klasoru)
            rapor = os.path.join(self.cikti_klasoru, "rapor.html")
            if os.path.exists(rapor):   # kanıt fotoğraflı ihlal raporu tarayıcıda açılır
                os.startfile(rapor)

    def plakalari_goster(self):
        if self.cikti_klasoru:
            PlakaPenceresi(self.kok, self.cikti_klasoru)

    def kapat(self):
        if self.calisiyor and not messagebox.askyesno("GözcüAI", "İşlem sürüyor. Durdurup çıkılsın mı?"):
            return
        self.durdur_bas()
        self.kok.destroy()

    # --- arka plan işi ---
    def is_parcacigi(self, surec: AnalizSureci, video: str, secenek: dict):
        try:
            kod = surec.calistir(analiz_komutu(video, self.cikti_klasoru, secenek),
                                 lambda satir: self.bildir("log", satir),
                                 lambda kare, toplam: self.bildir("ilerleme", (kare, toplam)))
            if surec.durdur.is_set():
                self.bildir("bitti", "Durduruldu")
            elif kod == 0:
                self.bildir("bitti", "Bitti — sonuçlar için 'Sonuçları aç'")
            else:
                self.bildir("bitti", f"Hata (kod {kod}) — ayrıntılar yukarıda")
        except Exception as e:   # arayüz açık kalsın, hata kullanıcıya gösterilsin
            self.bildir("log", f"[HATA] {e}")
            self.bildir("bitti", "Hata")


class PlakaPenceresi:
    """Kaza ve kırmızı ışık olaylarındaki araçların fotoğrafları ve plakaları (plakalar.csv)."""

    def __init__(self, ana: tk.Tk, klasor: str):
        import csv
        from PIL import Image, ImageTk
        self.klasor = klasor
        with open(os.path.join(klasor, "plakalar.csv"), encoding="utf-8-sig", newline="") as f:
            self.kayit = list(csv.DictReader(f))
        p = tk.Toplevel(ana)
        p.title(f"Plakalar — {len(self.kayit)} araç")
        p.geometry("760x560")
        tuval = tk.Canvas(p, highlightthickness=0)
        kaydir = ttk.Scrollbar(p, orient="vertical", command=tuval.yview)
        ic = ttk.Frame(tuval)
        ic.bind("<Configure>", lambda _: tuval.configure(scrollregion=tuval.bbox("all")))
        tuval.create_window((0, 0), window=ic, anchor="nw")
        tuval.configure(yscrollcommand=kaydir.set)
        tuval.pack(side="left", fill="both", expand=True)
        kaydir.pack(side="right", fill="y")
        p.bind("<MouseWheel>", lambda e: tuval.yview_scroll(-e.delta // 120, "units"))   # yalnızca bu pencere
        self.resimler = []    # Tk görüntüleri referans tutulmazsa silinir

        def kucuk(yol, en=220, boy=120):
            try:
                g = Image.open(os.path.join(klasor, yol))
            except OSError:
                return None
            g.thumbnail((en, boy))
            r = ImageTk.PhotoImage(g)
            self.resimler.append(r)
            return r

        if not self.kayit:
            ttk.Label(ic, text="Kaza ya da kırmızı ışık olayında araç fotoğrafı alınmadı.",
                      padding=20).pack()
        for k in self.kayit:
            satir = ttk.Frame(ic, padding=6, relief="groove")
            satir.pack(fill="x", padx=6, pady=3)
            for yol in (k["arac_goruntusu"], k["plaka_goruntusu"]):
                r = kucuk(yol) if yol else None
                if r is not None:
                    d = tk.Label(satir, image=r, cursor="hand2")
                    d.bind("<Button-1>", lambda _, y=yol: os.startfile(os.path.join(klasor, y)))
                else:
                    d = ttk.Label(satir, text="Plaka\ngörünmüyor", width=14, anchor="center")
                d.pack(side="left", padx=4)
            sure = float(k["olay_zamani_s"])
            metin = k["plaka_metni"] or (f"{k['bicim_disi_metin']} (biçim dışı)" if k.get("bicim_disi_metin")
                                         else "okunamadı")
            ttk.Label(satir, justify="left", text=(
                f"{uzun_ad(k['tur'])}\n{int(sure) // 60}:{int(sure) % 60:02d}  "
                f"araç #{k['arac_id']}\nPlaka: {metin}")).pack(side="left", padx=8)


def main():
    ilk = sys.argv[1] if len(sys.argv) > 1 else None
    kok = tk.Tk()
    Uygulama(kok, ilk)
    kok.mainloop()


if __name__ == "__main__":
    main()
