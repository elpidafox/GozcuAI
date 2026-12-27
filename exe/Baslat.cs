// GözcüAI taşınabilir başlatıcı: exe'nin sonuna eklenmiş arşivi ilk açılışta kullanıcının geçici
// uygulama klasörüne açar, arayüz sunucusunu başlatır ve arayüzü kendi penceresinde gösterir.
// Yönetici izni istemez, kayıt defterine yazmaz. Pencere kapanınca her şey kapanır.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("GözcüAI")]
[assembly: AssemblyProduct("GözcüAI")]
[assembly: AssemblyDescription("GözcüAI - trafik olayı tespiti")]
[assembly: AssemblyVersion("1.0.0.0")]

class ParcaAkis : Stream      // exe'nin sonundaki arşiv bölümü
{
    readonly Stream s; readonly long bas, boy;
    public ParcaAkis(Stream s, long bas, long boy) { this.s = s; this.bas = bas; this.boy = boy; s.Position = bas; }
    public override bool CanRead { get { return true; } }
    public override bool CanSeek { get { return true; } }
    public override bool CanWrite { get { return false; } }
    public override long Length { get { return boy; } }
    public override long Position { get { return s.Position - bas; } set { s.Position = bas + value; } }
    public override void Flush() { }
    public override int Read(byte[] b, int o, int n) { return s.Read(b, o, (int)Math.Min(n, Math.Max(0, boy - Position))); }
    public override long Seek(long o, SeekOrigin k)
    { Position = k == SeekOrigin.Begin ? o : k == SeekOrigin.Current ? Position + o : boy + o; return Position; }
    public override void SetLength(long v) { throw new NotSupportedException(); }
    public override void Write(byte[] b, int o, int n) { throw new NotSupportedException(); }
}

class Pencere : Form
{
    readonly Label yazi = new Label();
    readonly ProgressBar cubuk = new ProgressBar();
    Process sunucu;
    IntPtr isNesnesi;

    [STAThread]
    static void Main()
    {
        Application.EnableVisualStyles();
        Application.Run(new Pencere());
    }

    Pencere()
    {
        Text = "GözcüAI"; ClientSize = new Size(420, 130); StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle; MaximizeBox = false; BackColor = Color.White;
        Font = new Font("Segoe UI", 10f);
        Label ad = new Label { Text = "GözcüAI", Font = new Font("Segoe UI Semibold", 16f), AutoSize = true, Location = new Point(20, 14) };
        yazi.SetBounds(22, 54, 380, 22); yazi.Text = "Açılıyor…";
        cubuk.SetBounds(22, 84, 376, 14);
        Controls.Add(ad); Controls.Add(yazi); Controls.Add(cubuk);
        Shown += delegate { Thread t = new Thread(Calis); t.IsBackground = true; t.SetApartmentState(ApartmentState.STA); t.Start(); };
        FormClosing += delegate { Durdur(); };
    }

    void Goster(string m, int yuzde)
    { try { BeginInvoke((Action)delegate { yazi.Text = m; cubuk.Value = Math.Min(100, yuzde); }); } catch { } }

    void Durdur()
    {
        if (isNesnesi != IntPtr.Zero) { CloseHandle(isNesnesi); isNesnesi = IntPtr.Zero; }   // sunucu ve süren analiz kapanır
    }

    void Calis()
    {
        try
        {
            string kok = Environment.GetEnvironmentVariable("GOZCU_KLASOR");
            if (string.IsNullOrEmpty(kok))
                kok = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "GozcuAI");
            string uyg = Ac(kok);
            string sonuc = Path.Combine(kok, "sonuclar");
            Directory.CreateDirectory(sonuc);
            Goster("Arayüz başlatılıyor…", 100);
            int port = BosPort();
            ProcessStartInfo b = new ProcessStartInfo(Path.Combine(uyg, "python", "python.exe"),
                "-u \"" + Path.Combine(uyg, "arayuz", "sunucu.py") + "\" --tarayici-acma --port " + port);
            b.WorkingDirectory = uyg; b.UseShellExecute = false; b.CreateNoWindow = true;
            b.EnvironmentVariables["GOZCU_SONUC"] = sonuc;
            b.EnvironmentVariables["GOZCU_OCR"] = Path.Combine(uyg, "modeller", "plaka_ocr");
            b.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            b.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            isNesnesi = IsOlustur();
            sunucu = Process.Start(b);
            AssignProcessToJobObject(isNesnesi, sunucu.Handle);
            string adres = "http://127.0.0.1:" + port + "/";
            for (int i = 0; ; i++)
            {
                try { using (WebClient w = new WebClient()) { w.Proxy = null; w.DownloadString(adres); } break; }
                catch
                {
                    if (sunucu.HasExited) throw new Exception("Arayüz başlatılamadı (kod " + sunucu.ExitCode + ").");
                    if (i > 240) throw new Exception("Arayüz zamanında açılmadı.");
                    Thread.Sleep(250);
                }
            }
            string tarayici = Tarayici();
            if (tarayici != null)
            {
                // Ayrı profil: pencere kapanana kadar bu süreç yaşar, kullanıcının tarayıcısına dokunulmaz
                ProcessStartInfo t = new ProcessStartInfo(tarayici, "--app=" + adres + " --user-data-dir=\"" +
                    Path.Combine(kok, "pencere") + "\" --no-first-run --no-default-browser-check --disable-extensions --disable-sync --disable-background-mode --window-size=1360,860");
                t.UseShellExecute = false;
                Process p = Process.Start(t);
                BeginInvoke((Action)delegate { Hide(); });
                DateTime bas = DateTime.Now;
                p.WaitForExit();
                if ((DateTime.Now - bas).TotalSeconds > 2) { BeginInvoke((Action)delegate { Close(); }); return; }
                BeginInvoke((Action)delegate { Show(); });
            }
            else Process.Start(adres);
            Goster("Çalışıyor. Kapatmak için bu pencereyi kapatın.", 100);
        }
        catch (Exception e)
        {
            try { Invoke((Action)delegate { MessageBox.Show(this, e.Message, "GözcüAI", MessageBoxButtons.OK, MessageBoxIcon.Error); Close(); }); } catch { }
        }
    }

    // Exe'nin son 24 baytı: arşivin boyu (8) ve sürüm imzası (16 harf)
    string Ac(string kok)
    {
        using (FileStream f = new FileStream(Application.ExecutablePath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            byte[] son = new byte[24];
            f.Position = f.Length - 24;
            f.Read(son, 0, 24);
            long boy = BitConverter.ToInt64(son, 0);
            string surum = Encoding.ASCII.GetString(son, 8, 16);
            string hedef = Path.Combine(kok, surum), tamam = Path.Combine(hedef, "tamam");
            if (File.Exists(tamam)) return hedef;
            Directory.CreateDirectory(hedef);
            using (ZipArchive z = new ZipArchive(new ParcaAkis(f, f.Length - 24 - boy, boy), ZipArchiveMode.Read))
            {
                long toplam = 0, biten = 0;
                foreach (ZipArchiveEntry e in z.Entries) toplam += e.Length;
                DriveInfo d = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(hedef)));
                if (d.AvailableFreeSpace < toplam + (200L << 20))
                    throw new Exception("Diskte yer yetmiyor: en az " + (toplam / 1000000 + 200) + " MB boş yer gerekli.");
                byte[] t = new byte[1 << 20];
                foreach (ZipArchiveEntry e in z.Entries)
                {
                    string yol = Path.Combine(hedef, e.FullName.Replace('/', '\\'));
                    Directory.CreateDirectory(Path.GetDirectoryName(yol));
                    using (Stream g = e.Open()) using (FileStream c = File.Create(yol))
                        for (int n; (n = g.Read(t, 0, t.Length)) > 0; )
                        {
                            c.Write(t, 0, n); biten += n;
                            Goster("İlk açılış hazırlanıyor… %" + biten * 100 / toplam, (int)(biten * 100 / toplam));
                        }
                }
            }
            File.WriteAllText(tamam, "");
            return hedef;
        }
    }

    static int BosPort()
    {
        TcpListener l = new TcpListener(IPAddress.Loopback, 0);
        l.Start(); int p = ((IPEndPoint)l.LocalEndpoint).Port; l.Stop(); return p;
    }

    static string Tarayici()
    {
        string[] kokler = { Environment.GetEnvironmentVariable("ProgramFiles(x86)"), Environment.GetEnvironmentVariable("ProgramFiles"),
                            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData) };
        foreach (string ek in new[] { @"Microsoft\Edge\Application\msedge.exe", @"Google\Chrome\Application\chrome.exe" })
            foreach (string k in kokler)
                if (!string.IsNullOrEmpty(k) && File.Exists(Path.Combine(k, ek))) return Path.Combine(k, ek);
        return null;
    }

    // Başlatıcı kapanınca sunucu ve alt süreçleri de kapansın
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr a, string ad);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr h, int tur, IntPtr bilgi, int boy);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr h, IntPtr s);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);

    static IntPtr IsOlustur()
    {
        IntPtr h = CreateJobObject(IntPtr.Zero, null);
        int boy = 144;                                   // JOBOBJECT_EXTENDED_LIMIT_INFORMATION (64 bit)
        IntPtr b = Marshal.AllocHGlobal(boy);
        for (int i = 0; i < boy; i++) Marshal.WriteByte(b, i, 0);
        Marshal.WriteInt32(b, 16, 0x2000);               // KILL_ON_JOB_CLOSE
        SetInformationJobObject(h, 9, b, boy);
        Marshal.FreeHGlobal(b);
        return h;
    }
}
