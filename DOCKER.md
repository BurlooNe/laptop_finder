# laptop_finder — Docker Kurulumu

## Önce şunu bilmen gerek

Projen bir **Tkinter masaüstü uygulaması** (`gui/app.py`). Docker konteynerinin
ekranı yoktur — `python run_gui.py` doğrudan `TclError: no display name` ile
patlar. Bu yüzden imaj içine sanal bir ekran (Xvfb) ve **noVNC** kondu:
konteyner çalışırken arayüzü tarayıcıdan açıyorsun.

```
http://localhost:6080
```

Ayrı bir program kurman gerekmiyor, VcXsrv/Xming da gerekmiyor.

---

## Kurulumdan önce düzeltilen 4 şey

| Sorun | Ne yapıldı |
|---|---|
| `requirements.txt` tüm makinenin `pip freeze`'i — UTF-16 kodlu, içinde `-e c:\users\samib\...` editable kurulumlar ve PySide6/azure/streamlit gibi ~150 alakasız paket var. Docker'da ilk satırda patlar. | Kodda gerçekten `import` edilen paketlerle `requirements.docker.txt` yazıldı. Eski dosyaya dokunulmadı. |
| `python:3.11-slim` içinde tkinter yok; `apt install python3-tk` de imajın `/usr/local` Python'ıyla eşleşmez. | Taban imaj `debian:bookworm-slim` + sistem Python'u + venv yapıldı. |
| `models/` klasörü birkaç GB. `COPY . .` ile imaja girerse her build'de baştan kopyalanır. | `.dockerignore`'a eklendi, compose'da volume olarak bağlanıyor. |
| `torch` varsayılan PyPI wheel'i CUDA içerir (~2.5 GB gereksiz). | CPU wheel index'i eklendi. |

---

## Kurulum

### 1. Docker Desktop'a yeterli bellek ver

Settings → Resources → Memory: **en az 6 GB**.
(`bge-m3` tek başına ~2.3 GB RAM istiyor.)

### 2. Klasör yapısını kontrol et

`models/` klasörünü proje kökünde bırak — imaja girmeyecek, konteynere
volume olarak bağlanacak:

```
laptop_finder/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.docker.txt
├── docker/
│   └── entrypoint.sh
├── models/          ← senin ağır klasörün, olduğu yerde kalıyor
├── index/
└── data/
```

### 3. Build et

```bash
docker compose build
```

İlk build 10–20 dakika sürer (torch + transformers + Chromium indirilecek).
Sonraki build'ler kod değişikliğinde saniyeler sürer.

### 4. Çalıştır

```bash
docker compose up
```

Log'da şunu gördüğünde:

```
✔ Arayüz hazır →  http://localhost:6080
```

tarayıcıda `http://localhost:6080` aç, **Connect**'e bas. Şifre yok.

Arka planda çalıştırmak için:

```bash
docker compose up -d
docker compose logs -f      # log takibi
docker compose down         # durdur
```

---

## Modeller

`config/settings.py` içinde `OFFLINE_MODE = True` — sistem modelleri
internetten değil `models/hf/` klasöründen okur. Elindeki `models/` klasörünü
volume olarak bağladığın için hazır çalışır.

Konteyner içinde yeniden indirmek istersen:

```bash
docker compose run --rm laptop-finder python scripts/download_models.py

# sadece belirli modeller
docker compose run --rm laptop-finder python scripts/download_models.py --models minilm-multilingual

# durum kontrolü
docker compose run --rm laptop-finder python scripts/download_models.py --check
```

İndirilenler `./models` klasörüne, yani Windows tarafına yazılır.

---

## Arayüzsüz (CLI) kullanım

Her şeyi GUI'den yapmak zorunda değilsin:

```bash
# crawl
docker compose run --rm laptop-finder python scripts/01_crawl.py

# index kur
docker compose run --rm laptop-finder python scripts/build_component_index.py

# benchmark
docker compose run --rm laptop-finder python scripts/benchmark.py

# testler
docker compose run --rm laptop-finder pytest -q

# konteyner içine gir
docker compose run --rm laptop-finder bash
```

---

## Crawler notu

`config/settings.py` içinde `CRAWL["headless"] = False`. Konteynerde Xvfb
sayesinde bu sorun değil — Chromium sanal ekranda açılır ve noVNC'den
gerçekten izleyebilirsin. Daha hızlı çalışsın istersen `True` yap.

`docker-compose.yml`'de `shm_size: "2gb"` var; bu satırı silme, Chromium
varsayılan 64 MB `/dev/shm` ile crawl sırasında çöker.

---

## Sık karşılaşılan sorunlar

**`http://localhost:6080` açılmıyor**
`docker compose logs` bak. `✔ Arayüz hazır` satırı yoksa Xvfb açılamamıştır.
`docker compose down && docker compose up --build` dene.

**Ekran çok küçük / büyük**
`docker-compose.yml` → `SCREEN=1920x1080x24` yap, `docker compose up -d` ile
yeniden başlat.

**Build sırasında `torch==2.13.0 not found`**
`requirements.docker.txt`'de o satırı sadece `torch` yap (sürüm pinini kaldır).
Aynısı sürüm hatası veren diğer paketler için de geçerli.

**Bir pakette derleme hatası**
Dockerfile'daki apt listesine `build-essential python3-dev` ekle.

**Arayüz açılıyor ama yazılar kutu görünüyor**
Türkçe karakter için Dockerfile'a `fonts-dejavu` (core değil, tamamı) ekle.

**Bellek yetmiyor / konteyner ölüyor (exit 137)**
Docker Desktop'ın belleğini artır, ya da `docker-compose.yml`'deki `mem_limit`
değerini yükselt. Hafif model olarak `minilm-multilingual` kullan.

---

## İleri seviye: GUI'den kurtulmak

Uzun vadede en temiz çözüm Tkinter'ı bırakıp arama katmanını bir web arayüzüne
taşımak — `search/` ve `vector_index/` modülleri zaten arayüzden bağımsız.
FastAPI + basit bir HTML sayfası, ya da Streamlit ile birkaç yüz satırda olur.
O zaman ne Xvfb ne noVNC gerekir, imaj da ~400 MB küçülür. İstersen bunu da
yapabiliriz.
