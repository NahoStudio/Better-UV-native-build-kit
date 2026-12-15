# Better UV — Guida Build Motore Nativo C++17 (Windows / macOS / Linux)

## Struttura della cartella

```
better_uv_repo/
├── .github/workflows/build_better_uv.yml   <- Compilazione automatica nel cloud (Windows + macOS + Linux)
├── better_uv/                              <- Plugin Blender 5.0+ completo
│   ├── __init__.py
│   ├── pack_native.py                      <- Bridge ctypes (carica automaticamente la libreria del tuo OS)
│   ├── ops_pack.py                         <- Quick Pack & Smart Pack integrati col motore nativo
│   └── bin/
│       ├── better_uv_pack_win_x64.dll      <- (Generato su Windows o da GitHub Actions)
│       ├── better_uv_pack_macos_arm64.dylib<- (Generato su macOS o da GitHub Actions)
│       └── better_uv_pack_linux_x64.so     <- (Già incluso e testato)
└── native_packer/
    ├── better_uv_pack_api.h                <- ABI C stabile (pronta per GPU Vulkan in Fase 4)
    ├── better_uv_pack_core.cpp             <- Motore C++17 Multi-Thread Exact-Shape
    ├── CMakeLists.txt
    ├── build_windows.bat                   <- Build locale 1-clic su Windows
    ├── build_macos.sh
    └── build_linux.sh
```

---

## Metodo 1 (Consigliato, zero installazioni): GitHub Actions
1. Crea un repository **privato** su GitHub.
2. Estrai `better_uv_native_build_kit.zip` e carica tutti i file (inclusa la cartella nascosta `.github/`).
3. Apri la scheda **Actions** su GitHub → esegui **Build Better UV (Windows + macOS + Linux)**.
4. Dopo ~60 secondi scarica l'artifact **`better_uv-v3.0.0-native-all.zip`** pronto da installare in Blender 5.0+ (`Edit → Preferences → Get Extensions → Install from Disk...`).

## Metodo 2 (Locale su Windows): 1 clic con `build_windows.bat`
1. Assicurati di avere **Visual Studio Build Tools** (carico di lavoro *Desktop development with C++*) oppure **MinGW-w64 (`g++`)**.
2. Estrai `better_uv_native_build_kit.zip`.
3. Fai doppio clic su `native_packer\build_windows.bat`.
4. Lo script compila `better_uv\bin\better_uv_pack_win_x64.dll` e crea automaticamente `better_uv-v3.0.0-windows.zip` pronto da installare in Blender!

## Come verificare in Blender 5.0+
1. Installa lo ZIP in **Edit → Preferences → Get Extensions → Install from Disk...**.
2. Apri le preferenze di **Better UV** oppure il pannello **Pack Islands** nella sidebar (`N`):
   - Se la DLL/DYLIB/SO è attiva, vedrai **`Engine: Native C++ (NT)`** (es. `16T` su una CPU 8 core / 16 thread).
   - Se manca la libreria per il tuo OS, vedrai **`Engine: Python Engine`** e il plugin funzionerà comunque al 100% senza errori.
