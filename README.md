# Retouch Studio

[![Release](https://img.shields.io/github/v/release/simlibas/retouch-studio?label=release)](https://github.com/simlibas/retouch-studio/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Claude skill](https://img.shields.io/badge/Claude-skill-d97757)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local%20%C2%B7%20CPU-2ea44f)
[![Agensi](https://img.shields.io/badge/also%20on-Agensi-6c5ce7)](https://www.agensi.io/skills/retouch-studio-photo-retouch-beauty-filter-luts)

**Photoshop-style photo retouching for Claude, with free local AI.**
Natural beauty retouch, a "phone beauty filter" look that still looks real, digital makeup,
object removal, background tools, AI upscaling and film-style colour looks (with `.cube` LUTs for
CapCut, DaVinci Resolve and Premiere). Everything runs on the CPU; your photos are never uploaded
to any service. **[Türkçe aşağıda ↓](#türkçe)**

![Beauty filter preset](examples/beauty-filter.jpg)

## What it does

| Tool | What you can ask Claude |
|---|---|
| Beauty | "Retouch this portrait naturally", "hide my dark circles", "give me fuller lashes", "make it look like a beauty filter but real" |
| No-makeup "groom" look | "Retouch this man's photo, no makeup, keep his beard" — clean skin and rested eyes; beard, moustache and stubble stay exactly as they are |
| Makeup | lipstick with gloss (or your own lip colour, deeper), blush, highlight, eyeshadow, eyeliner, brows |
| Remove objects | "remove the person in the background", "erase the cable", content-aware fill |
| Background | transparent PNG cut-out, new colour or photo behind you, portrait-mode blur |
| Upscale | AI enlargement 2×–4× (Real-ESRGAN) |
| Colour | auto fix, Lightroom-style sliders, 10 looks, apply or export `.cube` LUTs |

![Object removal](examples/remove-object.jpg)
![Background blur](examples/background-blur.jpg)
![Colour looks](examples/color-looks.jpg)
![AI upscale](examples/upscale.jpg)

## Principles

- **Real, not plastic.** Smoothing keeps the light and shadow that shape the face (nose,
  cheekbones, jaw) and keeps pore texture. Makeup is sheer colour over the skin's own texture.
  Lashes are fine tapered strands that follow the lid.
- **Never changes who you are.** No face slimming, no eye enlarging, no skin lightening.
  Freckles and beauty marks can be kept. Facial hair is never smoothed away.
- **Private.** No cloud APIs. Models download once from their publishers and run locally.

## Install

**Claude (web, desktop, mobile):** download `retouch-studio.skill` from
[Releases](../../releases) and add it in Claude's Skills settings. Then just ask Claude to retouch a photo.

**Claude Code:** copy `skills/retouch-studio` into `~/.claude/skills/`.

The skill installs any missing Python packages itself on first use. First-time model downloads:
face 4 MB, upscaler 4 MB, background 176 MB, object removal 208 MB.

**[⬇ Download retouch-studio.skill (latest)](https://github.com/simlibas/retouch-studio/releases/latest/download/retouch-studio.skill)**

### Requirements

- Python 3.10 or newer (Claude's own environment already has it)
- Works on Windows, macOS and Linux; no GPU needed
- About 4 GB of free RAM for object removal and upscaling; the other tools need less
- An internet connection the first time, to install packages and download the models

### Troubleshooting

- **"Module not found":** ask Claude to run `scripts/setup.sh` again; it installs only what is missing.
- **Object removal looks soft:** remove big objects in two smaller passes.
- **"no face found":** beauty tools need a clearly visible face; try a larger, more front-facing photo.

## Use it responsibly

Retouch photos of yourself or of people who agreed to it. Don't use it to change how someone
looks in ID or passport photos, or to mislead. The skill won't put makeup on children.

## Changelog

- **v1.1.0** — New `groom` preset: retouch with no makeup at all. Beard, moustache and stubble are
  detected and left untouched by smoothing and spot removal (also available as `--keep-beard` on any preset).
- **v1.0.0** — First release.

## Credits & licence

Created by **Ayşe İpek** — filmmaker and content creator, Istanbul ·
[Portfolio](https://ayseipekfilm.netlify.app/) · [Instagram @simlibas](https://www.instagram.com/simlibas/)
Code: MIT (see `LICENSE`). Models keep their own licences (Apache-2.0, BSD-3-Clause, MIT),
see `THIRD_PARTY_NOTICES.md`. Example faces are synthetic (SFHQ dataset, MIT).

---

## Türkçe

**Claude için Photoshop tarzı fotoğraf rötuşu — ücretsiz ve tamamen yerel yapay zekâ.**
Doğal güzellik rötuşu, gerçek görünen bir "telefon güzellik filtresi" etkisi, dijital makyaj,
nesne/kişi silme, arka plan araçları, yapay zekâyla büyütme ve film tarzı renk görünümleri
(CapCut, DaVinci Resolve ve Premiere için `.cube` LUT). Her şey işlemcide çalışır; fotoğrafların
hiçbir servise yüklenmez.

### Neler yapar

| Araç | Claude'a şöyle söyleyebilirsin |
|---|---|
| Güzellik | "Bu portreyi doğal rötuşla", "göz altlarımı kapat", "kirpiklerimi belirginleştir", "TikTok filtresi gibi ama doğal olsun" |
| Makyajsız "groom" | "Bu erkek fotoğrafını rötuşla, makyaj olmasın, sakalı kalsın" — temiz cilt ve dinlenmiş gözler; sakal, bıyık ve kirli sakal olduğu gibi kalır |
| Makyaj | parlak ruj (ya da dudağın kendi rengini canlandırma), allık, aydınlatıcı, far, eyeliner, kaş |
| Nesne silme | "arkadaki kişiyi sil", "kabloyu kaldır" (içeriğe duyarlı dolgu) |
| Arka plan | şeffaf PNG, arkaya renk ya da başka fotoğraf, portre modu bulanıklık |
| Büyütme | yapay zekâyla 2–4 kat büyütme (Real-ESRGAN) |
| Renk | otomatik düzeltme, Lightroom tarzı ayarlar, 10 hazır görünüm, `.cube` LUT uygulama ve dışa aktarma |

### İlkeler

- **Plastik değil, gerçek.** Yumuşatma yüzün ışık-gölgesini (burun, elmacık, çene) ve gözenek
  dokusunu korur. Makyaj, cildin kendi dokusunun üstüne şeffaf renktir. Kirpikler göz kapağını
  takip eden, uca doğru incelen tellerdir.
- **Seni değiştirmez.** Yüz inceltme, göz büyütme, ten açma yok. Çiller ve benler korunabilir. Sakal asla silinmez ya da düzleştirilmez.
- **Gizli.** Bulut servisi yok. Modeller bir kez yayıncılarından iner ve bilgisayarda çalışır.

### Kurulum

**Claude (web, masaüstü, mobil):** [Releases](../../releases) bölümünden `retouch-studio.skill`
dosyasını indir ve Claude'un Skills ayarlarından ekle. Sonra Claude'a bir fotoğrafı rötuşlamasını söyle.

**[⬇ retouch-studio.skill dosyasını indir (son sürüm)](https://github.com/simlibas/retouch-studio/releases/latest/download/retouch-studio.skill)**

**Gereksinimler:** Python 3.10 ve üzeri, Windows / macOS / Linux, ekran kartı gerekmez, nesne silme ve büyütme için yaklaşık 4 GB boş RAM, ilk kullanımda internet bağlantısı.

**Claude Code:** `skills/retouch-studio` klasörünü `~/.claude/skills/` içine kopyala.

### Sorumlu kullanım

Kendi fotoğraflarını ya da izin veren kişilerin fotoğraflarını rötuşla. Kimlik ve pasaport
fotoğraflarında birinin görünüşünü değiştirmek ya da yanıltmak için kullanma. Skill çocuklara
makyaj uygulamaz.

### Emeği geçen ve lisans

Hazırlayan: **Ayşe İpek** — film yapımcısı ve içerik üreticisi, İstanbul ·
[Portfolyo](https://ayseipekfilm.netlify.app/) · [Instagram @simlibas](https://www.instagram.com/simlibas/)
Kod: MIT (`LICENSE`). Modeller kendi lisanslarını korur (Apache-2.0, BSD-3-Clause, MIT),
bkz. `THIRD_PARTY_NOTICES.md`. Örnek yüzler yapaydır (SFHQ veri seti, MIT).
