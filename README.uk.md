# MiniMax H3 + pi-H3, NVFP4 — швидке відео зі звуком у ComfyUI на Windows (RTX 50)

Готова збірка ComfyUI для **MiniMax H3**: текст / перший кадр / останній кадр → **відео зі звуком**, 4 кроки
(дистиляція **pi-H3**), моделі квантовані в **NVFP4 GPTQ** під RTX 50:

- **~12.5 с на кліп 5 с, ~27.5 с на кліп 10 с** (1344x768, 24 fps, зі звуком, RTX 5090); звичайний INT8 pi-H3 —
  45-50 с на 10 с, pi-H3 на BF16 — 81-89 с;
- якість близька до BF16 (похибка кожного кроку і PSNR — у [картці моделі](https://huggingface.co/Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ));
- один інсталятор під Windows: ComfyUI, PyTorch, Triton, вузли, моделі, робочий процес і запуск — версії
  зафіксовані, тож робочий процес відкривається і працює так, як перевірено.

[English](README.md)

## Вимоги

| | |
|---|---|
| Відеокарта | NVIDIA RTX 50 / Blackwell (compute capability 12.0). Перевірено: RTX 5090, 32 ГБ. На старших поколіннях немає FP4-тензорних ядер і ядер Spark-H3 sm120. |
| Драйвер | `nvidia-smi` показує **CUDA Version 13.0 або новішу** |
| ОС | Windows 10 / 11, 64-біт |
| RAM | рекомендовано 64 ГБ (енкодер і DiT лишаються в RAM між запусками) |
| Диск | ~70 ГБ: моделі 37 ГБ, пакети Python ~10 ГБ, кеші |
| Програми | git і Python 3.13 з python.org — інсталятор запропонує поставити обидва через `winget` |

Visual Studio і CUDA Toolkit **не потрібні** (див. [Triton на Windows](#triton-на-windows)).

## Установка

```bat
git clone https://github.com/sergqwer/ComfyUI-MiniMax-H3-pi-H3-NVFP4
ComfyUI-MiniMax-H3-pi-H3-NVFP4\install.cmd D:\AI\H3
```

Шлях установки — **короткий** (ліміт Windows у 260 символів ламає кеш Triton). Опції: `-ModelsDir D:\models`
(моделі в іншій папці, буде записано `extra_model_paths.yaml`), `-SkipModels` (без завантаження 37 ГБ),
`-Yes` (не питати перед установкою git / Python).

Інсталятор: перевіряє відеокарту, драйвер, місце, git і Python 3.13 з файлами для розробки → ставить **ComfyUI
v0.46.3** + два необов'язкові патчі → venv з **PyTorch 2.13.0 + CUDA 13.0**, залежностями ComfyUI і
**triton-windows 3.7.1** (версії з `install/constraints.txt`) → вузли ComfyUI-piFlow, ComfyUI-Spark-H3 0.2.0
(реліз sm120 для Windows, перевірка SHA-256) і цей пакет → 5 файлів моделей → робочий процес, перевірка (CUDA, тестове
ядро Triton, NVFP4 GEMM, ядра Spark, NVENC) і `run_comfyui.cmd`. Повторний запуск безпечний.

## Запуск

1. `D:\AI\H3\run_comfyui.cmd` — відкриється http://127.0.0.1:8188.
2. **Workflows → MiniMax-H3-pi-H3-NVFP4** (також у *Templates → custom nodes*).
3. Промпт — у вузлі *MiniMax H3 Image To Video* (префікс `integrated_multimodal_description:` лишається),
   тривалість у секундах — у *Frame Count*, **Run**. Відео зі звуком — у `ComfyUI\output\video\`.

Перший / останній кадр: увімкніть вузли *Load Image* + *Image Scale* (виділити, Ctrl+B).
Кроки = **4**: адаптер pi-H3 на 4 кроки вже злитий у DiT, у слоті адаптера — лише голова пікселів DWD.

| Що скільки займає (RTX 5090) | |
|---|---|
| кліп 5 с, та сама довжина, що й минулого разу | ~12.5 с |
| кліп 10 с, та сама довжина | ~27.5 с |
| новий промпт (працює текстовий енкодер, DiT повертається у VRAM) | +~3 с |
| перший запуск на довжині, якої ще не було (Triton один раз компілює ~50 ядер планувальника Spark, кеш на диску) | +5-60 с |
| перший запуск після значно довшого кліпу | до +~20 с один раз |
| кліп 20 с / 30 с | ~80 с / ~170 с |

## Triton на Windows

Планувальник блоків Spark-H3 і злиті ядра цього пакета написані на [Triton](https://github.com/triton-lang/triton).
Офіційної збірки під Windows немає; інсталятор ставить порт [triton-windows](https://github.com/woct0rdho/triton-windows)
**3.7.1.post27** — він відповідає PyTorch 2.13.

**Що йому треба**
- Python **з python.org** (або `winget install Python.Python.3.13`): для кожного ядра Triton компілює маленький
  C-лаунчер з `include\Python.h` і `libs\python313.lib` базового Python. У *вбудованого* Python з ComfyUI portable і в
  Python з Microsoft Store цих файлів немає — інсталятор зупиниться з поясненням.
- Більше нічого: у triton-windows є свій компілятор C (TinyCC) і потрібні частини CUDA (`ptxas`, `cuda.h`, libdevice).
  Ні Visual Studio, ні CUDA Toolkit. Драйвер — з підтримкою CUDA 13.0.

**Кеш.** Скомпільовані ядра лежать у `TRITON_CACHE_DIR`; `run_comfyui.cmd` ставить його в `<папка установки>\tc`.
Ядра, що залежать від довжини кліпу, компілюються раз на кожну довжину (5-60 с при першому запуску), далі беруться з
кешу, і після перезапуску теж. Шлях має бути коротким: імена в кеші — довгі хеші, а ліміт 260 символів діє, якщо не
ввімкнено довгі шляхи.

**Перевірка** (інсталятор робить її сам):

```bat
cd /d D:\AI\H3\ComfyUI
.venv\Scripts\python.exe -s custom_nodes\ComfyUI-MiniMax-H3-pi-H3-NVFP4\install\smoke_test.py .
```

| Симптом | Що робити |
|---|---|
| `Python.h: No such file or directory` / `cannot find python313.lib` | Python 3.13 з python.org, видалити `ComfyUI\.venv`, запустити інсталятор ще раз |
| `tcc` або `ptxas` заблоковано / видалено | антивірус: відновити й додати виняток для `...\.venv\Lib\site-packages\triton\` |
| `FileNotFoundError` / `PermissionError` у кеші | задовгий шлях або зіпсований кеш: коротший шлях, видалити папку `tc` |
| `CUDA driver version is insufficient` | оновити драйвер NVIDIA (CUDA 13.0+) |
| помилки після оновлення пакетів | запустити інсталятор ще раз: він поверне зафіксовані версії |

ComfyUI portable замість інсталятора: скопіюйте папки `include` і `libs` з Python 3.13 від python.org (та сама
мінорна версія, що в `python_embeded`) поруч з `python_embeded\python.exe`, потім
`python_embeded\python.exe -m pip install triton-windows==3.7.1.post27`.

## Ліцензії

- Код репозиторію — Apache License 2.0 ([LICENSE](LICENSE)); `h3_fusion.py` без змін з
  [ComfyUI-sol-attn](https://github.com/Saganaki22/ComfyUI-sol-attn) (Apache 2.0).
- `patches/` — зміни ComfyUI, під GPL-3.0, як і ComfyUI.
- Моделі — **похідні MiniMax H3** під **MiniMax H3 Community License Agreement**: не діє в ЄС, Великій Британії,
  Південній Кореї та США; є правила використання (наприклад, позначати згенерований контент під час публікації).
  Див. [NOTICE](NOTICE) і картку моделі.

MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.
