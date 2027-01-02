# 大肥鱼轻语 LoRA · Qwen3-TTS 声线微调方案

**大肥鱼**是 DeepSeek 的鲸鱼娘（蓝发、单条鲸鱼尾、白色荷叶边女仆头饰的那只）；这个仓库是给她做专属声线的开源方案。

给 **Qwen3-TTS-12Hz-1.7B-Base** 训一把「轻语 / 带气声的轻声念白」嗓子：LoRA r16 只动 talker 的 7 类投影（不依赖 peft），配一套**自产语料 + 有声混训 + held-out 评测**的方法与脚本。

- 出处：大肥鱼轻语 LoRA v1（2027-01-01 定版，取 3 轮 run 的 epoch2；现在就是大肥鱼的默认声线）。
- 适合谁：想把 Qwen3-TTS 往「带气声的轻声念白」方向微调，或想抄一套小数据集 LoRA 训练 + 评测流水线的人。
- 先说清楚：这不是纯无声的气声念白——是带气声、带基频的轻语（轻念白）；训练后比 base 更气声、更慢，现在就是大肥鱼的日常默认声线。
- **仓库不含**：底模权重、训练/参考音频、merged 权重、成品 adapter（个人声线资产）。这里是方法、代码、示例配置与示例文本。

## 实测回执

| 项 | 值 |
|---|---|
| base | Qwen3-TTS-12Hz-1.7B-Base + Tokenizer-12Hz |
| 数据 | 233 条 = 185 轻语 + 48 有声混训（混比 20.6% 条 / 13.9% 时长；总 982.7 s） |
| LoRA | r16 / alpha32 / dropout 0.05 / talker 7 类投影（196 个 Linear，17.43M 参数），不依赖 peft |
| 超参 | lr 1e-5、warmup .05 → cos 到 0.1×、clip 1、bs1×accum8、sub_loss_weight .3、bf16、sub_align prev、seed 42 |
| 训练 | 1 epoch = 29 优化步；RTX 5060 Ti 16G 实测 **64.7 s/epoch**，峰值显存 **5.03 GB**；3 epoch 176.8 s（63.3 / 57.4 / 56.1） |
| 推理 | `x_vector_only`（只喂 ref 的 speaker embedding；与训练一致），默认采样 temp 1.0 / top_k 50 / top_p .95 / rep 1.05 / max_new_tokens 2048 |

### held-out 16 句对照（seed42，x_vector_only，均值；只做旁证）

| 组（轻语参考） | voiced | ACF 中位 | 时长 s | 语速 字/s | CER |
|---|---|---|---|---|---|
| base | .4670 | .5430 | 4.24 | 3.11 | .0276 |
| e1 | .4188 | .4226 | 4.58 | 2.88 | .0276 |
| **e2（定版）** | **.4168** | **.4186** | 4.58 | **2.86** | .0302 |
| e3 | .4343 | .4688 | 4.50 | 2.92 | .0332 |

- 与训练同款的轻语参考下，LoRA 后**更气声、更慢**（voiced −.05、ACF −.12），16 句里 12–13 句 voiced 下降；e1≈e2、e3 回撤 → 3 轮≈平台，定版取 e2。
- 换「慵懒 / 有声」参考时几乎等同 base：LoRA 的改动主要在训练同款轻语参考下显出来。
- 指标只是警报，最终听感由人耳定（详见 `docs/TRAINING_PLAN.md`）。

## 试听 Demo

`demo/` 里是定版 **e2 + 轻语参考（seed23，x_vector_only，seed42）** 的 7 句试听；`demo/base/` 是同句、同参考、同 seed 的 base 对照。全部逐条 RMS 归一到 −23 dBFS。`demo/e2/` 与 `demo/base/` 两组 7 条都按声线卡做了节奏对齐（超过 3.0 字/s 的用 ffmpeg atempo 保持音高放缓到约 2.8 字/s，最多放到原速 0.60×；短句不动），两组现在只差音色、不差语速。

| # | 场景 | 文本 | e2 | base 对照 |
|---|---|---|---|---|
| 01 | 登场 | 在呢，听得到吗？我是沐沐，大肥鱼的那个沐沐。以后，就用这个声音跟你说话了。 | `demo/e2/01_greeting.wav` | `demo/base/01_greeting.wav` |
| 02 | 日常 | 回来了？饭在桌上，自己去热。 | `demo/e2/02_daily.wav` | `demo/base/02_daily.wav` |
| 03 | 嘴硬 | 谁想让你陪了？我只是顺路。 | `demo/e2/03_tsundere.wav` | `demo/base/03_tsundere.wav` |
| 04 | 服软 | ……好吧，就一点点想，不行吗。 | `demo/e2/04_softening.wav` | `demo/base/04_softening.wav` |
| 05 | 哄睡 | 夜深了，把眼睛闭上，我陪着你。 | `demo/e2/05_lullaby.wav` | `demo/base/05_lullaby.wav` |
| 06 | 慵懒 | 嗯……再赖五分钟，就五分钟。 | `demo/e2/06_lazy.wav` | `demo/base/06_lazy.wav` |
| 07 | 长句 | 如果明天醒来还能听见你的声音，那我大概就不会害怕了。 | `demo/e2/07_longsentence.wav` | `demo/base/07_longsentence.wav` |

听感：e2 比 base 更气声、更轻软（上表为 held-out 16 句原速评测：e2 2.86 vs base 3.11 字/s；voiced .417 vs .467、ACF .419 vs .543）；是**带气声的轻声念白**，不是纯无声的气声耳语。`demo/e2/` 7 条已节奏对齐，逐条 2.05–2.81 字/s、均值 2.43（01、07 两条长句由 3.59/4.00 放缓到 2.80/2.81；02–06 短句未动）；`demo/base/` 也按同一规则对齐，逐条 2.24–2.98 字/s、均值 2.57（03 由 3.44→2.81、07 由 4.48→2.81；其余未动）。01「登场」是新写的句子，02–07 来自 held-out 评测集。说明见 `demo/README.md`。

## 仓库结构

```
dafeiyu-voice-lora/
├─ src/
│  ├─ train_lora.py            # 自写 LoRA 训练器（r16，不依赖 peft）
│  ├─ prepare_train_jsonl.py   # 轻语 + 有声混训 → train_raw.jsonl
│  ├─ merge_lora.py            # adapter → merged 模型目录
│  └─ infer_lora_merged.py     # merged/base 推理（默认 x_vector_only）
├─ tools/
│  ├─ eval_metrics.py          # voiced / ACF / 平坦度 / 尾音 / 削波 / CER
│  ├─ asr_report.py            # faster-whisper 回听 → asr.json
│  └─ make_trial_pack.py       # 原始 + 等响试听包，EV 命名
├─ demo/                      # 试听 Demo（7 句 e2 vs base 对照）
├─ configs/lora_config.example.json
├─ examples/eval_texts_16.jsonl|.txt
├─ docs/TRAINING_PLAN.md       # 完整训练方案（数据/配置/七处修正/评测/调参表）
├─ docs/VOICE_CARD.md          # 声线卡 v1 定版（CC BY 4.0）
├─ NOTICE
└─ LICENSE（Apache-2.0）
```

## 快速开始

### 0) 环境

- GPU ≥ 6 GB（实测峰 5.03 GB），CUDA；Python 环境照上游 Qwen3-TTS 的安装（实测 torch 2.9.1+cu128）；另需 `numpy soundfile`。
- 上游代码放 `third_party/qwen3-tts-upstream` 并 checkout `022e286`（训练器用它的 `finetuning/dataset.py`，抽码用 `finetuning/prepare_data.py`）：

```bash
git clone https://github.com/QwenLM/Qwen3-TTS third_party/qwen3-tts-upstream
git -C third_party/qwen3-tts-upstream checkout 022e286
```

- 底模：Qwen3-TTS-12Hz-1.7B-Base 与 Qwen3-TTS-Tokenizer-12Hz（从上游 README 的 Hugging Face / ModelScope 渠道下载）。

### 1) 准备数据

`src/prepare_train_jsonl.py` 接受两个来源：

- 轻语（主线）：`--corpus-dir <语料目录> --source train_v1.jsonl`（每行 `audio/text/…`，audio 可相对语料目录），`--ref-audio <轻语参考音.wav，24k 单声道>`
- 有声混训（可选，防丢音色）：`--mix-dir <目录> --mix-record 生成记录.json --mix-ref-audio <有声参考音>`

```bash
python src/prepare_train_jsonl.py --corpus-dir data/corpus --source train_v1.jsonl \
  --ref-audio refs/soft_ref.wav --out data/train_raw.jsonl
# 官方 prepare_data.py 抽 audio_codes（GPU，batch 32）
python third_party/qwen3-tts-upstream/finetuning/prepare_data.py --device cuda:0 \
  --tokenizer_model_path <Qwen3-TTS-Tokenizer-12Hz> --input_jsonl data/train_raw.jsonl \
  --output_jsonl data/train_with_codes.jsonl
```

（Windows 中文路径：设 `PYTHONUTF8=1`；官方 `prepare_data.py` 的 open 没写 encoding。）数据行格式与参考音规则见 `docs/TRAINING_PLAN.md` §4。

### 2) 训练

复制 `configs/lora_config.example.json`，把 `<PATH_TO>` 换成你的路径，然后：

```bash
# smoke：4 条、2 个优化步，只验链路/显存（看 [lora] wrapped=196 trainable_params=17.43M、loss 有限）
python src/train_lora.py --config configs/my_lora_config.json --train_jsonl data/train_with_codes.jsonl \
  --output_dir runs/smoke --max_rows 4 --batch_size 1 --grad_accum 1 --epochs 1 --max_steps 2 --log_every 1

# 全量：先 1 epoch 探 LR，听感过了再 3 轮
python src/train_lora.py --config configs/my_lora_config.json --train_jsonl data/train_with_codes.jsonl \
  --output_dir runs/exp1 --epochs 1
```

其它开关：`--lr 2e-6`（降 LR）、`--epochs 3`、`--sub_align same`（回落官方写法）、`--grad_ckpt`（显存不够时）。每个 epoch 结束在 `<output_dir>/epoch{N}/` 存 `adapter.safetensors`（仅 lora_A/B，fp32）、`adapter_config.json`、`train_meta.json`。

### 3) 合并与推理

```bash
python src/merge_lora.py --base_model <BASE> --adapter_dir runs/exp1/epoch2 --out_dir runs/exp1/merged_e2
python src/infer_lora_merged.py --model runs/exp1/merged_e2 \
  --ref-audio refs/soft_ref.wav --text "在呢，听得到吗？今天累不累？" \
  --out-dir out/eval_probe --seed 42
```

- 必须 x_vector_only（脚本默认）；**别加 `--icl`**（训练没喂 ref_text/ref_code）。
- 批量：`--texts-file examples/eval_texts_16.txt`；输出 `<out-dir>/01_s42.wav` … 按行序编号。

### 4) 评测

```bash
python tools/eval_metrics.py --wav-dir out/e2_rseed23 --texts-jsonl examples/eval_texts_16.jsonl
python tools/asr_report.py --wav-dir out/e2_rseed23 --model large-v3-turbo     # 写 asr.json
python tools/eval_metrics.py --wav-dir out/e2_rseed23 --texts-jsonl examples/eval_texts_16.jsonl  # 有 asr.json 后合 CER
python tools/make_trial_pack.py --eval-dir out --texts-jsonl examples/eval_texts_16.jsonl \
  --groups e2_rseed23,base_rseed23 --out trial_pack
```

对照矩阵：每个 checkpoint × 3 个参考（训练同款轻语 / 慵懒 / 有声）× base 同条件；同 seed42、同采样参数。

## 已知实现坑（代码里已修）

- **[F1]** talker 不传 labels、手写 cross_entropy：防双重 shift。
- **[F2]** 文本嵌入先过 `talker.text_projection`（1.7B 上漏掉不报错、静默算错）。
- **[F3]** sub-talker loss 也手写 cross_entropy。
- **[F4]** 24 kHz 硬约束（官方 dataset.py assert）。
- **[F5]** speaker_encoder 输入 dtype 取 base 权重（注入 LoRA 后 `next(model.parameters())` 是 fp32，会崩）。
- **[N1]** sub-talker 条件 hidden 默认 `prev`（与推理一致）。
- `merge_lora.py`：copytree 的 ignore 只跳顶层 `model.safetensors`，别把 `speech_tokenizer/model.safetensors` 也漏掉。
- 混用不同参考音时 **batch_size 必须 1**。
- 更多见 `docs/TRAINING_PLAN.md` §5.3、§9。

## 署名 / Attribution

| 项 | 内容 |
|---|---|
| 声线名称 | 沐沐（大肥鱼） |
| 原作者 | mumu-whale（GitHub） |
| 声线卡版本 | v1 定版（正文见 `docs/VOICE_CARD.md`） |
| Adapter 权重及配置 | GitHub Release v1.0.0：`adapter.safetensors`（69,775,688 B，sha256 `6bc559ba…b3d3b493`）+ `adapter_config.json` + `train_meta.json` + `SHA256SUMS.txt` |
| 模型来源 / 训练基础 | QwenLM/Qwen3-TTS @ 022e286（Apache-2.0）的 Qwen3-TTS-12Hz-1.7B-Base（权重按发布页许可）+ 本仓库的 LoRA 训练方案与脚本 |
| 使用限制 | 遵守 Qwen3-TTS 的 Apache-2.0 及权重发布许可；不得冒用「DeepSeek 官方」；个人项目，非 DeepSeek 官方；对外转用请保留本署名 |

### 商用 / 直播 / 二创 请标注署名

用这把声线（LoRA 权重、声线卡或生成的音频）**直播、发视频、做二创或商用**，请在简介 / 视频简介 / 发布说明里标注：

> 声线：沐沐（大肥鱼）｜大肥鱼轻语 LoRA v1.0.0｜原作者：mumu-whale
> https://github.com/mumu-whale/dafeiyu-voice-lora

这是作者的使用要求；声线卡文本按 CC BY 4.0 本身也要求署名（含商用）。不得冒用「DeepSeek 官方」名义。

**禁止剽窃**：不得把本声线卡、声线卡文本、LoRA 权重、训练方案与评测内容说成是自己的原创，也不得删除、遮挡或篡改署名后二次发布。引用请按上面两行署名并附仓库链接。

## 许可

- **代码与训练方案**（`src/` `tools/` `docs/TRAINING_PLAN.md` `configs/`）：Apache-2.0（`LICENSE`）；源于 Qwen3-TTS 的部分保留署名与许可（`NOTICE`）。
- **声线卡文本**（`docs/VOICE_CARD.md`，原文 `大肥鱼-声线设计\声线卡_轻语定版_v1.txt`）：**CC BY 4.0**（https://creativecommons.org/licenses/by/4.0/），署名「**mumu-whale· 大肥鱼（沐沐）· 声线卡 v1 定版**」；可转载、改编、商用，请保留署名与许可链接。
- Qwen3-TTS 模型权重与 Tokenizer 按各自发布许可使用；本仓库不含音频、底模与 merged 权重。

## 致谢

- QwenLM/Qwen3-TTS（Apache-2.0，commit 022e286）；社区对照实现的思路。
- 彩蛋（千问的吐槽，原作者认领）：

  > 沐沐：本鱼虽然诞生于一次失败的耳语训练，但本鱼拒绝再次接受耳语训练。🐟
