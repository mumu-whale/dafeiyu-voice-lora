# 轻语 LoRA 训练方案（v1）

> 本方案是大肥鱼轻语 LoRA v1（Qwen3-TTS-12Hz-1.7B-Base）的实跑复盘。数字均为实测（RTX 5060 Ti 16G），不是估算。
> 路径用占位符：`<BASE>`=Qwen3-TTS-12Hz-1.7B-Base 目录；`<TOK>`=Qwen3-TTS-Tokenizer-12Hz 目录；`<UP>`=`third_party/qwen3-tts-upstream`。

## 1. 目标与验收口径（方法论前提）

- 目标：让一个指定嗓子（由参考音定义）学会**贴耳轻语 / 哄睡陪伴**的说话方式。
- 实际拿到的是**带气声、带基频的轻声念白（轻语）**，不是纯无声气声；这也是可接受的目标。
- `voiced_ratio / ACF / 谱平坦度` 只做**异常警报**（削波、破音、太沙哑、硬收），**不拿指标判死刑**。
- 第一标准（人耳裁决）：像不像目标嗓子在贴耳轻语；音色/语气在不在；有没有电音、机械感、字糊、句尾硬收。

## 2. 技术路线

```
阶段0  抽参考音      VoiceDesign 用声线卡抽候选（4 句 × 5 seed = 20 条）→ 人选 1–2 个「最像」
阶段1  PoC 对照      Base 零样本克隆 8 句 × 3 条件（ICL / xvec / mixed）× 2 seed → 确认方向
阶段2  造语料+筛选    自产 250 条 → 自动筛 185 条合格轻语；另造 48 条有声混训（防丢音色）
阶段3  LoRA 训练      自写 train_lora.py：r16（talker 7 类投影）；233 条混训；1 epoch 探 → 3 轮
阶段4  评测          held-out 16 句 × 3 参考 × {base, e1..eN}；指标 + ASR + 等响试听包 → 人耳
定版                  e2（e1≈e2；e3 回撤）
```

## 3. 环境

| 项 | 值（实测） |
|---|---|
| base 模型 | Qwen3-TTS-12Hz-1.7B-Base（`<BASE>`） |
| 音频 tokenizer | Qwen3-TTS-Tokenizer-12Hz（`<TOK>`），官方 `prepare_data.py` 用 |
| 上游代码 | QwenLM/Qwen3-TTS @ `022e286`（Apache-2.0），`<UP>/finetuning/{dataset.py,prepare_data.py}` |
| GPU | RTX 5060 Ti 16 GB；训练峰值显存 **5.03 GB** |
| 环境 | torch 2.9.1+cu128（实测）；numpy / soundfile；faster-whisper（仅评测用） |
| 训练器 | `src/train_lora.py`（自写，不依赖 peft）+ `configs/lora_config.example.json` |

## 4. 数据方案

### 4.1 参考音（决定「像谁 + 什么腔调」）

- 轻语语料用一份**轻语参考音**（24 kHz 单声道）生成；有声混训用另一份**有声定版参考音**。
- **两类数据各自用自己生成时的参考音做 speaker embedding 条件，不要统一**。
- 参考音必须 24 kHz 单声道（`prepare_train_jsonl.py` 会校验）。

### 4.2 轻语语料（训练集主体）

- 自产：五类文本模板（语气词 / 近耳 / 哄睡 / 慵懒 / 稍长，例：50 / 75 / 63 / 37 / 25 = 250 条），用普通 ICL + 轻语参考生成，seed 交替；250/250 成功、0 削波、2489.9 s（≈41.5 分）。
- 自动筛选线（按实际分布重定，只做技术过滤）：满幅 0；`voiced_ratio ≤ .50`；`ACF ≤ .70`；`flatness ≥ .005`；非语气词 `CER ≤ .10` → 合格 **185** 条（语气词 38 / 近耳 45 / 哄睡 58 / 慵懒 28 / 稍长 16）。
- 清单 `train_v1.jsonl`：每行至少 `id, audio, text, dur_s, category, seed`。WAV 放 `<corpus>/wav` 或与 audio 相对/绝对路径一致。

### 4.3 有声混训（防丢音色）

- 用有声定版参考音生成 48 条有声日常短句（24k mono、0 削波）。
- 混比 **48/233 = 20.6% 条 / 13.9% 时长**（137.0 s / 982.7 s）；轻语 185 与有声 48 文本零重叠、与评测 16 句零重叠。
- **batch_size 必须 1**（不同参考音的 ref_mel 长度不同，batch>1 官方 collate 的 `torch.cat` 会炸）。

### 4.4 held-out 评测集 16 句

- `examples/eval_texts_16.jsonl`：EV01–EV16（8 句沿用阶段1 固定文本 + 8 句新）；与训练语料零重叠；`examples/eval_texts_16.txt` 为逐行纯文本供 `--texts-file`。
- **永不进训练**。

### 4.5 数据行格式

`src/prepare_train_jsonl.py` → `train_raw.jsonl`：

```json
{"id":"Y002","audio":"<abs wav>","text":"嗯？真的假的。","language":"Chinese","category":"语气词","seed":42,"dur_s":0.9,"ref_audio":"<abs ref>","source":"whisper"}
```

- `source` = `whisper`（轻语，ref=轻语参考）或 `voiced_mix`（有声混训，ref=有声参考）。
- 校验文件存在、采样率 24 kHz；写 `.stats.json`（本次：n_out 233、mix_ratio_rows .206、mix_ratio_sec .1394、missing 0、bad_sr 0、text_overlap 0、total_s 982.7）。
- 官方 `prepare_data.py`（batch 32、GPU tokenizer）补 `audio_codes`（每行 16 组码）→ `train_with_codes.jsonl`（本次 233 条约 90 s）。

## 5. 模型与训练配置

### 5.1 LoRA（`configs/lora_config.example.json`）

| 参数 | 值 | 说明 |
|---|---|---|
| r / alpha / dropout | **16 / 32 / 0.05** | scale = alpha/r = 2.0；LoRA 参数 fp32 |
| targets | q_proj k_proj v_proj o_proj gate_proj up_proj down_proj | 只挂 `talker.model.layers.*`（实测 wrapped=196 个 Linear） |
| include_code_predictor | false | code_predictor 不动 |
| 可训练参数 | **17.43 M** | base 全冻结 |

### 5.2 优化 / 训练

| 项 | 值 |
|---|---|
| lr | **1e-5 起步**（官方 README 例 2e-6、argparse 默认 2e-5；社区报 2e-5 出噪声） |
| optimizer | AdamW(wd .01, betas .9/.999)，clip_grad_norm 1 |
| schedule | warmup_ratio .05 → `warmup=int(total_opt×.05)`（29 步→1；87 步→4）；之后 cos 衰减到 0.1×lr |
| epochs | 配置默认 3；**先 `--epochs 1` 探**，听感过了再到 3 |
| batch_size × grad_accum | **1 × 8**（233 条 → 29 优化步/epoch；末 1 条凑不满 8 不 step） |
| 损失权重 | total = loss0 + **0.3** × loss_sub |
| 精度 / grad_ckpt | bf16 / false（峰 5.03 GB） |
| seed | 42 |
| sub_align | **prev**（与推理一致；可 `--sub_align same` 回落官方写法） |
| log_every | 10（另打印 step ≤ 3） |

### 5.3 损失与实现的 7 个要点（都在 `src/train_lora.py` 里）

1. **[F1] talker 不传 labels**：官方 `labels[:,1:]` + HF ForCausalLMLoss 再 shift = 双重 shift → 手写 `F.cross_entropy(logits[:, :-1], c0l[:, 1:])`。
2. **[F2] 文本嵌入先过 `model.talker.text_projection`**：1.7B 上 dim 相同不报错，漏掉=静默算错。
3. **[F3] sub-talker loss 也手写 cross_entropy**：官方 `forward_sub_talker_finetune` 内部仍走 ForCausalLMLoss。
4. **[F4] 24 kHz 硬约束**：官方 `dataset.py` assert；数据准备就拦掉非 24k 行。
5. **[F5] speaker_encoder dtype**：取 `model.speaker_encoder.fc.weight.dtype`（bf16）。注入 LoRA 后 `next(model.parameters())` 可能是 fp32 的 lora_A → conv1d dtype 冲突崩。
6. **[N1] sub-talker 条件 hidden 对齐**：默认 `prev`（`hidden[codec_mask[:,1:]]`，与推理一致）；官方 `same` 写法错位/泄漏。未做 A/B。
7. **LoRA 注入**：只包 talker 层 7 类 Linear → `LoRALinear`（base 冻结；lora_A kaiming、lora_B 零初始化；dropout 只在 training 生效；fp32 delta 转回 out.dtype）；speaker embedding 塞位置 6（`c_emb[:,6,:]=spk`）。

### 5.4 训练↔推理条件对齐（关键）

- 训练只喂 `ref_audio` 的 **speaker embedding**（x_vector），没喂 ref_text / ref_code → 推理必须 **`x_vector_only_mode=True`**（`src/infer_lora_merged.py` 默认），**别加 `--icl`**。
- 推理参考按场景选：轻语（训练同款轻语参考）→ LoRA 效果最明显；换成慵懒/有声参考 → 基本等同 base。
- 采样默认：temperature 1.0 / top_k 50 / top_p .95 / repetition_penalty 1.05 / max_new_tokens 2048 / non_streaming=False / seed 42。

## 6. 执行 SOP

```bash
# 0) 抽码（GPU tokenizer；Windows 中文路径记得 PYTHONUTF8=1）
python <UP>/finetuning/prepare_data.py --device cuda:0 --tokenizer_model_path <TOK> \
  --input_jsonl data/train_raw.jsonl --output_jsonl data/train_with_codes.jsonl

# 1) Smoke：4 条、2 个优化步（验链路/显存；本次约 20 s）
python src/train_lora.py --config configs/my.json --train_jsonl data/train_with_codes.jsonl \
  --output_dir runs/smoke --max_rows 4 --batch_size 1 --grad_accum 1 --epochs 1 --max_steps 2 --log_every 1

# 2) 1 epoch 探 LR
python src/train_lora.py --config configs/my.json --train_jsonl data/train_with_codes.jsonl --output_dir runs/exp1 --epochs 1

# 3) 听感过关 → 3 轮（从零重训，无 resume；seed 固定可复现）
python src/train_lora.py --config configs/my.json --train_jsonl data/train_with_codes.jsonl --output_dir runs/exp3 --epochs 3

# 4) merge（每个 epoch 一份；out_dir 必须不存在）
python src/merge_lora.py --base_model <BASE> --adapter_dir runs/exp3/epoch2 --out_dir runs/exp3/merged_e2

# 5) 推理：看它写 runs/exp3/merged_e2 → <out-dir>/01_s42.wav ...
python src/infer_lora_merged.py --model runs/exp3/merged_e2 --ref-audio <轻语参考.wav> \
  --texts-file examples/eval_texts_16.txt --out-dir out/e2_rseed23 --seed 42

# 6) 指标 + ASR
python tools/eval_metrics.py --wav-dir out/e2_rseed23 --texts-jsonl examples/eval_texts_16.jsonl
python tools/asr_report.py --wav-dir out/e2_rseed23 --model large-v3-turbo
python tools/eval_metrics.py --wav-dir out/e2_rseed23 --texts-jsonl examples/eval_texts_16.jsonl

# 7) 试听包（原始 + 等响 −23 dBFS）
python tools/make_trial_pack.py --eval-dir out --texts-jsonl examples/eval_texts_16.jsonl \
  --groups e2_rseed23,base_rseed23 --out trial_pack
```

**实测耗时**（233 条，RTX 5060 Ti 16G）：抽码 ~90 s；1 epoch 29 步 **64.7 s**；3 epoch 87 步 **176.8 s**（63.3 / 57.4 / 56.1）；推理每组 16 句约 100–220 s（单句 gen 3–9 s）。

## 7. loss 怎么读

- `[step N]` 的 loss 是**该优化步最后一个 micro-batch** 的 loss，不是 8 条平均；波动大正常，别拿单点判收敛。
- 3 轮 run 采样：step1 2.1606 / 2 1.9572 / 3 2.0250 / 10 2.3127 / 20 1.9288 / 30 1.8887 / 40 1.9811 / 50 2.0315 / 60 2.1692 / 70 2.1966 / 80 1.9918；各 epoch 末步 last：2.2381 / 1.9769 / 1.9035（不同 batch，不能当下降曲线）。
- 全程无 NaN/inf/skip、无 OOM；grad norm 1.2–2.2 正常。好坏以听感+指标为准。

## 8. 评测方案

### 8.1 对照矩阵
- 每个 checkpoint 各 merge 一份 `merged_eN`；同一 `eval_texts_16`、seed42、同一组采样参数。
- 3 个参考各一组：**训练同款轻语参考**、**另一把嗓子（如慵懒版）**、**有声定版参考**。
- `base` 同 ref 同 seed 同 mode 作对照（不同条件的历史基线不可直接比数字）。
- 本次：首轮 6 组（e1/base × 3 参考）96 条；3 轮 run 9 组（e1/e2/e3 × 3 参考）+ base 3 组 = 192 条。

### 8.2 客观指标（只做旁证与警报）
- 每条：dur_s、chars_per_s、voiced_ratio、acf_peak_median、flatness_median、hf_ratio_db、tail60_vs_whole_db、peak、clip_samples、rms_dbfs；CER = faster-whisper large-v3-turbo（zh、beam5、temperature 0、提示词「以下是普通话的句子，请用简体中文转写。」）。
- 警报读法：削波 / 峰值 > 0.98 不行；voiced/ACF 低于语料筛线不判死刑；平坦度骤降/飙升、时长异常长/短 → 查电音/糊/截断。
- **试听包**：`原始/`（直出）+ `等响/`（逐条 RMS 归一到 −23 dBFS，本次最大峰 0.778）；文件名 `EV01_分类_<group>.wav`。
- 听点：像不像目标嗓子在耳边放软了声音；音色/语气在不在；电音/破音/沙沙/句尾硬收/字糊；轮次间变好还是变坏。

### 8.3 本次轮间结果（定版依据）

| 参考 | 组 | voiced | ACF中位 | 时长 s | 语速 字/s | CER | 逐句 voiced 低于 base |
|---|---|---|---|---|---|---|---|
| 轻语（训练同款） | base | .4670 | .5430 | 4.24 | 3.11 | .0276 | — |
| | e1 | .4188 | .4226 | 4.58 | 2.88 | .0276 | 12/16 |
| | **e2（定版）** | **.4168** | **.4186** | 4.58 | **2.86** | .0302 | **13/16** |
| | e3 | .4343 | .4688 | 4.50 | 2.92 | .0332 | 10/16 |
| 慵懒嗓 | base | .5127 | .7255 | 3.45 | 3.78 | .0327 | — |
| | e1/e2/e3 | .5232/.5226/.5187 | .7638/.7489/.7257 | 3.44/3.37/3.39 | 3.81/3.90/3.83 | .0161/.0313/.0382 | 5–7/16 |
| 有声定版 | base | .5435 | .7411 | 3.30 | 3.96 | .0210 | — |
| | e1/e2/e3 | .5525/.5286/.5611 | .7640/.6912/.7627 | 3.29/3.43/3.34 | 3.97/3.82/3.91 | .0434/.0426/.0312 | 4–10/16 |

- 轻语参考：**e1≈e2 最轻语、e3 回撤**（3 轮≈平台，没有越训越轻语）。
- 慵懒嗓：三轮贴着 base 不动（LoRA 没把另一把嗓子变轻语）。
- 有声参考：无一致方向，基本原样。
- 定版：e2；e1 等价备选。全批 clip=0、峰值 ≤0.742、时长 1.84–6.56 s；ASR 无漏句/重复/胡话，错字全是同音/近音。

## 9. 调参与失败处置

| 现象 / 问题 | 处置 |
|---|---|
| 1 epoch 听感 OK 但轻语感不够 | 加轮数 `--epochs 3`；3 轮≈平台（e2 没更深、e3 回撤）→ 再想深要改配置 |
| 3 轮仍不够 / 换参考不迁移 | 改配置（未验证）：lr→2e-5（噪声风险）、加大 r/alpha、targets 加 code_predictor、调混比、补语料/换参考音 |
| 电音/破音/沙沙/字糊/掉音色 | 降 LR `--lr 2e-6 --epochs 1`；或回退上一个好 epoch；不取坏轮 |
| 显存不够 / OOM | `--grad_ckpt`（本次 5.03 GB 用不上）；或减小 batch/长度 |
| 读数据中文崩 UnicodeDecodeError | 设 `PYTHONUTF8=1`（官方 prepare_data.py 的 open 没写 encoding） |
| speaker_encoder dtype 崩 | [F5] 已修：dtype 取 base 权重 |
| merge 后加载报 speech_tokenizer 缺 model.safetensors | `merge_lora.py` 的 `_ignore()` 已修（只忽略顶层主权重） |
| 推理音色/条件不对 | 必须 x_vector_only（默认）；ref 与训练同类（轻语→轻语参考） |
| 想重训 | 无 resume：重头跑；seed 42 可复现；每个 epoch 都独立存 adapter |

## 10. 产物约定

- adapter：`runs/<exp>/epoch{N}/{adapter.safetensors, adapter_config.json, train_meta.json}`（每个约 69.8 MB）
- merged：`runs/<exp>/merged_e{N}/`（约 4.33 GB，含 speech_tokenizer 682 MB）
- eval：`<out-dir>/<group>/{01..16}_s42.wav` + `metrics.json` + `asr.json`
- 试听包：`trial_pack/{原始,等响}/<group>/EVxx_分类_<group>.wav`

## 11. 局限与未验证

- 只有 16 句 held-out、单一 seed42、单模型；数字是旁证。
- lr 2e-5、加大 rank、含 code_predictor、换混比都**未试**。
- `sub_align prev` 只做推理一致性论证，未做 A/B（`--sub_align same` 对照一次 1 epoch 即可验）。
- 未验证长文本/多句生成（max_new_tokens 2048 默认）。
- 指标口径：voiced/ACF/flat 只警报，最终听感由人耳。
