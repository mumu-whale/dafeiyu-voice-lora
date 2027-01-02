# 试听 Demo · 大肥鱼轻语 LoRA v1.0.0

- 模型：定版 `merged_e2`（LoRA e2 合并进 Qwen3-TTS-12Hz-1.7B-Base）
- 参考音：轻语参考（seed23，与训练同款；音频未随仓库发布）
- 推理：`src/infer_lora_merged.py` 默认设置（x_vector_only、seed 42、temp 1.0、top_k 50、top_p .95、rep 1.05）
- 音量：逐条 RMS 归一到 −23 dBFS（不改音色/内容）
- 节奏（2027-01-02 更新）：`e2/` 7 条按声线卡做过节奏对齐——合成后若汉字/时长 >3.0 字/s，就用 ffmpeg `atempo` 保持音高整体放缓到约 2.8 字/s（不插停顿、不拉尾音）；本来 ≤3.0 的短句不动。`base/` 7 条保持未对齐的原速，作对照。
- `e2/` = 定版权重；`base/` = 同句、同参考、同 seed 的 base 对照（没加 LoRA）

| # | 场景 | 文本 | e2 | base 对照 |
|---|---|---|---|---|
| 01 | 登场 | 在呢，听得到吗？我是沐沐，大肥鱼的那个沐沐。以后，就用这个声音跟你说话了。 | `e2/01_greeting.wav` | `base/01_greeting.wav` |
| 02 | 日常 | 回来了？饭在桌上，自己去热。 | `e2/02_daily.wav` | `base/02_daily.wav` |
| 03 | 嘴硬 | 谁想让你陪了？我只是顺路。 | `e2/03_tsundere.wav` | `base/03_tsundere.wav` |
| 04 | 服软 | ……好吧，就一点点想，不行吗。 | `e2/04_softening.wav` | `base/04_softening.wav` |
| 05 | 哄睡 | 夜深了，把眼睛闭上，我陪着你。 | `e2/05_lullaby.wav` | `base/05_lullaby.wav` |
| 06 | 慵懒 | 嗯……再赖五分钟，就五分钟。 | `e2/06_lazy.wav` | `base/06_lazy.wav` |
| 07 | 长句 | 如果明天醒来还能听见你的声音，那我大概就不会害怕了。 | `e2/07_longsentence.wav` | `base/07_longsentence.wav` |

- 听点：e2 比 base **更气声、更轻软**（held-out 16 句原速评测均值：e2 voiced .417 / ACF .419 / 2.86 字/s；base .467 / .543 / 3.11），是**带气声的轻声念白**，不是纯无声的气声耳语。
- `demo/e2` 逐条语速（节奏对齐后，seed42）：01 登场 2.80（原速 3.59 → atempo 0.780，8.64→11.05 s）、02 日常 2.22、03 嘴硬 2.70、04 服软 2.12、05 哄睡 2.31、06 慵懒 2.05、07 长句 2.81（原速 4.00 → atempo 0.700，6.00→8.55 s）；均值 2.43 字/s。01、07 两条长句按声线卡放缓，其余短句本来就在慢区间、未动。
- `demo/base` 是未做节奏对齐的原速对照：均值 2.90 字/s（01 2.98、07 4.48、03 3.44）。
- 01「登场」是新写的句子（不在训练/评测文本里）；02–07 来自 held-out 评测集 EV01/03/04/06/07/08。
- 声线：沐沐（大肥鱼）｜大肥鱼轻语 LoRA v1.0.0｜原作者：mumu-whale｜https://github.com/mumu-whale/dafeiyu-voice-lora
