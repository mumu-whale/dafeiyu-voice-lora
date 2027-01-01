# 试听 Demo · 大肥鱼轻语 LoRA v1.0.0

- 模型：定版 `merged_e2`（LoRA e2 合并进 Qwen3-TTS-12Hz-1.7B-Base）
- 参考音：轻语参考（seed23，与训练同款；音频未随仓库发布）
- 推理：`src/infer_lora_merged.py` 默认设置（x_vector_only、seed 42、temp 1.0、top_k 50、top_p .95、rep 1.05）
- 音量：逐条 RMS 归一到 −23 dBFS（不改音色/内容）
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

- 听点：e2 比 base **更气声、更慢**（voiced .417 / ACF .419 / 2.86 字/s；base .467 / .543 / 3.11），是**带气声的轻声念白**，不是纯无声的气声耳语。
- 01「登场」是新写的句子（不在训练/评测文本里）；02–07 来自 held-out 评测集 EV01/03/04/06/07/08。
- 声线：沐沐（大肥鱼）｜大肥鱼轻语 LoRA v1.0.0｜原作者：木鲸（mumu-whale）｜https://github.com/mumu-whale/dafeiyu-voice-lora
