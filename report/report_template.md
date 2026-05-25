# Mini-BLIP2 图像描述生成复现实验报告

## 1. 论文信息

- 论文名称：BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- 论文地址：https://arxiv.org/abs/2301.12597

## 2. 任务说明

本实验复现的任务是图像描述生成 Image Captioning。

输入：图片  
输出：英文 caption

## 3. 数据集

- 数据集名称：Flickr8k
- 数据集地址：https://www.kaggle.com/datasets/adityajn105/flickr8k
- 实际使用数据量：前 200 张图片

## 4. 模型结构

[图像 224x224]
       ↓
[冻结的 ViT-B/32] → 50 tokens × 768维
       ↓
[可训练的 Mini Q‑Former]  ← [文本嵌入投影]（训练时）
(16个可学习查询, 6层, 512维)
       ↓
16 × 512 查询表示
       ↓
[投影层 Linear 512维 → 768维 + LN(层归一化)]
       ↓
16 个 soft prompts
       ↓
[冻结的 OPT-125M] → 生成描述
      ↓
   [训练损失: ITC + ITM + ITG → 阶段2仅 ITG]

### 4.1 Vision Encoder

填写使用的视觉编码器：
openai/clip-vit-base-patch32

### 4.2 Mini Q-Former

说明自己实现的 Mini Q-Former：

- query token 数量：16
- hidden size：512
- Transformer 层数：6
- 是否使用 cross-attention：是，每 2 层插入一次 CrossAttentionBlock（第 2、4、6 层）

### 4.3 Language Decoder

填写使用的语言解码器：
facebook/opt-125m`。

## 5. 训练设置

请填写：

- 训练数据量：160张图片
- epoch：第一阶段 25，第二阶段 25，总共 50
- batch size：4
- learning rate：第一阶段 1e-4，第二阶段 1e-5 
- optimizer：AdamW（betas=(0.9, 0.98)，weight_decay=0.05）                                    
- loss function：阶段1：Loss = ITC + ITM + IT 阶段2：Loss = ITG
- 冻结的模块：VisionEncoder 和 LanguageDecoder
- 训练的模块：MiniQFormer 和 LanguageDecoder.projection（投影层）

## 6. 训练过程

粘贴训练日志或 loss 变化截图。

==================================================
Phase 1: ITC + ITM + ITG, lr=1e-4
==================================================
Epoch 1/25: 100%|████████████████████████████████████████| 200/200 [00:24<00:00,  8.08it/s, loss=4.196, itc=0.761, itm=0.947, itg=2.488]
Epoch 1 | Train loss: 4.5285 (ITC:1.291 ITM:0.779 ITG:2.458) | Val ITG: 7.6891
Epoch 2/25: 100%|████████████████████████████████████████| 200/200 [00:23<00:00,  8.48it/s, loss=3.357, itc=0.426, itm=0.731, itg=2.200]
Epoch 2 | Train loss: 3.5573 (ITC:0.718 ITM:0.649 ITG:2.190) | Val ITG: 8.0423
Epoch 3/25: 100%|████████████████████████████████████████| 200/200 [00:23<00:00,  8.49it/s, loss=2.685, itc=0.135, itm=0.430, itg=2.121]
Epoch 3 | Train loss: 3.0995 (ITC:0.409 ITM:0.556 ITG:2.134) | Val ITG: 8.1197
Epoch 4/25: 100%|████████████████████████████████████████| 200/200 [00:23<00:00,  8.46it/s, loss=2.457, itc=0.090, itm=0.439, itg=1.928]
Epoch 4 | Train loss: 2.9356 (ITC:0.306 ITM:0.528 ITG:2.101) | Val ITG: 8.3877
Epoch 5/25: 100%|████████████████████████████████████████| 200/200 [00:24<00:00,  8.09it/s, loss=2.403, itc=0.077, itm=0.249, itg=2.077]
Epoch 5 | Train loss: 2.8511 (ITC:0.266 ITM:0.493 ITG:2.092) | Val ITG: 8.4631
Epoch 6/25: 100%|████████████████████████████████████████| 200/200 [00:25<00:00,  7.96it/s, loss=3.206, itc=0.514, itm=0.547, itg=2.145]
Epoch 6 | Train loss: 2.7767 (ITC:0.221 ITM:0.479 ITG:2.077) | Val ITG: 8.4144
Epoch 7/25: 100%|████████████████████████████████████████| 200/200 [00:24<00:00,  8.13it/s, loss=2.719, itc=0.136, itm=0.457, itg=2.125]
Epoch 7 | Train loss: 2.7432 (ITC:0.193 ITM:0.479 ITG:2.072) | Val ITG: 8.3379
Epoch 8/25: 100%|████████████████████████████████████████| 200/200 [00:24<00:00,  8.15it/s, loss=2.864, itc=0.116, itm=0.448, itg=2.300]
Epoch 8 | Train loss: 2.7165 (ITC:0.193 ITM:0.458 ITG:2.066) | Val ITG: 8.3459
Epoch 9/25: 100%|████████████████████████████████████████| 200/200 [00:24<00:00,  8.08it/s, loss=2.250, itc=0.354, itm=0.185, itg=1.711]
Epoch 9 | Train loss: 2.6907 (ITC:0.163 ITM:0.469 ITG:2.059) | Val ITG: 8.5219
Epoch 10/25: 100%|███████████████████████████████████████| 200/200 [00:23<00:00,  8.46it/s, loss=2.638, itc=0.048, itm=0.263, itg=2.326]
Epoch 10 | Train loss: 2.6906 (ITC:0.150 ITM:0.480 ITG:2.061) | Val ITG: 8.5626
Epoch 11/25: 100%|███████████████████████████████████████| 200/200 [00:23<00:00,  8.35it/s, loss=2.709, itc=0.025, itm=0.741, itg=1.943]
Epoch 11 | Train loss: 2.6498 (ITC:0.148 ITM:0.445 ITG:2.057) | Val ITG: 8.4460
Early stopping at epoch 11
Loaded checkpoint from epoch 1

==================================================
Phase 2: ITG only, lr=1e-5
==================================================
Epoch 1/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.52it/s, loss=3.953]
Epoch 26 | Train ITG: 4.7716 | Val ITG: 4.1409
Epoch 2/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.39it/s, loss=3.587]
Epoch 27 | Train ITG: 4.0294 | Val ITG: 3.8421
Epoch 3/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.34it/s, loss=3.766]
Epoch 28 | Train ITG: 3.6744 | Val ITG: 3.5773
Epoch 4/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.38it/s, loss=3.517]
Epoch 29 | Train ITG: 3.5238 | Val ITG: 3.4803
Epoch 5/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.44it/s, loss=3.800]
Epoch 30 | Train ITG: 3.4382 | Val ITG: 3.4362
Epoch 6/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.34it/s, loss=3.314]
Epoch 31 | Train ITG: 3.3781 | Val ITG: 3.3964
Epoch 7/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.40it/s, loss=3.034]
Epoch 32 | Train ITG: 3.3292 | Val ITG: 3.3607
Epoch 8/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.48it/s, loss=3.148]
Epoch 33 | Train ITG: 3.2848 | Val ITG: 3.3344
Epoch 9/25: 100%|█████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.25it/s, loss=3.261]
Epoch 34 | Train ITG: 3.2455 | Val ITG: 3.3270
Epoch 10/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.50it/s, loss=3.474]
Epoch 35 | Train ITG: 3.2094 | Val ITG: 3.3222
Epoch 11/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.38it/s, loss=3.001]
Epoch 36 | Train ITG: 3.1786 | Val ITG: 3.3142
Epoch 12/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.53it/s, loss=3.125]
Epoch 37 | Train ITG: 3.1443 | Val ITG: 3.3033
Epoch 13/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.37it/s, loss=3.163]
Epoch 38 | Train ITG: 3.1144 | Val ITG: 3.2936
Epoch 14/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.52it/s, loss=3.469]
Epoch 39 | Train ITG: 3.0848 | Val ITG: 3.2992
Epoch 15/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.34it/s, loss=2.890]
Epoch 40 | Train ITG: 3.0570 | Val ITG: 3.2994
Epoch 16/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.29it/s, loss=3.076]
Epoch 41 | Train ITG: 3.0357 | Val ITG: 3.2942
Epoch 17/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.41it/s, loss=2.890]
Epoch 42 | Train ITG: 3.0114 | Val ITG: 3.3040
Epoch 18/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.52it/s, loss=2.779]
Epoch 43 | Train ITG: 2.9942 | Val ITG: 3.3002
Epoch 19/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.12it/s, loss=2.816]
Epoch 44 | Train ITG: 2.9685 | Val ITG: 3.3150
Epoch 20/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.29it/s, loss=2.928]
Epoch 45 | Train ITG: 2.9511 | Val ITG: 3.3035
Epoch 21/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.30it/s, loss=2.942]
Epoch 46 | Train ITG: 2.9300 | Val ITG: 3.2964
Epoch 22/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.43it/s, loss=2.935]
Epoch 47 | Train ITG: 2.9179 | Val ITG: 3.2841
Epoch 23/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.27it/s, loss=2.926]
Epoch 48 | Train ITG: 2.8987 | Val ITG: 3.3029
Epoch 24/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.20it/s, loss=2.894]
Epoch 49 | Train ITG: 2.8820 | Val ITG: 3.2855
Epoch 25/25: 100%|████████████████████████████████████████████████████████████████████████| 200/200 [00:17<00:00, 11.29it/s, loss=2.986]
Epoch 50 | Train ITG: 2.8707 | Val ITG: 3.3054

Training complete. Best val loss: 3.2841
Checkpoints saved to: ./checkpoints

## 7. 生成结果展示

至少展示 3—5 个例子。

============================================================
Evaluating on 5 validation samples
============================================================

--- Sample 1 ---
Image:     1178705300_c224d9a4f1.jpg
GT[1]:     a brown dog jumping into a pool after a bloe ball .
  [2]:     A dog in the air above the swimming pool .
  [3]:     A dog jumps into a backyard pool .
  [4]:     A tan colored dog is jumping into an outdoor pool .
  [5]:     A tan colored dog leaps into the inground pool .
Generated: A dog swimming in a pool of water .
![alt text](1178705300_c224d9a4f1.jpg)

--- Sample 2 ---
Image:     118187095_d422383c81.jpg
GT[1]:     Parents are pushing little children in red car carts .
  [2]:     twin boys being pushed in small car shaped strollers in a parade
  [3]:     Twin toddlers dressed alike being pushed in plastic car strollers in a parade
  [4]:     Two children ride in toy cars .
  [5]:     Two kids being pushed in car shaped strollers in a parade .
Generated: A young man wearing a blue shirt and a blue baseball cap is jumping in front of a yellow bus .
![alt text](118187095_d422383c81.jpg)

--- Sample 3 ---
Image:     118309463_a532b75be9.jpg
GT[1]:     A boys baseball team wear their uniforms .
  [2]:     A small boy smiles as he stands with others wearing the same black hats .
  [3]:     Children sporting their Florida Dolphin caps .
  [4]:     The boys are all wearing the same baseball hats .
  [5]:     Three boys wearing Florida Marlins hats .
Generated: A young boy wearing a red shirt and a black hat is wearing a black helmet .
![alt text](118309463_a532b75be9.jpg)

--- Sample 4 ---
Image:     1184967930_9e29ce380d.jpg
GT[1]:     A brown dog running through the grass and flowers .
  [2]:     A dog in a field .
  [3]:     A dog running in a field of grass and flowers .
  [4]:     A dog running in shrubbery along a stream .
  [5]:     A dog walks through a field .
Generated: A black and white dog is running through a field .
![alt text](1184967930_9e29ce380d.jpg)

--- Sample 5 ---
Image:     1187435567_18173c148b.jpg
GT[1]:     A small brown and black dog
  [2]:     A small brown and black dog playing with a toy
  [3]:     A small dog plays with a toy on top of a white blanket .
  [4]:     "A small , shaggy dog playing with a toy on a blanket ."
  [5]:     Terrier dog playing with toy on blanket
Generated: A brown and black dog is playing with a red and white toy .
![alt text](1187435567_18173c148b.jpg)

## 8. 总结

请简要说明：

- 是否成功跑通训练：是
- 生成效果如何：生成的描述可以成功抓住需要描述的主体和主要场景，但是在细节方面或者主体做出的动作有点不符。
- 遇到了什么问题：加载vision_encoder时加载失败，估计是vpn问题，后来改为清华镜像网站加载。
- 如果继续改进，可以怎么做：
扩大数据规模：目前仅使用 Flickr8k 前 200 张图片。可以扩展更多的数据集，来提升泛化能力。也可以采用更多的数据增强策略。
改善模型结构：当前 Q-Former 容量为 6 层 / 512 hidden / 16 queries，可以增加到论文级别的 12 层 / 768 hidden / 32 queries，提升模型能力。也可以替换更强的语言解码器。
调节参数：可尝试不同参数设置，找到最优设置。

## 9. AI 对话过程记录

请填写本次复现过程中与 AI 工具的对话记录（对应 requirements.md 第 9.1 节）。

- 录制工具：例如 entir.io
- 对话链接：entire/metadata/prompt.txt
- 使用的 AI 模型：deepseek
- 累计对话时长 / 会话数：21次会话

简要说明 AI 在哪些环节给了帮助、哪些地方是自己独立完成或推翻了 AI 的建议（2—4 句话即可）：

```text
AI主要在帮我构建代码方面提供了帮助。我自己独立完成的主要是在让AI帮我写模型架构时，我提前设置好需要的各个模块的参数，以及一些细节。
```

## 10. Git 提交记录

请填写本次复现的代码仓库与提交历史（对应 requirements.md 第 9.2 节）。

- 仓库地址：
- 总 commit 数：13

粘贴 `git log --oneline` 输出（或截图）：

```text
6e40893 feat: add caption generation script with post-processing cleanup
cb7b30d feat: add two-phase training loop with early stopping
4dc4350 feat: implement ITC, ITM, and ITG combined loss functions
31ef4d6 feat: add projection layer and frozen OPT-125m language decoder
4cb8d39 feat: implement Mini Q-Former with dual image/text paths and ITM head
be2ada5 feat: add frozen CLIP ViT-B/32 vision encoder with HF mirror
b444b65 feat: add Flickr8k dataset loader with train/val split
58918db chore: add .gitignore to exclude data, checkpoints, and IDE files
b6011ba Translate README to Chinese and document data/ folder
edac08a Add empty data/ placeholder
674cc47 Add code/ placeholder so the directory appears in the repo
54a0028 Add anti-cheat requirements: AI chat log and granular git commits
d6cb42d Add Mini-BLIP2 reproduction brief
```
