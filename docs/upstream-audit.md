# Gamer G0：公开组件审计

核查日期：2026-12-01（北京时间）。本次只读取公开网页/API、Git 树和本地文件，不下载权重或评测包。对应 [Issue #44](https://github.com/Ziran-Ziran/gamescaling-agent-lab/issues/44)。结论：可以继续做公开 CPT 的保存帧基线；目前不能完整复现星铁 Gamer-SFT/RL 或官方 Streaming-vLLM。G0 是资料和可行性审计，G1 模型推理尚未验收。

## 固定证据与版本

| 来源 | 本次固定版本与日期（UTC） | 核查方法 |
|---|---|---|
| [Gamer 官方仓库](https://github.com/RainBowLuoCS/Gamer/tree/69a4f980c48e34a953d20b8ff4e44b0f1597791a) | `69a4f980c48e34a953d20b8ff4e44b0f1597791a`，2026-11-16 05:39:21 | commits API + 完整 recursive tree（truncated=false）+ readme/LICENSE |
| [Gamer 论文](https://arxiv.org/abs/2611.18397) / [固定 HTML](https://arxiv.org/html/2611.18397v3) | 最新 v3，2026-11-18 14:19:10；v1 11-13，v2 11-17 | abs 提交历史与 v3 方法正文 |
| [项目页](https://mihoyo-gamer.github.io/) | 2026-12-01 读取，动态页无固定 revision | 核对开放声明，页内容不当成代码发布 |
| [GameScaling CPT 客户端及评测](https://github.com/THUSI-Lab/GameScaling/tree/6166c94c9c8803524e8e9636680e69942e9fbfaa) | 最新 `6166c94c9c8803524e8e9636680e69942e9fbfaa`，2026-11-30 14:22:52 | commits/tree API、requirements、evaluation/README 与第三方声明 |
| [HF 总入口](https://huggingface.co/THUSI-Lab/GameScaling/tree/7fdfd10f3377b004e647812989568d2070993aa6) | `7fdfd10f3377b004e647812989568d2070993aa6`，2026-11-30 14:23:46 | HF model API；这是客户端/模型说明入口，不能把入口当单一权重 |

下表从 [官方集合](https://huggingface.co/collections/THUSI-Lab/gamescaling-model) 与各模型 API 的 sha、lastModified、cardData 交叉核对。均为 Qwen3.5 系列 CPT，模型卡声明 Apache-2.0，gated=false；S1/S3 是 CPT 数据配比条件，不是 Gamer 的 SFT/RL 阶段。日期表示仓库最后修改时间，不能据此断言当天重新训练了权重。

| THUSI-Lab 模型仓库 | 当前 revision | 最后修改（UTC，2026-11-30） |
|---|---|---|
| [GameScaling-0.8B-S1](https://huggingface.co/THUSI-Lab/GameScaling-0.8B-S1/tree/c8361593394a194e494861a3664415b166ed3924) | `c8361593394a194e494861a3664415b166ed3924` | 14:23:49 |
| [GameScaling-0.8B-S3](https://huggingface.co/THUSI-Lab/GameScaling-0.8B-S3/tree/8ae8e508dcf84581d29b7a82412f144d89f794e5) | `8ae8e508dcf84581d29b7a82412f144d89f794e5` | 14:23:52 |
| [GameScaling-2B-S1](https://huggingface.co/THUSI-Lab/GameScaling-2B-S1/tree/6548c6cdf8c0b6a4725030e6b6e212257450c518) | `6548c6cdf8c0b6a4725030e6b6e212257450c518` | 14:23:56 |
| [GameScaling-2B-S3](https://huggingface.co/THUSI-Lab/GameScaling-2B-S3/tree/e64745f5385d6d82b8054ccd30ae96738fa739b8) | `e64745f5385d6d82b8054ccd30ae96738fa739b8` | 14:24:11 |
| [GameScaling-9B-S1](https://huggingface.co/THUSI-Lab/GameScaling-9B-S1/tree/2a453a1f6a5c7755cf850d6b1b9a56519ee3eae3) | `2a453a1f6a5c7755cf850d6b1b9a56519ee3eae3` | 14:24:15 |
| [GameScaling-9B-S3](https://huggingface.co/THUSI-Lab/GameScaling-9B-S3/tree/be2c41fc15cf6fdf6ac710a0cb78d8dd462c35ec) | `be2c41fc15cf6fdf6ac710a0cb78d8dd462c35ec` | 14:24:18 |
| [GameScaling-27B-S1](https://huggingface.co/THUSI-Lab/GameScaling-27B-S1/tree/4a1b43ce4fe2f32e0cb91efc2fc59200fa10ba52) | `4a1b43ce4fe2f32e0cb91efc2fc59200fa10ba52` | 14:24:21 |
| [GameScaling-27B-S3](https://huggingface.co/THUSI-Lab/GameScaling-27B-S3/tree/25d1800ca0a31f0fd6ed85deec373657515facba) | `25d1800ca0a31f0fd6ed85deec373657515facba` | 14:24:44 |

## 可得性矩阵

“可直接运行”仅表示存在对应入口及所需本地文件，不表示本轮运行过模型；资源预算见 [本地规格](local-reproduction.md)。

| 组件 | 公开实物与范围 | 本地判定 / 缺口 |
|---|---|---|
| Gamer 系统提示词、动作合同 | 固定 readme 的 System Prompt/Action Format | 可读取、离线核对；G1 须保持模板，只填游戏名/规则/键位 |
| Gamer 完整训练/部署代码 | 树中为 LICENSE、readme、assets、streaming-vllm/readme；没有训练器/可执行服务 | 未开放；不能由论文方法描述推断有可运行 recipe |
| Streaming-vLLM | [占位 readme](https://github.com/RainBowLuoCS/Gamer/blob/69a4f980c48e34a953d20b8ff4e44b0f1597791a/streaming-vllm/readme.md) 明示 Coming soon | 未开放；普通 vLLM、Transformers、手写缓存都不是官方流式引擎 |
| CPT 权重 | 上述八个 GameScaling 检查点；0.8B-S3 已有本地 BF16 文件 | 可作为最小保存帧运行候选，仍需 G1 推理验收 |
| 星铁数据及相关检查点 | [官方开放声明](https://mihoyo-gamer.github.io/#results)：不公开星铁数据及其上训练/微调的任何检查点 | 未开放；不能声称取得 Gamer 星铁 CPT/SFT/RL 全套 |
| CPT 原始训练语料、完整训练配方 | 模型卡说明来源/训练规模，但公开客户端不是原始语料或训练代码 | 所核查入口未提供完整训练集/训练代码；无法从零等价重训 |
| CPT 客户端 | gamescaling/action.py、policy.py、prompt.py、keymaps.py、serve 脚本 | 需适配：本机旧提交与当前上游不同，不能覆盖旧副本 |
| 公开评测代码 | evaluation/ 下 OpenHA、ViZDoom、OGA、GameWorld | 需适配且游戏运行时/部分资产另取；不是星铁任务/奖励后端 |
| 星铁 SFT 标注、TA-GRPO、任务 reset/奖励系统 | 论文描述方法，无相应完整实现/数据交付于当前 Gamer 树 | 未开放；本地玩具 SFT/一步 bandit 不等同 TA-GRPO |

## 评测与许可边界

[固定版评测说明](https://github.com/THUSI-Lab/GameScaling/blob/6166c94c9c8803524e8e9636680e69942e9fbfaa/evaluation/README.md) 的默认入口是暂停式：ViZDoom/OGA 的 pdq、GameWorld 的 paused、OpenHA 的 stop。ViZDoom 的旧 rt 在推理时暂停，再补偿推进，不是论文修正后持续运行的实时实现；GameWorld 是 34 游戏/170 任务/每任务 100 步，不是当前 400 任务集。不能用这些默认命令直接申报所有论文指标。

Gamer 仓库 LICENSE 为 Apache-2.0；CPT 模型卡亦标 Apache-2.0；论文页面链接 CC BY-NC-SA 4.0。三者分开登记，本仓库不因此增加许可证或复制论文、展示图片/视频。后续若复制提示词或代码，保留来源、版权与适用 NOTICE，并先核实各文件授权。

[评测第三方声明](https://github.com/THUSI-Lab/GameScaling/blob/6166c94c9c8803524e8e9636680e69942e9fbfaa/evaluation/THIRD_PARTY_NOTICES.md) 单独列出 OpenHA/MIT、OGA/Apache-2.0、DFP 地图/MIT、ViZDoom 多来源条款；GameWorld 在所查上游提交未找到独立许可声明。UE 构建、浏览器游戏、引擎、基础 WAD、字体、权重不包含在评测源码包内。当前不复制这些内容，源码可见不自动证明所有资产可再发布。

## 更新与退出规则

重新审计时先查默认分支 HEAD、论文提交历史、模型 revision 和实际文件树，不能沿用本表的“最新”。本地旧快照不得静默覆盖。新增资源独立核验授权/哈希，再更新本表和路线图。

当前退出 G0 的依据是范围、版本、已有资产和下一步验收已写明，并完成本仓库离线检查。退出不依赖 SITP/SLAM/UE，也不要求等待 Streaming-vLLM。G1 首选已有 0.8B-S3；更大模型、量化、引擎重实现和训练分别立项，不改写历史负结果。
