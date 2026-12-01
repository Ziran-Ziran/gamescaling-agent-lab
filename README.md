# Gamer Reproduction Lab

**当前目标（2026-12-01）：先在本地复现 Gamer 的公开组件与实际任务链路，再研究长期记忆、实时执行和后训练。** 与 SITP、SLAM 和 UE5 完全独立。暂保留 gamescaling-agent-lab 仓库 URL 与旧代码标识以兼容历史；旧多模态/玩具训练结果保留，但不算 Gamer 复现。

先读[研究计划](docs/research-plan.md)、[当前路线图](docs/roadmap.md)和[恢复入口](docs/restart-2026-12-01.md)。**当前下一项为G2a官方公开任务暂停式基线，优先审查ViZDoom最小任务。** G1a有限接口链路已验证；G1b官方任务能力与完整星铁Gamer尚未验收。自建玩具题达标不再作为接入官方环境的前提。两个项目分别开发、评测和发布，不互相等待；共享机器的重任务互斥运行。

原神/蒙德源素材、独立场景副本、采集、模型、旧代码与失败结果保留在原位置；不因转向删除或覆盖，也不上传 Git。

G2a已进入[官方ViZDoom环境与服务验证](docs/gamer-g2a-vizdoom.md)：六个CPU工程回合/609步已独立重放，原始0.8B/2B服务探针成功，正式模型成绩继续单独验收。教学见[第07篇](docs/tutorials/07-gamer-official-environment.md)。

2026-12-01 [G1 首次保存帧推理](docs/gamer-g1.md)已实际完成：原生 BF16 三帧格式有效 3/3，任务控制合规仅 1/3；当时没有执行动作，G1整体未通过。该历史结论保留，当前按上方拆分验收推进。初学者见[第04篇](docs/tutorials/04-gamer-first-inference.md)。

后续[G1 冻结控制与真实历史对照](docs/gamer-g1-controls-history.md)保留完整失败：明确规则未稳定改善控制合规，贪心大量空动作，专家历史有复述倾向；另完成逐样本种子敏感性、输入张量指纹及原生环境兼容核查。该轮没有游戏输入。初学者见[第05篇](docs/tutorials/05-gamer-controls-history.md)。

本轮继续[完整六组控制约束与公开2B规模对照](docs/gamer-g1-constrained-decoding.md)，区分生成器保证的合规、模型选路和离线一步反事实结果；同步[第06篇教学](docs/tutorials/06-gamer-constraints-and-scale.md)。用户已取消非必要的阶段禁令，具体实验仍固定版本、预算和停止条件；G0原审计范围保留为历史事实。

## 可复用的既有实现与证据边界

- **已有实现：**截图到官方策略的桥接、动作过滤、有限会话、执行历史反馈；新增可审计 RGB 轨迹转换、保存图评测、PEFT LoRA 训练入口、优化器/RNG 检查点恢复及重任务互斥限时包装器。
- **已验证范围：**离线合同与控制器回归、CPU 恢复一致性和同硬件确定性 4 步 GPU 恢复；本地官方 0.8B 已完成合成冒烟及自有玩具环境真实专家记录上的 128 步 LoRA。冻结实际回合中 reach 2/4→4/4、hazard 0/4→4/4、keydoor 0/4→3/4；规则简单且推理期间暂停，详见[反馈与适配结果](docs/feedback.md)。
- **反馈学习：**原始 0.8B 上已实际完成同初始化/同 128 更新预算的首键 SFT 与一步奖励学习。冻结主评测两者均 reach 16/16、hazard 12/16；钥匙门迁移为 6/8 与 7/8，且共同出现四个原模型成功后失败的 hazard 样本，见[方法、成本和失败](docs/feedback-learning.md)。
- **尚待验证：**商业游戏任务收益、原能力保持、广泛跨游戏泛化、顺序强化学习、原生额外模态理解、真实任务的多模态收益及低延迟调度；受控玩具结果不能替代这些结论。

上述结果继续有效，但仅限原实验条件。当前G0已交付，按新路线推进官方暂停式基线；基线可靠后再决定有限诊断、小预算SFT或记忆/实时工作。音频融合、新任务头与旧玩具反馈训练退出近期队列。

## 离线开始

推荐 Python 3.12；先确认本机 Git、Python 路径和版本。只克隆本仓库即可运行以下检查，不需要兄弟仓库、GPU、游戏、模型或 UE。

```powershell
git clone https://github.com/Ziran-Ziran/gamescaling-agent-lab.git
cd gamescaling-agent-lab
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v

.venv\Scripts\python.exe scripts/validate_project.py
.venv\Scripts\python.exe scripts/sync_engineering.py
.venv\Scripts\python.exe scripts/check_repository.py
git diff --check
```

Linux/macOS 将解释器路径换成 `.venv/bin/python`。完整控制器测试以 Windows 为准；缺少官方 gamescaling 包时部分集成测试会跳过，不能据此宣称模型接口已验收。

`experiments/*.json` 是**设计阶段的研究配置**，尚未绑定数据或训练/导航执行器；`validate_project.py` 只检查配置与数据边界，不启动实验。

独立可运行的训练/评测 CLI 与这些设计配置分开：见[离线轨迹、RGB 评测与 LoRA 训练](docs/training.md)。需要已有本地模型和项目专用训练环境，重任务先通过共用锁；没有训练授权与真实反馈时只运行明确标注的合成冒烟。

额外模态提供音频因果窗口/缺失掩码、小型 CPU 冒烟和[实际 0.8B 音频频谱双图 LoRA 实验](docs/audio-vision.md)。后者实际训练 128 步，但八种主评测条件均 8/16、动作全为 A，没有建立融合收益；它也不是原生波形或真实游戏音频理解。

[原解码器平衡音频训练](docs/audio-batch.md)进一步完成两组各200次实际 LoRA 更新、逐位恢复及完整导出审计。冻结1024实际回合中，两组在迁移和同规则新上下文均对齐16/16、交换音频0/16、单模态/缺失等各8/16，支持本人工任务的联合输入利用；两种组批总分相同，没有方法优劣结论。后续160局标准 RGB 保留对照中，两组均只保留3/7原 reach 成功与2/6原 hazard 成功。它使用视觉频谱图片，仍不是原生音频或商业游戏理解。

[同父状态的 RGB 重放对照](docs/audio-replay.md)再完成两组各64更新及320实际回合。重放恢复4/4原 reach 成功，但 hazard 虽达到6/8，仍保留0/2原成功；音频迁移对齐由8/8降为6/8。收益、具体退化和额外标签/计算成本一起报告，不称为整体遗忘已解决。

后续[冻结视觉读出诊断](docs/vision-readout.md)已完成四组各200次 CPU 更新及2048个实际消融回合。联合 MLP 在两套对齐条件各32/32、交换音频后各0/32，单模态各16/32；这支持人工任务的联合表示可读性。该入口跳过原语言/动作解码器，不把新头结果当作 LoRA 已学会融合。

同一固定读出的[频谱缓存对照](docs/spectral-cache.md)完成96对离线请求和32对实际回合，特征、logits、动作完全一致且实际成功率均32/32。离线处理 P50 为131.47→94.70ms；实际观测到动作开始 P50 为210.69→195.02ms，但 P95 为243.26→258.71ms，尾延迟没有改善。人工重复频谱命中率不代表真实音频。

[五策略 RGB 保留矩阵](docs/retention.md)另完成200实际回合、386动作。分类 SFT/bandit 的 hazard 平均分提高，但各自只保留1/5原成功回合；音频 LoRA 在 RGB 干预下还损伤4个原 reach 成功。报告具体退化种子及原成功分母，不把原模型0成功的套件称为保持能力。

## 可选的本地场景

已提供[两项目本地场景接入](docs/local-scenes.md)：共用源素材登记，各自维护独立 UE 实验副本；素材与本机绑定不上传 Git，也不构成训练或导航已验收。

## 工程入口

- [架构与模块边界](docs/architecture.md)、[开发与平台限制](docs/development.md)
- [研究问题与实验设计](docs/research-plan.md)、[阶段路线图](docs/roadmap.md)
- [输入、时间、模态和评测协议](docs/data-contract.md)
- [固定策略推理执行与延迟对照](docs/latency.md)
- [自行生成的无界面任务与反馈账本](docs/feedback.md)
- [一步实际奖励学习与监督对照](docs/feedback-learning.md)
- [分拆来源与本地数据处理](docs/migration.md)、[共享工程工具维护](docs/shared-engineering.md)
- [贡献指南](CONTRIBUTING.md)、[发布范围](docs/repository-policy.md)、[授权说明](NOTICE.md)

原始混合项目保留为历史来源，本仓库不复制其私人日志、论文资料、资产、数据和模型；公开源码按固定提交导出。
