# 文档入口

- **G2a正在执行：**[官方ViZDoom环境与服务实测](gamer-g2a-vizdoom.md)，[初学者第07篇](tutorials/07-gamer-official-environment.md)。六个CPU工程回合及609步物理重放已完成，原模型正式20种子成绩仍单独验收；官方原正文历史与规范化执行反馈分别声明。

- **当前下一项G2a：**[研究计划与执行清单](research-plan.md)、[阶段路线图](roadmap.md)、[恢复任务提示词](restart-2026-12-01.md)。G1a有限接口证据收口，G1b官方任务能力待测；优先审查ViZDoom暂停式子集，可靠低分也可形成基线。教学见[第06篇计划修正](tutorials/06-gamer-constraints-and-scale.md#计划修正2026-12-01)。本次只调整计划，未运行官方回合。

- **G1 完整六组控制约束与规模对照：**[冻结设计、结果和审计](gamer-g1-constrained-decoding.md)，[初学者第06篇](tutorials/06-gamer-constraints-and-scale.md)。约束合规与原模型任务判断分别统计，离线反事实不算实际回合。

- **G1 后续控制/历史对照：**[冻结设计、实际结果和审计](gamer-g1-controls-history.md)，明确规则未稳定改善，空动作与复述历史单列；[初学者第05篇](tutorials/05-gamer-controls-history.md)。G1整体未通过。

- **G1 首次真实推理：**[结果、失败与复现命令](gamer-g1.md)。格式 3/3、控制合规 1/3，G1 整体未通过；[初学者第04篇](tutorials/04-gamer-first-inference.md)。

- **G0 已交付：**[上游审计](upstream-audit.md)、[本地运行规格与下一步命令](local-reproduction.md)、[初学者第03篇](tutorials/03-gamer-g0.md)。G1 后续结果见上方，整体验收未通过。

- **当前起点：[2026-12-01 重启与首个任务](restart-2026-12-01.md)**，含独立边界、术语与新对话提示词。

本仓库当前为 Gamer Reproduction Lab，先本地复现公开组件；旧 GameScaling 训练、音频与延迟资料保留为历史证据。

- **初学者先读：[学习入口](tutorials/00-learning-guide.md)**，含实际实验经过、术语解释和成绩解读；后续随里程碑更新。

- [2026-10-27 夜间结果](overnight-results-2026-10-27.md)：A–F实际完成范围、关键结果/失败、版本、复现入口及后续边界。

- [架构](architecture.md)：组件、现状与规划边界。
- [开发](development.md)：环境、测试与平台限制。
- [研究计划](research-plan.md)与[路线图](roadmap.md)：假设、对照和验收。
- [数据协议](data-contract.md)：输入、时间、单位、权限边界和评测。
- [环境反馈](feedback.md)：自行生成的玩具任务、真实动作窗口、可重放账本与专家采集。
- [一步奖励学习](feedback-learning.md)：首键 SFT 与真实环境奖励学习的输入、预算及评测合同。
- [音频派生视觉输入](audio-vision.md)：因果 WAV、双图模型适配、缺失与交换消融，明确虚拟传感器边界。
- [原解码器平衡音频训练](audio-batch.md)：两组各200次实际 LoRA 更新、完整恢复/导出审计与预先冻结的质量和 RGB 保留对照。
- [RGB 重放对照](audio-replay.md)：相同音频父状态/目标，追加RGB目标的实际64步训练与完整模态、保留对照。
- [冻结视觉读出](vision-readout.md)：独立任务头、训练来源/恢复与实际动作对照，不替代原模型解码器。
- [频谱特征缓存](spectral-cache.md)：固定头的交替离线/实际延迟对照，包含真实 P95 退化与缓存因果审计。
- [RGB 策略保留](retention.md)：五个固定策略的真实回报、原成功回合退化及无信息分母处理。
- [迁移](migration.md)：固定来源与旧工程的连续性。
- [共享维护](shared-engineering.md)：可独立克隆的版本化工程副本。
- [发布规则](repository-policy.md)：源码白名单与 GitHub 约定。

本地蒙德城区素材接入与独立 UE 副本见 [场景接入说明](local-scenes.md)。
