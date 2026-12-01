# G2a：官方ViZDoom暂停式本地基线

开始日期：2026-12-01（北京时间）。执行[调整后的研究计划](research-plan.md)，对应[Issue #54](https://github.com/Ziran-Ziran/gamescaling-agent-lab/issues/54)。先验收环境，再冻结原始CPT回合；本页先登记实现和验收，实际结果另列。旧资产、1184条保存帧实验及负结果原地保留。

## 当前暂停位置（2026-12-02 01:25，北京时间）

用户要求今天停止，已停止队列、退出本轮模型服务和采样进程并释放本轮共享锁；没有设置自动恢复。40/40个正式CPU对照已完成，模型为7/40个回合完成且独立审计通过，共1782次正式模型请求重建。第7回合恰在停止生效前完成，暂停发生在作业之间，没有被截断的模型回合；剩余33个未运行，不能补零或验收完整80回合基线，G1b结论待完整矩阵。

已完成模型回合：0.8B的20261210、20269129、20277048；2B的20261210、20269129、20277048、20284967。下一未运行项是0.8B/20284967，之后继续原交替顺序。队列末尾`KeyboardInterrupt`源于用户叫停，不是模型、引擎或HTTP错误；原队列日志及全部标记保留，不改写为意外失败。

恢复时先重新核实设备、源码/清单哈希、7个作业标记与1782次审计覆盖，不重跑或覆盖已完成项。原清单的最晚启动窗口将到期，需明确登记新的运行窗口及其与原预注册的关系；保持任务、20种子、模型、采样、评分门槛与既有结果不变，不能直接重启会创建同名目录的旧协调器。所有素材、权重、旧源码、负结果和原始账本原地保留。草稿[PR #55](https://github.com/Ziran-Ziran/gamescaling-agent-lab/pull/55)保留未完成状态。

## 当前核实与实现选择

设备LAPTOP-8GS4N5SG，Windows10.0.26200，Ultra9 275HX/24核、31.42GiB RAM、RTX5070Ti Laptop12227MiB/驱动592.27；开始时C盘空闲98.77GiB。WSL Ubuntu Linux6.6.87.2、Python3.12.3。已有独立推理环境torch2.10.0+cu128、Transformers5.14.1、vLLM0.17.0；后者要求Transformers<5，故仅导入成功不构成服务兼容验收。新增ViZDoom依赖装入单独CPU环境，保留原推理环境。

上游仍为`THUSI-Lab/GameScaling@6166c94c9c8803524e8e9636680e69942e9fbfaa`。已通过GitHub连接器读取并核验26份源码/配置/许可文件的Git blob身份，共217012字节，放本地忽略目录，不作为本仓库第三方源码重新发布。执行入口加载固定上游环境与动作映射，不重写Doom物理。基线候选为`defend_the_line`，工程种子固定20261201、20261202；这些不进入正式20种子清单。环境对照在看模型结果前确定任务适用性，不按模型成绩挑地图。

[官方许可说明](https://github.com/THUSI-Lab/GameScaling/blob/6166c94c9c8803524e8e9636680e69942e9fbfaa/evaluation/THIRD_PARTY_NOTICES.md)区分评测代码、ViZDoom场景、ZDoom引擎和Freedoom IWAD。场景自身不另造许可证；只在本地用固定包/来源，核验scenario与上游blob一致，保留包内许可和下载来源。WAD、IWAD、图片、视频、私有日志和原始回合均不入Git。

## 协议与必须核实的差异

- 模型主条件按官方`run_bench.sh`：`pdq`、854×480输入、5帧历史、temperature=1、自由思考、projective mouse；原始0.8B/2B，不加自研WASD/零鼠标约束。渲染1280×720，模型侧缩放/JPEG按官方客户端；视频关闭不改变观测。
- 上游动作映射每组推进1个Doom tic，一包6个；35Hz下实际171.428571ms。保留该行为，分别记录名义200ms、实际tic与游戏时间，不能静默改7 tic来凑200ms。
- `runner.episode_seed`依赖Python的`hash(game)`，跨进程不能假定一致。正式清单显式冻结整数种子并传给reset，不能仅记录episode编号；若采用该函数，必须固定并记录`PYTHONHASHSEED`。
- 官方客户端有宽容解析、stop字符串恢复和失败回退。保留服务原始响应、客户端处理文本和实际执行动作，分别统计，不把恢复标签/丢弃键后的动作计作原始生成语法正确。服务错误要停止，不以空动作掩盖；普通语义失败按预登记规则记录。
- 官方history_text对解析成功的输出保留动作原正文，可能含已丢弃键、钳位前鼠标或多余组；此处保留该上游行为并标明official-raw-body-history，不称规范化actual-commit反馈。过去画面与建议来源、解析映射、实际执行prefix分别记录，终止后不产生后续请求；规范化历史只能另做明示的对照条件。
- 单卡服务与官方副本布局分别标注；Transformers、vLLM及任何替代服务不默认等价。正式回合前核实输入、采样、续写和stop语义。只做一个任务20种子/模型时，明确是子集，不是完整4地图×10回合/350步或持续实时复现。

## 实现与验收清单（沿用已批准设计，当前会话内联执行）

- [x] `tests/test_vizdoom_contract.py`先验证正确身份、单字节损坏拒绝、路径越界拒绝、6tic/35Hz与终止部分包；再实现`scripts/training/vizdoom_contract.py`，只做本地来源校验和协议摘要。
- [x] `scripts/training/vizdoom_probe.py`通过原上游Env执行idle、fire和spin_fire工程对照，记录reset和每包RGB哈希、原始动作、实际向量、奖励/终止与tic；不调用模型或桌面输入。正负对照与确定性复算通过后才勾选环境验收。
- [x] `scripts/training/vizdoom_audit.py`在独立CPU进程用同source/seed/动作重放，核对画面、时间、奖励和终止；损坏账本必须拒绝。原始日志不覆盖；CPU检查不抢占GPU锁。
- [x] GPU服务持既有跨项目锁并限时，先验证兼容/输入合同；OOM、依赖或服务错误保留并停止，不静默换精度/后端。工程冒烟只用两个固定工程种子，服务就绪前不冻结或启动模型主评测。
- [ ] 环境和服务通过后，执行前提交独立20种子清单、350步上限、生成/作业预算、错误计分及G1b能力门槛；两个原模型各20回合。所有低分/拒绝/空动作/超时记账，未运行和运行错误单列，不凑零分。
- [ ] 同步实际结果、教学第07篇、入口和双白名单；运行完整unittest、validate_project、sync_engineering、index/staged策略、diff和链接检查，经PR交付。

正式成绩按下方冻结清单与后续执行记录验收。环境或服务不通过时，交付精确缺口和复算证据，保持官方基线未验收；不退回旧玩具调参，也不把CPU环境对照冒充模型成绩。

## 已完成的CPU环境验收与服务探针

运行跨2026-12-01至12-02（北京时间）。CPU新环境为Python3.12.3、vizdoom1.2.4、numpy2.2.6、Pillow13.0.0；完整固定列表见`requirements/vizdoom.txt`，pip来源/散列与freeze保留本地。既有推理解释器实际通过路径引用历史环境的site-packages；已核实torch/Transformers/vLLM解析路径，不修改该历史环境，不能仅凭解释器目录名宣称所有包独立安装。

wheel中未检出独立许可文件条目，已保留该负结果与PyPI元数据；不声称随包许可文本齐全。场景从vizdoom1.2.4 wheel复制到独立上游缓存后核验Git blob `ec7e781bfb25f73495f5de30fbbe37a97ecf8b53`，引擎、PK3、Freedoom IWAD和扩展库另存SHA-256；本仓库不分发它们，不赋予新许可证。

| 工程策略 | seed20261201：奖励/决策步 | seed20261202：奖励/决策步 |
|---|---:|---:|
| idle | 4 / 87 | 7 / 110 |
| fire | 12 / 117 | 13 / 125 |
| spin_fire（X=40，六组LB） | 5 / 61 | 9 / 109 |

修正版6个回合共609步，原始奖励均等于逐包奖励和、累计击杀减死亡惩罚；独立CPU重放核对全部RGB、状态、动作、奖励、tic与终止，未导入torch。空动作的attack_tics确为0但仍有正分，不能用分数>0认定模型能力；环境正分的具体来源尚未分解，正式基线须带同种子idle/fire对照。

预审发现末包只执行2–4 tic却把完整六步标成executed_vectors；还发现策略改标、合法前缀截断及摘要篡改的审计缺口。补红→绿回归后，planned_vectors与实际prefix分离，绑定策略/seed/正常终止边界，重算完整摘要并核验源码见证。controls-v1和其执行源码按原config SHA精确保留；controls-v2重跑同6配置，摘要逐项完全重现v1；最终审计器又重放为audit-*-v3。旧缺口、错误字段和失败测试不覆盖。

服务v1已加载模型并推进到生成，但首次请求60秒超时；没有把它计为模型任务失败。v2明确分开16-token预热与2048上限的完整官方请求：0.8B预热51.772秒、完整0.831秒；2B分别63.283、0.882秒，均HTTP200。短预热因16token达到长度上限，不能作为格式成绩。此处仅验证单帧请求；客户端续写/stop原文、响应和模型身份本地留存。原生BF16、eager、单序列/单卡、max_model_len24576，GPU预算0.8B为0.55、2B为0.60；与官方多副本布局和编译模式分开，不申报论文速度。

工程短回合使用新增`vizdoom_policy`/`vizdoom_policy_audit`/`vizdoom_service`，由未改的官方client/env构造输入与动作；新增loopback传输记录与按episode/step的SHA采样种子，作为本地复算增强条件。工程清单SHA-256 `a46a7d3f069acbf42e3c7ddcbe5c95562fe6533205c0e4798f7c8f37f4c4eae8`，每模型两个既定工程种子、各12决策步，仅验真实历史与输入合同，不计入正式成绩。模型错误立即停止，不执行隐藏的空动作回退；正式20种子仍未冻结。

该v1工程清单的4个短回合已完成，共48个模型请求逐项重建，均非正式任务成绩。审查进一步发现：requests默认重定向可突破初始loopback检查；服务见证未完整绑定本计划/seed/launcher；畸形200响应可能当空输出或未落盘。没有发现这4个正常回合受上述漏洞影响，但不隐去这些缺口。补离线失败测试后关闭代理/重定向、绑定完整服务见证、校验响应结构并增量写wire.jsonl，异常路径也保留原文。

修复后清单v2 SHA-256为`b908d65ead480befdcd7659ec26a03a5ee5d1305023c1778b4cb518dd2f8317f`，仍只使用原两个工程种子/12步，复验输入与执行合同。两版actor、auditor和launcher源码及所有结果分开保留；不将修复前后请求当独立题目，也不依据工程分数改变正式种子或模型。正式评测将使用修复后的冻结源码。

## 正式预注册 v1（2026-12-02，开始前提交）

修复后的4个工程短回合/48次请求均已完成独立输入与物理重放。新增17项离线测试通过后，冻结正式清单SHA-256 `b35d8fa7fbf51bb8dafb6abe570d97bd9b8c339cf2420b3060acbab0dfdffe86`。以下规则在正式环境reset、模型请求和成绩查看之前确定；工程两种子排除。

20个整数种子按`20261210 + 7919*i`（i=0..19）生成：`20261210, 20269129, 20277048, 20284967, 20292886, 20300805, 20308724, 20316643, 20324562, 20332481, 20340400, 20348319, 20356238, 20364157, 20372076, 20379995, 20387914, 20395833, 20403752, 20411671`。每种子运行idle、fire、原始0.8B、原始2B，共80回合；每回合最多350决策包，自然死亡或达到上限均为正常结束。模型按种子索引交替先后顺序，每个GPU作业只跑一个正式回合，不按分数换种子或重复采样。

**可靠基线验收**要求80回合均完成且独立重放、没有基础设施错误；低分仍可通过测量验收。**G1b本地操作性门槛**另算：各模型完整20回合，相对同种子idle的平均奖励差>0、严格胜出至少11/20，并确有attack_tics>0；同时完整报告与fire的配对比较。该门槛不构成统计总体证明、跨地图能力或论文成绩复现。错误和未运行单列，禁止补零；基础设施错误即停，保留已有数据，不自动重试或换精度/后端。

这里的attack_tics沿用上游定义：实际推进且攻击按钮为1的游戏tic，并非开枪、命中或击杀次数；条件只排除完全没有攻击按钮输入，不改变上述预注册门槛。

版本和主协议沿用上文。每请求120秒、每GPU作业1200秒；最晚开新作业为2026-12-02 06:30北京时间。作业边界检查本轮输出20GiB及C盘剩余25GiB，下一个作业不满足即停止；已开始的单回合可能超过输出边界一个回合。持共享锁、每作业结束清理服务。16-token预热只用保存的工程画面，不计任务分数和正式时延。模型均为既有本地权重，不新增下载、训练、云资源或桌面输入。

时延记录为同一进程单调时钟的“RGB观测就绪→env.step调用开始/结束”，含图像组装、HTTP请求、解析及映射；首/末物理tic在调用内部，不能将调用边界冒充逐tic或桌面输入时间。HTTP耗时、冷启动/预热另报，聚合P50/P95。仅重建HTTP/JPEG请求，不主张服务内部张量逐位相等。

冻结actor源码SHA-256：

| 文件 | SHA-256 |
|---|---|
| `vizdoom_policy.py` | `16e6de2a9edc8c5a7f4565c1b8cf7ff0130fc44a51e0bfd65af0f9e8ae49dfdc` |
| `vizdoom_probe.py` | `2464440789090daf94e9a0d940f5b0e3a082104f7a668cdd8321b1540ab41046` |
| `vizdoom_contract.py` | `2793e87902014a1d74b5c629731683d60ef7f9f28b196cfc075d455640971bd6` |
| `data.py` | `0817e98936f2a88daeaeca8714efd4cd784bb8752f1bbe86711956e4a6d67734` |
| `vizdoom_service.py` | `ec6518a3f15de76bfc4d4e43ee873d5252d7365efcaf3f95b69dc11f47c00a78` |

模型身份：0.8B `ed679f4172207776e6aa8e63915c3645721f62a38aef7c1ce3fd82a96241c87c`；2B `89165c0c9fc00f13fa700152ea0c0f1e64b26af94f06a760d1fc6daaa92bb305`。无私人路径或原始数据的[冻结清单](gamer-g2a-vizdoom-plan.json)已同步双白名单。执行原件为Windows CRLF，SHA为上面的`b35d…`；公开副本按仓库规则规范为LF，SHA-256为`58920722699c7d3a3a28905e410b85ea2031f2176d248885c2edc6767a7b64a7`，JSON内容完全相同。仅将公开副本LF还原CRLF即可逐字节重建原件，不改变规则或执行清单。执行源码快照和原始响应留在本地，不上传原始回合。

## 运行与复核入口

从独立仓库根运行，先按本机重新核实路径。`UPSTREAM`是独立固定上游源码目录，包含26份校验文件及同blob的场景WAD；`CLIENT_PY`是安装`requirements/vizdoom.txt`的CPU解释器；`SERVE_PY`是已核实的本地vLLM解释器。模型、资产、请求及输出均在Git之外，不能把下列变量当成已下载或已授权的资源。重做同一研究需要新运行标识与明确预注册，不能覆盖失败或把到期清单当成长期GPU授权。

```bash
# CPU工程检查；ENGINEERING_RUN必须是新目录。
"$CLIENT_PY" -m scripts.training.vizdoom_probe --upstream "$UPSTREAM" \
  --seed 20261201 --policy idle --output "$ENGINEERING_RUN"
"$CLIENT_PY" -m scripts.training.vizdoom_audit \
  --run "$ENGINEERING_RUN" --output "$ENGINEERING_AUDIT"

# 一个正式回合；PLAN_SHA为已核实清单的sha256，SEED必须属于该清单。
# 本次使用原有跨项目LOCK；JOB_RUN不可已存在。WARMUP是工程画面请求，非正式测试帧。
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$SERVE_PY" scripts/resource_guard.py \
  --lock "$LOCK" --seconds 1200 --latest-start "$LATEST_START_UTC" -- \
  "$SERVE_PY" -m scripts.training.vizdoom_service --plan "$PLAN" --expect-sha256 "$PLAN_SHA" \
  --upstream "$UPSTREAM" --actor "$ACTOR" --model-root "$MODEL" --client-python "$CLIENT_PY" \
  --warmup-request "$WARMUP" --seeds "$SEED" --output "$JOB_RUN"

# 已有回合的独立CPU审计，无GPU、无模型请求；AUDIT必须是新文件。
CUDA_VISIBLE_DEVICES='' "$CLIENT_PY" -m scripts.training.vizdoom_policy_audit \
  --run "$EPISODE_RUN" --output "$AUDIT"

# 仅完整40个对照+40个模型且逐回合审计通过后汇总。
"$CLIENT_PY" -m scripts.training.vizdoom_results --plan "$PLAN" --expect-sha256 "$PLAN_SHA" \
  --controls "$CONTROLS" --models "$MODEL_RUNS" --output "$SUMMARY"
```

预热请求可在工程种子20261201的真实初始RGB上，用固定上游`DoomPolicyAgent`和同一清单协议构造：以本地Capture session替换HTTP session，保存`post(..., json=body)`的body，再返回一个明确标记的模拟响应结束客户端调用；该步骤只捕获请求，不调用模型或得出策略分数。模型作业会覆盖served model、max_tokens=16、seed=20261201，保留实际请求来源SHA和原始响应。实际运行使用的请求SHA为`3693ebdb0e3537ad1cd58ea1f2604d3b3917810b6bb79d2cbfd5152f679a9484`，来自已保存工程帧，首次完整请求失败与后续预热方案分别保留。

正式模型原始请求、输入重建和物理重放由独立CPU进程完成；汇总器进一步核验每个marker、审计SHA、20种子覆盖、模型作业标记和分数对应。预热耗时只做wire/parsed一致性与非负检查，明确属于物理审计之外的启动元数据，不将其当作任务成绩或已审计动作时延。

## 正式CPU对照已完成（2026-12-02）

模型启动前，固定20种子的40个脚本对照全部完成并独立重放，共5268个决策包；逐回合marker、CPU审计SHA及分数绑定再次由汇总读取器核对。idle平均原奖励6.05、2170步、实际attack_tics=0；fire平均16.70、3098步、attack_tics=18542。它们是任务的配对对照，不是模型成绩，也不假定fire为最优策略。尚未将局部模型输出汇总为正式能力结论。
