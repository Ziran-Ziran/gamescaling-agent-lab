# Gamer G0：本地最小复现规格

审计与记录日期：2026-12-01。执行范围为只读盘点、文件哈希、包元数据和离线测试。本次没有模型下载、模型加载/GPU 推理、训练、云资源或游戏输入。公开范围见 [上游审计](upstream-audit.md)，初学者解释见 [第03篇](tutorials/03-gamer-g0.md)。

后续进展：用户授权开始下一步后，[G1 首次推理报告](gamer-g1.md)记录了实际 BF16 三帧生成与控制违规；本页保留 G0 当时的环境和候选规格，不将其改写成已做过的推理。

再后续[G1 冻结对照](gamer-g1-controls-history.md)已验证真实过去历史输入、逐样本随机化和实际输入张量指纹；控制与任务能力仍未通过。新发现的既有WSL原生venv与旧挂载环境关键版本/源码相同，96次重放输出一致、启动更快；两边均保留，没有安装或改动权重。该发现只更新后续运行位置选择，不追改下方G0环境事实。初学者见[第05篇](tutorials/05-gamer-controls-history.md)。

## 当前设备与工具

实际设备 `LAPTOP-8GS4N5SG`，Windows 当前用户 `ziran`；起始目录为原 gamescaling，目标独立仓库已核实为 `gamescaling-agent-lab`，origin 为 `Ziran-Ziran/gamescaling-agent-lab`，初始 HEAD `4d95247`、工作树干净。此信息只属于此次设备，不据主机名判断使用者。公开文档不保存私人绝对路径，后续命令从本仓库根运行。

| 项目 | 本次只读结果 | 影响 |
|---|---|---|
| OS / CPU | Windows NT 10.0.26200；Intel Core Ultra 9 275HX，24 核/24 逻辑处理器 | 离线控制器测试使用 Windows |
| RAM | 33,737,986,048 字节，约 31.42 GiB | 不是可全部分配给模型的空闲量 |
| GPU | RTX 5070 Ti Laptop，nvidia-smi 12,227 MiB，WDDM | WMI AdapterRAM 溢出近 4GB，不采用该值 |
| 驱动 / CUDA | 592.27；驱动显示 CUDA 13.1；已有 torch version.py 为 2.10.0+cu128 / CUDA 12.8 | 驱动上限不等于安装了 CUDA Toolkit；未在 PATH 找到 nvcc |
| 瞬时占用 | 核查时约 4,042 MiB 已用、GPU 1% | 不保证后续空闲；本次没有结束桌面进程或接管 GPU |
| 磁盘 | C 盘核查时约 151.8 GiB 空闲 | WSL VHD 与项目输出共同消耗主机磁盘；下次重新检查 |
| Windows 工具 | Git 2.53.0.windows.2（Program Files/Git/cmd）；Python 3.14.3（Python314）；rg 来自 Tuanjie Cowork 工具目录；nvidia-smi 来自 Windows/system32 | py launcher 仅列 3.14；本次 gh、uv、conda 不在 PATH；不安装工具 |
| 离线 venv | `.venv`，Python 3.14.3 | 实际离线验证用它；项目推荐 3.12 与本机事实分开 |
| WSL | Ubuntu 与 kali-linux 均 WSL2，初查都停止 | 为只读盘点启动 Ubuntu；没有启动 kali、推理或训练服务 |
| WSL 身份 | 同主机名，Linux 6.6.87.2-microsoft-standard-WSL2，用户 ziran，Python /usr/bin/python3 3.12.3；进入时 cwd 为原 gamescaling | 所有后续命令必须显式 cd 到 Agent Lab；不能靠继承 cwd |

现有 `.venv-train/pyvenv.cfg` 为 WSL Python 3.12.3、include-system-site-packages=true，没有 Windows Scripts/python.exe，不能用 Windows 激活方式执行。

| 包 | 专用 `.venv-train` 元数据 | 既有共享推理环境元数据 |
|---|---|---|
| torch / torchvision | 2.10.0 / 0.25.0 | torch 2.10.0 |
| transformers | 5.14.1 | 4.57.6 |
| vllm / triton | 可见 0.17.0 / 3.6.0 | 0.17.0 / 3.6.0 |
| peft / accelerate | 0.21.2 / 1.15.0 | 本次不作为候选训练环境 |
| Pillow / numpy / safetensors | 13.0.0 / 2.2.6 / 0.8.0 | 未逐项盘点 |

这些是 importlib.metadata 与文件读取结果，没有导入 torch 或初始化 CUDA。专用环境通过 system-site-packages 看见旧 vLLM，不说明其与 Transformers 5.14.1 兼容。G1 首选 Transformers/SDPA 本地加载，禁止在该 overlay 中运行旧 vLLM，也不升级共享环境。Blackwell/CUDA 实际 kernel 兼容、BF16 与峰值内存仍须真实推理验收。

## 后续状态更新（2026-12-01）

1184条保存帧实验后，用户确认将G1a接口链路与G1b模型任务能力分开；当前执行G2a官方暂停式任务基线。[新执行清单](research-plan.md#下一项g2a可执行清单与退出条件)取代下方历史G0/G1“下一阶段命令”的当前队列地位。2026-12-02已完成[ViZDoom单地图环境、服务和工程短回合验证](gamer-g2a-vizdoom.md)，正式20种子/模型及idle/fire对照已预注册；原始正式成绩另验收，低分不阻塞可信基线的工程交付。新CPU引擎环境独立安装，推理解释器仍引用历史site-packages；没有改动或掩去该依赖。

下文的“不下载”“未执行”与302项测试属于G0完成时的审计记录。用户后续取消非必要的阶段禁令，当前以[完整六组约束与规模对照报告](gamer-g1-constrained-decoding.md)为准，不追改G0历史。本机已新增官方2B-S3固定快照`e64745f5385d6d82b8054ccd30ae96738fa739b8`，权重5443677680字节，SHA-256为`97018239265aed03c16afa0f2acb035a428a3e66195a20518cf3c14dcfe289e8`；旧0.8B与所有资产保留。没有因解除限制而自动启动云资源或游戏输入。

## 现有资产与身份

盘点限本项目 output/local、既有 CPT 客户端及当前用户 HF cache，不全盘扫描；未发现不等于其他盘不存在。不搬移、覆盖或上传本地材料。

- HF cache 已有 `THUSI-Lab/GameScaling-0.8B-S3`，本地 snapshot `1b89640dcf2ef51fb53ad9338a0725e9622dd200`。配置 model_type=qwen3_5，safetensors 头为 BF16；模型文件 2,214,590,296 字节，SHA-256 `d553c0796833691e32277a937db649eaac39bae9a0028a63c964c12a261c2dfa`，本次 CPU 流式读取核验。
- 最新远端 snapshot `8ae8e508dcf84581d29b7a82412f144d89f794e5` 与旧 snapshot 的 HF tree API 均给出同一权重 LFS oid 和大小。因此权重字节一致，不需要重新下载权重；不能据此推断 tokenizer、processor、chat template 或配置全都一致。G1 要保存这些文件哈希；本轮保留旧快照。
- 本地配置、generation_config、tokenizer/config、processor/preprocessor、video_preprocessor、chat_template 均存在。API 标示全模型含视觉部分约 1.107B 参数，营销名称 0.8B 不直接等于完整文件大小。
- 既有 GameScaling 客户端提交 `5c8c0322868171a53c9e20dface316b8afe9120d`，origin 为 THUSI-Lab/GameScaling；有未跟踪日志与本地原神提示词。目录中没有 evaluation，存在 Doom 示例。不清理这些文件，也不依赖其未跟踪提示词。G1 所需精确来源必须是固定提交的受控文件。
- `output/overnight-20261026` 保留历史训练、音频、反馈和评测。只读枚举到 75 个 adapter_model.safetensors、105 个 manifest.json、94 个 checkpoint-* 路径、51 个 result.json（仅为文件数量，不是验收数量）。bandit128、class-sft128、audio-vision128 等仍在；恢复状态、adapter 与基础 CPT 严格区分。
- `output/teaching-20261027`、`local/scenes` 及旧工程素材原地保留。本次不读取或发布私人场景绑定。冻结历史结果入口见 [夜间报告](overnight-results-2026-10-27.md)、[反馈](feedback-learning.md)、[音频](audio-vision.md)、[保持能力](retention.md)。未重新运行旧模型，不重新认证旧结论；原失败与退化保留。

## 最小运行链路与差距

最小链路：有来源的保存 RGB 帧 → 固定 Gamer 模板（仅替换游戏名/规则/键位）→ 本地 CPT processor/chat template → BF16 Transformers 生成 → 严格解析完整六动作块 → 保存原始输出/错误和时间。第一步没有游戏执行；影子模式只记录建议，不能把建议写为实际历史。

| 现有入口 | 可复用 | G1 仍需解决 |
|---|---|---|
| `scripts.training.saved_probe` | 本地模型、图片与提示词参数；文件身份、严格动作有效性、耗时与峰值显存；无动作执行 | 当前固定 reasoning=false、history=0、贪心解码，只证明单帧；不等同官方默认推理设置 |
| `scripts/training/hf_backend.py` | local_files_only、trust_remote_code=false、BF16/SDPA，模型/adapter 身份 | 核对两端 action token、模板/图片处理与正式生成设置；后续增加受控历史验收 |
| `controller/policy_worker.py`、`wsl_bridge.py` | act 产生 pending_id；commit 只接实际动作；reset 清历史；IPC 超时和进程清理 | 仍有原神规则和历史路径默认值；不能直接当 Gamer 通用任务入口；影子与部分执行的账本需分开 |
| `controller/evaluate_saved.py` | 保存图 HTTP 请求、模型身份与诊断 | 合成重复历史/原神诊断与 Doom 对照不算真实交互历史；依赖已运行服务，本轮未启动 |
| `tests/test_bridge.py` 等 | 无真实游戏的动作、安全、历史回归 | 合同通过不代表模型理解任务、实时安全或完整任务成功 |

动作按上游 readme：一包约 200ms、六组约 33ms，每组至多四键；空组释放、相邻组共享键保持；鼠标位移为宽高千分比，X/Y 限 [-1000,1000]，滚轮 Z 限 [-5,5]。5Hz 画面观测与 30Hz 子动作不同。G1 对超界/截断/非法键/缺组拒绝执行；未来实际执行只提交确实执行的动作，部分执行不能冒充整包。当前不修改动作协议，故不改写 data-contract 的历史合同。

## 资源预算与近似条件

下表按 HF API 全参数 BF16 字节量计算权重下限，不含 KV cache、激活、图像 token、框架和桌面占用；不是本机显存实测。

| CPT 规格 | BF16 权重约 GiB | 本机决定 |
|---|---:|---|
| 0.8B | 2.06 | 首选；G1 单帧预留约 4–8 GiB GPU 总预算，实际先测，不能保证一定装入 |
| 2B | 5.07 | 可能受桌面与上下文限制；不是首轮必需，不下载 |
| 9B | 17.53 | 超过整卡 11.94 GiB，不能原生整卡 BF16 |
| 27B | 50.96 | 超过本机 RAM/VRAM；不列本地原生方案 |

首轮已有权重新增下载成本为零；输出预留 1 GiB、环境修复如需另建环境预留 10–20 GiB（规划值，先审查具体包再授权安装）。单次上限 300 秒、无自动重试，OOM/超时/非法输出均保留失败并停止；不自动降精度或缩图。长历史另测资源曲线。量化、offload、裁剪、额外缩放、首键分类或模型替代分别记录为近似条件；保持原生基线。不得从 H200、多卡和不同骨干的论文时延推断本机速度。

## 下一阶段命令（本次未执行）

G1 需要单独授权一次有时限的 GPU 保存帧推理，复用既有权重，不训练、不接游戏。以下为现有 CLI 的候选命令；先完成提示词/路径/hash 审查，不能照抄未设置变量。进入 Ubuntu 后重新确认身份，显式进入独立仓库；不使用兄弟仓库的代码或环境。`MODEL` 用 HF cache 中上述固定快照，`IMAGE` 是有来源且无评测标签的保存帧，`PROMPT` 是按固定官方模板生成并审核的本地文件，均使用 WSL 绝对路径；`LOCK` 必须与其他项目指向同一既有共用锁，不能另建项目私锁逃避互斥。锁存在返回 75，保留并核查所有权。

```bash
# 在 Ubuntu 中，先进入已经核实的 gamescaling-agent-lab 根目录。
pwd
git rev-parse HEAD
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${MODEL:?固定本地快照}" "${IMAGE:?授权保存帧}" "${PROMPT:?已审核模板}"
: "${LOCK:?两项目共用锁}" "${RUN:?新的运行标识}"
test -f "$MODEL/model.safetensors" && test -f "$IMAGE" && test -f "$PROMPT"
sha256sum "$MODEL/model.safetensors" "$PROMPT" "$IMAGE"
.venv-train/bin/python scripts/resource_guard.py --lock "$LOCK" --seconds 300 -- \
  .venv-train/bin/python -m scripts.training.saved_probe \
  --model "$MODEL" --image "$IMAGE" --prompt "$PROMPT" \
  --source-description "authorized saved frame; CPT BF16; no execution" \
  --max-new-tokens 256 --output "output/gamer-g1/$RUN"
```

该命令是关闭 reasoning、无历史的链路冒烟，尚不是 Gamer 官方配置复现；输出目录必须新建。后续 G1 代码任务需保留官方 reasoning/模板条件、验证 action_start/action_end 编解码、加入实际历史的受控测试与独立运行清单，不能假设当前 CLI 已完成这些功能。先对固定 CPT 客户端作差异审查；如需获取更新源码，放独立目录，不覆盖旧副本、不下载 evaluation.zip 或资产。

G1 验收：保存仓库/模型完整哈希、包版本、精度、图像尺寸/处理、prompt、采样设置和原始输出；固定至少三张已授权帧逐条报告解析成功/失败与截断，不把动作有效率称为任务成功率。分别做 action token/六组/边界离线检查，以及含实际动作与拒绝动作的历史提交测试；不得将重复保存帧假历史当交互能力。记录加载/编码/推理耗时、峰值显存；单帧成功不证明实时性。

G2 另行授权可重置小环境。先影子模式确认无输入，再急停/失焦/超时/释放与过期拒绝现场验收，随后固定任务、种子和暂停/持续实时成对协议。任务说明不得含真值；报告完整任务与里程碑、所有失败、观测到首/末动作 p50/p95、过期率、动作有效率、吞吐、显存。G3 的记忆/缓存/流式重实现明确标“按论文重实现”；等待官方组件不阻塞 CPT 基线。

## 本轮离线验证

Windows `.venv` 运行 README 测试：302 项，45 跳过，无失败。跳过项主要依赖未接入该 Windows 解释器的官方 gamescaling 包或可选 torch；不表示 WSL 包不存在，也不能当作集成验收。

| 本次命令 | 实际结果 |
|---|---|
| `.venv/Scripts/python.exe -m unittest discover -s tests -v` | 302 项，OK，skipped=45 |
| `.venv/Scripts/python.exe scripts/validate_project.py` | 4 个设计配置有效，没有执行实验 |
| `.venv/Scripts/python.exe scripts/sync_engineering.py` | bundle 1.1.0，14 个文件哈希通过；共享工程未修改，不升版 |
| `.venv/Scripts/python.exe scripts/check_repository.py` | 183 个 index 文件，0 问题 |
| `.venv/Scripts/python.exe scripts/check_repository.py --staged-only` | 11 个暂存文件，0 问题 |
| `git diff --check`、`git diff --cached --check` | 无空白错误 |
| 本轮修改 Markdown 的本地链接检查 | 所有目标存在 |

测试日志保存在忽略目录，不上传。模型、GPU kernel、官方服务、游戏与论文任务均未测。
