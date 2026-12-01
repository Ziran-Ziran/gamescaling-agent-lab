# Gamer G1：首次本地 CPT 保存帧验证

后续证据见[控制与真实历史冻结对照](gamer-g1-controls-history.md)：修正思考段引用动作标签的解析边界，保留本页原三帧结论，新增随机化敏感性及实际历史审计，不以新抽样替换旧失败。

实验日期、报告日期：2026-12-01。对应 [Issue #46](https://github.com/Ziran-Ziran/gamescaling-agent-lab/issues/46)，承接 [G0 审计](upstream-audit.md)和[最小规格](local-reproduction.md)。用户要求开始下一步后，执行有时限的现有权重推理；不训练、不下载权重、不启动云资源或游戏输入。

**结果：真实 BF16 模型完成三张保存帧生成，语法有效 3/3，任务控制规则合规仅 1/3。** 公开 CPT 输入输出链路已验证；G1 整体尚未验收，不进入 G2。全部为既有自有玩具环境保存帧，不是星铁 Gamer、官方 Streaming-vLLM 或商业游戏任务复现。

## 实施范围

按 G0 已有规格实施：先新增纯 CPU 格式测试，再实现独立 `scripts/training/gamer_probe.py`，固定输入清单，持既有共用锁运行，最后离线复查输出。没有修改旧训练后端、控制器、模型或旧实验。新增入口继续使用本地 RGBBackend，但保留 `<think>` 开头，让模型决定是否思考；不再强制填空思考段。历史长度为零，不伪造实际交互。

| 检查项 | 实际证据 |
|---|---|
| 设备 | 重新核实 LAPTOP-8GS4N5SG、Windows 10.0.26200、当前账户与目标目录；WSL 中再次确认同主机、ziran、Linux 6.6.87.2、项目 cwd |
| 资源 | 复用 G0 的 24 核 CPU/31.42 GiB RAM/RTX 5070 Ti Laptop 12227 MiB；运行前 GPU 4199 MiB 已用、7746 MiB 空闲、0% 利用率 |
| 互斥与时限 | 从历史 DELIVERY-INDEX 找到既有跨项目 ue-gpu.lock；确认不存在后由 resource_guard 独占创建，每轮进程树限时 300 秒，退出后锁释放；没有另建私锁 |
| 固定上游 | Gamer HEAD 重新核对仍为 `69a4f980c48e34a953d20b8ff4e44b0f1597791a`，模板只替换 GAME_NAME/GAME_RULES/KEY_BINDINGS；模板不入 Git |
| 权重 | 0.8B-S3 本地 snapshot `1b89640dcf2ef51fb53ad9338a0725e9622dd200`；原生 BF16，无 adapter、量化、offload、新头、额外裁剪或缩图 |
| 运行时 | WSL Python 3.12.3；torch 2.10.0+cu128，Transformers 5.14.1，tokenizers 0.22.2，Pillow 13.0.0，safetensors 0.8.0；SDPA，单模型串行 |
| 输入 | 自有 headless-expert-v1 中 reach/hazard/keydoor 各取首个 episode 第一帧，推理前冻结；只传 RGB 与通用规则，不传教师动作、引擎状态或评分真值 |
| 图片 | 三帧原图均 256×256；直接解码 RGB，不经 HTTP JPEG 重编码；checkpoint processor 的 image_grid_thw 均为 [1,16,16]，pixel_values 为 [256,1536] |
| 生成 | seed=20261201，每帧重置；do_sample=true、temperature=1.0、max_new_tokens=2048、use_cache=true，stop_strings=[action_end]；其余采样参数继承该版本 Transformers 配置，原始 generation_config 保留于本地清单 |

这里是 Transformers 直连探针，图片传输和未显式设置的采样参数与官方 vLLM 客户端并不完全一致，不能申报官方默认设置或论文分数已复现。运行时提示缺少 FLA/causal-conv1d 快速路径，使用 PyTorch 回退；本轮没有安装或升级依赖。

## 所有尝试与失败

**run1：入口检查失败，退出码 1。** 模型已加载，尚未生成任何动作。新增检查错误地要求动作分隔符为单 token；只读 tokenizer 检查发现它们各为六个 token，并能原样编解码，added_tokens 中没有 action 条目。这是本轮入口实现的错误限制，不是模型不兼容。保留控制台、配置和运行源码副本；回归测试先复现缺失行为，再改成“非空序列、精确 roundtrip”，没有改动 tokenizer 或权重。

- action_start：`[27, 91, 1265, 4747, 91, 29]`
- action_end：`[27, 91, 1265, 6018, 91, 29]`

**run2：修正入口后退出码 0，三帧全部完成。** 模型加载阶段 80.231 秒（包含身份哈希、processor 与权重加载/传输，不包含进程启动前后的全部时间）。未排除冷请求、没有暖身或重复挑选结果。三帧均自行输出空思考段，没有达到 token 上限。

| 帧 | 原图 SHA-256 | 输出 token | 编码/传输 ms | 生成 ms | 两项合计 ms | 格式 | 任务控制规则 |
|---|---|---:|---:|---:|---:|---|---|
| reach seed0 | `823d318fdc26bda5a3e470a927a46d491417283a2db271bddc757c42f72dc858` | 32 | 53.031 | 3324.601 | 3377.631 | 有效 | 拒绝：六组均为 Up，任务只绑定 WASD |
| hazard seed0 | `b7d982c1e50080d584fc05dc3905201f7c4f2cc3a76e1096bebdb8b638dace69` | 31 | 9.103 | 1984.226 | 1993.329 | 有效 | 通过：零鼠标、六组空键；不代表任务推进 |
| keydoor seed0 | `7cf3e3bb7406c4d341449e5c5ffa8c85e2589ed88d6b73b89a20da07d87f57c3` | 41 | 5.994 | 2297.402 | 2303.396 | 有效 | 拒绝：鼠标 (134,-24,0)，违反零鼠标规则；键为 D+W |

探针最大 torch allocated 1777.334 MiB、reserved 1862 MiB；这两项不是整卡总占用，也不含其他桌面程序。表中计时从 chat template 渲染前开始，到生成后的 CUDA 同步结束，不含读图解码、模型加载或动作执行。三次请求不足以估计尾延迟，不报告可靠 p95，更不当作观测到实际动作的延迟。单次约 2–3.4 秒，不能满足 200ms 决策节拍；回退路径、冷请求与采样均影响耗时，本轮没有分离因果贡献。

run2 当时只执行通用动作语法校验；三帧结束后才做独立 CPU 任务控制审计，拒绝了上述两条。没有执行、映射 Up→W、清零鼠标或改写原结果。随后在新入口加入同一白名单检查，未来遇到控制不合规即写错误并停止。这个新增门控经过本轮离线测试与保存输出验证，加入后没有重跑 GPU，也没有把它追记为 run2 已有的行为。

## 身份与本地证据

权重 SHA-256 仍为 `d553c0796833691e32277a937db649eaac39bae9a0028a63c964c12a261c2dfa`。配置、tokenizer、processor、chat template、generation_config 等逐文件哈希均记在本地 config；九文件模型身份 fingerprint 为 `ed679f4172207776e6aa8e63915c3645721f62a38aef7c1ce3fd82a96241c87c`。

| 本地证据（不上传） | SHA-256 |
|---|---|
| 固定模板 | `84f5c929668f50a325832b6184328044971e390dbb48277c8fc6a7879ddd8c06` |
| run2 原始输入清单 | `1e1605858296f12851282c8c08e27a8da8516aaff74f09896d77b6930aa5bc65` |
| run2 实际执行源码副本 | `d40976b18d52c905c7bd428866455865ec1076f348064e5a65c7eb8a09129991` |
| run2 config.json | `1506bdd42eb9fa06d540c80a2765ae80e1b76545879884541cb9e57a058ebcc2` |
| run2 results.jsonl | `37a7d734cb65b895bbf221b81d9ff81a48dbe25a71f7c695337c25b326dfb131` |

`output/gamer-g1-source` 保存模板、输入清单、两轮源码副本；`output/gamer-g1-run1` 与对应 console log 保存首次失败；`output/gamer-g1-run2` 保存 config、全部原始输出与 controls-audit。最终 Git 源码含事后白名单改进，不能用最终文件哈希冒充 run2 执行文件。原始图片与旧资产原地保留，无新游戏采集。

## 重跑入口与验收状态

在 WSL 项目根目录、重新确认同一共用锁和运行预算后使用：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv-train/bin/python scripts/resource_guard.py --lock "$GPU_LOCK" --seconds 300 -- \
  .venv-train/bin/python -m scripts.training.gamer_probe \
  --model "$MODEL" --template "$TEMPLATE" --manifest "$MANIFEST" \
  --seed 20261201 --max-new-tokens 2048 --output "output/gamer-g1-$NEW_RUN"
```

变量均为经核实的现有路径，输出必须不存在。输入 JSON 为 `schema_version:1`、`template_sha256`、`frames`；每帧需 `id,image,image_sha256,source,game,rules,bindings,allowed_keys,mouse_allowed`。文件路径指向有授权的本地图片；本例 allowed_keys 为 W/A/S/D，mouse_allowed=false。不要复制运行清单中的旧机器绝对路径。失败停止，无自动重试、改精度或改提示词。本次修正入口后的受控重跑不是自动重试模型输出；新的控制门控会拒绝本轮两条违规建议。

离线回归验证了：多 token 分隔符精确编解码、闭合思考段与唯一完整动作、非法键/越界/缺组拒绝、任务控制许可，以及 worker 只提交实际动作，拒绝不完整提交时不污染历史、reset 清空。历史用合成动作和模拟 policy 验证，没有真实按键；不能声称模型已利用实际长历史或训练过的记忆策略。

G1 当前只通过保存帧链路和离线合同。未通过/未测项目：任务控制合规（1/3）、模型历史条件推理、实际任务收益、持续实时延迟、长上下文、官方服务与星铁 SFT/RL。下一项仍是 G1：先固定可执行控制合同，审查官方模板/客户端与 checkpoint 的适用差异，再以预先冻结条件开展控制合规与真实历史的独立对照；不能删除这三个样本、改提示词后只报新成功，也不因格式有效就启动游戏。

## 工程验证

Windows `.venv` 全量 unittest 308 项，无失败，45 项因该解释器缺少可选 torch/官方包而跳过；新增六项格式与历史测试均通过。WSL 在既有固定官方 CPT 客户端的 PYTHONPATH 下另跑 test_bridge.py，5 项通过。测试不接游戏或真实输入，不能替代现场验收。

validate_project 验证 4 个设计配置；sync_engineering 校验 bundle 1.1.0 的 14 个文件，共享工程没有变化。index 发布检查、staged-only、两种 diff --check 与本轮 Markdown 本地链接检查均通过；GPU 原始输出、模板、权重、图片和本地清单保持忽略，不提交 Git。GitHub CI 结果由 PR 展示，不用本地跳过推断线上通过。
