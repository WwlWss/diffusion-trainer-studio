# QG-2 收尾验收

适用范围为 PR #67 → #68 → #69 的准入改动和独立修复分支上的 CI 回归。起点为 `b8e1f325eb81aa008c688e163495680f61f08deb`。本轮修复的终点是 [SR1 冻结清单](../tests/qg2mr_sr2_e2_sr1_contract.py) 的 19 个目标全部通过。历史阶段中接受部分失败的命令只用于重现旧结果。

## 本轮范围

| 阶段 | 覆盖 | 预期累计通过数 |
| --- | --- | --- |
| C1、C2 | D101、D501–503、D701–703，当前 Git 子模块、真实 unittest 回调和 Host 发现范围 | 7/19 |
| C3 | D401、D402，跳过项目按 ID 和原因授权，检查 Anima 与 Late Session 的实际 CPU 命令 | 9/19 |
| C4 | D201–203、D601–603，允许注释、合理超时和新增依赖，拒绝丢失 Windows、更换检出提交或改变工作目录 | 15/19 |
| C5 | D301–304，补齐 A1、A1-SR1、B3-A、E2 的 push 和 pull_request 输入，启用常驻回归 | 19/19 |

[历史快照 D903](../tests/qg2mr_sr2_e2_sr1_contract.py) 从原始提交 `34db5ca` 读取 18 个旧工作流。保留这段 Git 历史，使用完整检出。当前工作流按触发条件和实际执行步骤检查。更改注释、超时或增加触发路径无需重新生成历史摘要。

## 1. 本地修复完成

在干净的候选提交上记录 HEAD、tree、子模块 SHA、依赖版本、命令退出码与原始测试记录。日志输出到仓库外。使用 Python 3.11、Node 20 和三个已初始化的子模块。下面各条命令依次执行，避免两个测试进程同时进行 Git 干净状态检查。

Host 环境不安装 Torch，工作流解析依赖 PyYAML 6.0.2。所有命令的当前目录为仓库根目录，设置 `PYTHONDONTWRITEBYTECODE=1`、`PYTHONUTF8=1`、`CUDA_VISIBLE_DEVICES` 为空字符串。

```sh
python -m tests.qg2mr_sr2_e2_closeout
python -m tests.qg2mr_sr2_e2_c4_contract green
python -m tests.qg2mr_sr2_e2_c1_contract host
```

- [SR1](../.github/workflows/qg2-mr-sr2-e2-sr1-contract.yml) 要求目标 19/19、保护基线 12/12、行为测试 8+9+7，全部有真实成功回调，无保留失败、错误、跳过、预期失败或意外成功。
- [E2](../.github/workflows/qg2-mr-sr2-e2-ci-integration.yml) 要求 36 个目标、8 个基线、95 个嵌套用例及 30 个行为测试通过。嵌套用例可重复出现在不同入口的日志中，不重复计算为新的覆盖。
- Host 在该基准上发现 917 项，847 项成功，含前端 6 项，70 项按已审查的 ID 与原因延后到 CPU。核对两个独立发现入口的顺序、通过和跳过记录。新增测试时按实际身份复审，禁止只修改总数。

在独立 CPU 环境中执行下列命令。版本与 E2 工作流一致，使用 CPU 版 Torch 2.7.0、accelerate 1.6.0、numpy 1.26.4、schedulefree 1.4、pytorch-optimizer 3.10.0、safetensors 0.4.5。保留空的 `CUDA_VISIBLE_DEVICES`。

```sh
python -m pip check
python -m tests.qg2mr_sr2_e2_runner r2-cpu --suite helper
python -m tests.qg2mr_sr2_e2_runner r2-cpu --suite fsr
python -m tests.qg2mr_sr2_e2_runner inherited-cpu
python -m unittest -v tests.qg2_gpu_baseline_cpu
python -m tests.qg2mr_sr2_e2_c2_contract partition-parity
```

要求 Helper 7/7、FSR 11/11、[Host 延后清单](../tests/qg2mr_sr2_e2_deferred.py) 70/70，均无跳过。后者覆盖 Anima 运行时 64 项和 Late Session 6 项。比对 Host 跳过 ID 与 CPU 成功 ID，确认无缺失或额外项目。当前全量发现为 935 个唯一 ID，等于 Host 917 项加独立 R2 的 18 项，延后运行的 70 项已计入 Host。

## 2. QG-2 候选验收通过

1. 将修复纳入 #69 的候选版本。记录各次 push 和 PR 的事件 SHA、实际检出 SHA 和 tree。PR 使用合并结果检出时，单独记录其源分支 SHA。要求 Windows、Ubuntu 同一候选的 SR1 和 E2 全部完成，核验原始身份记录和退出码。历史阶段的预期失败不能充当本轮成功记录。
2. 核对受影响的原有工作流、SR2 的 6+5、B312 的 16 项、Anima 真实运行时与 B3-C 真实 CPU 检查。确认所需检查实际运行，排队、取消、缺失和跳过均不能作为通过证据。
3. 在最终候选上复查已安装环境的七入口 CLI 49 项、预览、导出、Start、直接 Trainer 与 Standard 回归。一次确认只用于当前任务，不能写入配置或覆盖资产、参数归属、精度及恢复检查。旧提交的 CLI 日志只提供历史基线。
4. 按[现有 R2 计划](qg2-mr-r2-2-sr1-b-fsr-sr1-b-green.md)独立复审共享 GPU 工具，在具备条件的主机手动执行共享 8 项、14 阶段回归及单独的基线矩阵。保留原始失败记录，使用新的输出目录。CPU 检查不授予 CUDA 资格。

### 追加的两项 GPU 基线修复

在 `900ab4e` 上，共享回归通过 8 项 14 阶段，独立合成基线通过 18/20。两个失败都在优化器路径上，复现后单独处理。E2 额外执行三个 CPU 回归，独立于上述 935 个发现项。

- `SGDNesterov8bit` 的构造函数要求显式默认学习率。传入首组学习率，每组仍使用自己的路由值。CPU 以严格的构造签名检查两组学习率，实际 bitsandbytes 由 CUDA 基线验证。
- `RAdamScheduleFree` 在 schedulefree 1.4 的默认静默期内允许权重不动。沿用 CPU 测试的八步窗口，仍检查全部权重变化并重新加载优化器状态。无更新的模拟优化器必须失败。其他基线保持一步检查。

修复后的候选需要重新通过双平台 CI、七入口检查、共享 8 项 14 阶段和独立 20/20 CUDA 基线。合成张量的通过记录不授予 SD3 后端资格。

## 3. 合并决策与范围终点

将上述结果、未解决的评审意见、分支保护和必需检查状态列入合并评审。确认依赖顺序 #67 → #68 → #69，变基或更改合并目标后重新核对受影响的候选和检查。全部满足并获得合并授权后再执行。合并后核验 main 的实际触发与结果。

除上述优化器构造修复外，训练实现、资格表、Checkpoint 格式和手动 GPU 工作流保持不变。没有新的可复现阻断问题时，完成上述验收即停止扩展 QG-2。更多优化器、独立签名服务和 SD3 真 Full-BF16 分别跟踪。下一项产品开发是 QG-3 的 SD3.5 Medium 普通 Trainer 审查，QG-4 再做实际训练与恢复。
