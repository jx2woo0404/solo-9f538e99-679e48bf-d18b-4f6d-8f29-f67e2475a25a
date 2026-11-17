# 容错分布式逻辑回归训练台（单任务）

质检缺陷分类器的训练网页。两个**独立 CPU 进程**各自持有互斥的样本分片，每轮
交换结果、合并为**全数据平均梯度**后**同步更新**；任一进程退出即暂停整组，
容器重启后可从最后已确认轮恢复，恢复结果与不中断训练**逐位一致**。

## 1. 快速启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

三个容器、三个独立持久卷：

| 服务 | 角色 | 持久卷 |
| --- | --- | --- |
| `coordinator` | FastAPI 网页 + 编排 + 确认落盘 + 权重工件 | `coord_data`（`/data`）|
| `worker1` | 独立 CPU 训练进程，持有前 ⌈n/2⌉ 行 | `worker1_data`（`/data`）|
| `worker2` | 独立 CPU 训练进程，持有其余行 | `worker2_data`（`/data`）|

停止后数据保留：`docker compose down` 再 `up` 仍可恢复；如需清空用
`docker compose down -v`。

## 2. 数据与训练规格

* CSV：两列数值特征 `x1,x2` + 一列 0/1 标签 `label`，2～200 行，可含表头。
* 逻辑回归：增广向量 `[1, x1, x2]`，权重含偏置共 3 个，float64。
* 损失：全数据二元交叉熵（BCE）；参数 **w 与动量 v 均零初始化**。
* 超参固定：学习率 `lr=0.1`、动量 `momentum=0.9`；轮数 1～100。
* 更新（经典动量 SGD）：`v ← 0.9·v − 0.1·grad`，`w ← w + v`。

## 3. 网页操作

1. 选择 CSV、填写轮数 → **上传并建组**（自动做确定性互斥分片并下发）。
2. **开始**：打开一个训练代（generation），两侧对齐到已确认轮后逐轮训练。
3. 页面显示：已确认轮次、最新全数据损失、损失曲线、两个进程的 PID/代/持久化轮次。
4. 故障注入：
   * **人工延迟**：对每个进程的 `prepare/gradient/commit` 响应加 0～120 秒延迟；
   * **强杀 worker1/worker2（SIGKILL）**：容器入口守护自动重启该进程。
5. 进程退出后整组自动 **paused**；点 **故障后恢复（Resume）** 继续。
6. **清除当前任务（Reset）**：两阶段、崩溃安全的撤销流程，见 4.5。
7. **下载已确认权重**：对应某一已确认轮的不可变快照（`weights_latest.json`
   只是指针，实际下发 `weights_round_XXXX.json`），见 4.4。

## 4. 容错与一致性协议（为什么恢复后数值一致）

### 4.1 轮协议
每轮协调者并行向两个 worker 发 `gradient`，worker 返回各自分片的**逐样本残差**
`p−y`；协调者按数据集原始行序拼接残差，用**一次**矩阵乘法重建全数据平均梯度
（与单进程参考实现完全相同的求和顺序），再把同一梯度并行发给两个 worker 做
`commit`。worker 在返回前用 **temp+fsync+原子 rename** 落盘新的 `w/v/round`。

### 4.2 确认规则（不跳轮、不重复应用）
* 只有**两侧同一轮、同代的参数与动量都完整持久化**后，协调者才原子写入
  `status.json` 确认该轮；确认前页面与权重都不会前进。
* 允许重做未确认轮；worker 的 `commit` 对已持久化轮幂等（返回 `dedup=true`，
  不二次应用），且拒绝非 `当前轮+1` 的提交，因此无法跳轮。
* 协调者自身在轮中被杀：重启 lifespan 把 `running` 改为 `paused`，未确认轮作废，
  下次 Resume 经 `/prepare` 把两侧回滚到最后确认轮后重做。

### 4.3 代际围栏（旧组迟到消息不能推进新组）
每条协议消息都带 `task_id + gen`。每次开始/恢复 `gen` 严格 +1，worker 只服务
`/prepare` 安装的当前代；旧代或未知任务的消息一律 `409/410` 拒绝，不改变任何状态。

### 4.4 持久化与权重
* 所有 JSON 均原子写（临时文件 → fsync → `os.replace` → 目录 fsync），读者只会
  看到上一完整版本或新版本，不会看到半写文件。
* 权重每轮先写不可变文件 `weights_round_XXXX.json`，最后原子切换 `weights_latest.json`；
  保存失败时上一完整轮工件保持不变，下载内容永远只对应已确认轮。
* **下载即快照**：`/api/weights` 先读指针确定轮次，再打开该轮的**不可变文件**并固定
  文件描述符后流式返回，响应头里的文件名与载荷的轮次/参数/动量属于同一份工件；确认
  下一轮时即使替换了指针，已受理的下载仍完整交付受理时那份文件，不会出现“文件名是
  第 3 轮、内容是第 4 轮”。
* 发布失败（如目录只读导致 `OSError`）不会中断训练：确认照常落盘到 `status.json`，
  训练结束时按确定性参考轨迹（无随机数）把缺失的每轮工件**逐位重建**，重建期间旧工件
  始终可用。

### 4.5 任务清除（Reset）的两阶段撤销协议
旧实现只删除协调者本地文件，导致网页已清空而 worker 仍受理旧任务、旧权重仍可下载。
现在的清除流程：

1. **先落盘清除标记 `reset.json`**：标记存在期间，所有任务操作与权重下载一律 409/404
   拒绝，网页状态显示 `clearing`，因此不会出现“网页空、worker 还在跑旧任务”的分裂态。
2. **撤销两侧 worker 的操作资格**：协调者向两个 worker 发 `/discard`，worker 先把
   `task_id` 写入持久化墓碑 `discarded.json`，再删除自己的 `shard.json/state.json`。
   墓碑随卷持久化，worker 重启后仍永久拒绝该任务的任何消息（410），也拒绝为该
   `task_id` 重新 `/load` 或 `/prepare`。
3. **最后清理协调者本地**：仅当两个 worker 都已持久撤销后，才删除 `job.json`、
   `status.json` 与整个 `weights/` 目录，并最后删除清除标记。

崩溃/失联语义：

* 任一 worker 失联：该 worker 的撤销带退避无限重试，`POST /api/reset` 立即返回 202，
  后台继续；worker 恢复后自动完成撤销。重置可重复 POST，所有步骤幂等。
* 协调者在清除中途退出：重启 lifespan 发现 `reset.json` 即后台续做同一清除，结局只能是
  “旧任务仍完整可用”或“三侧全部清空”，不会停在中间态。
* worker 在墓碑写入后、文件清理前被杀：重启时持久化加载逻辑自检并补完清理
  （tombstone 与残留 shard 同存时以墓碑为准）。
* 清除完成后上传新任务会生成全新 `task_id`；旧任务的迟到消息因墓碑 + 代际围栏被
  410/409 拒绝，无法影响新训练。

## 5. 故障演练

```bash
# 训练中强杀一个进程（网页按钮等价）
docker compose kill worker1
# 观察网页：整组 paused；worker1 入口守护自动重启
# 点“故障后恢复”，最终损失/权重与不中断训练一致

# 协调者（网页自身）在轮中重启
docker compose restart coordinator

# 全集群重启（卷保留）
docker compose down && docker compose up -d
```

内置参考轨迹接口 `GET /api/reference` 返回同输入单进程不中断训练的逐轮
权重/动量/损失，测试用它做逐位比对。

## 6. 本地测试（无需 Docker）

```bash
pip install -r requirements.txt pytest
python -m pytest tests/ -q
```

* `tests/test_lrmath.py`：分片残差重建梯度与单进程梯度逐位相等、可重复、数值稳定。
* `tests/test_integration.py`：拉起 3 个真实 uvicorn 进程，覆盖
  干净训练一致、worker 强杀恢复、协调者轮中重启、全集群重启、旧代消息围栏、
  commit 幂等去重、`/prepare` 回滚、CSV 校验、仅确认轮可下载权重。
* `tests/test_reset_and_weights.py`：清除全链路（worker 墓碑持久化与重启后拒绝、
  worker 失联重试、协调者重启续做未完成清除、清除后旧消息不影响新任务）、
  下载快照一致性（文件名/轮次/参数/动量同属一份不可变工件）、
  权重发布失败保留旧工件并在恢复后逐位重建。

## 7. 目录结构

```
app/
  lrmath.py        # 纯 NumPy 逻辑回归数学（float64，无随机数）
  storage.py       # 原子/崩溃安全 JSON 持久化
  worker.py        # 独立训练进程：分片、围栏、幂等提交、墓碑撤销、强杀/延迟
  coordinator.py   # FastAPI 网页与编排：状态机、确认、权重工件、两阶段清除
  web/index.html   # 单文件操作网页（无外部 CDN）
  entrypoint-*.sh  # 容器入口（worker 含 SIGKILL 后重生守护）
tests/             # 单元 + 端到端故障注入测试（含清除/下载故障链）
docker-compose.yml # 三服务 + 三个独立持久卷 + 健康检查
Dockerfile
```
