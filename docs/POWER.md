# 功耗与温度读数：哪些可信、为什么

控制台"功耗""温度"卡片的数据源是 `src/api/power.cpp`。目标平台只有 gfx1151
（Strix Halo），本文记录实测结论，解释为什么只显示整封装功耗、为什么单独的
CPU 功耗拿不到。

## TL;DR（gfx1151, RYZEN AI MAX+ 395 / Radeon 8060S）

| 读数 | 状态 |
|---|---|
| 整机封装 (ASIC_P) | ✅ 真实，唯一可信的功耗 |
| GPU 功耗 (GFX_P) | ❌ 残桩（GPU 满载 99% 也只报 11W），不上报 |
| CPU 功耗 (CPU_P) | ❌ 残桩（CPU 满载只报 3W），不上报 |
| SoC 功耗 | ❌ 无此传感器 |
| GPU / SoC 温度 | ✅（Windows: ADL `T_GFX`/`T_SOC`；Linux: `amdgpu` `edge`/`junction`） |
| CPU 温度 | Windows: ❌ 恒 0，隐藏；Linux: ✅ `k10temp`（回退 `zenpower`）`Tctl`/`Tdie` |

**单独的 CPU 功耗对纯用户态不可得**（原因见文末），软件只显示能确认真实的读数，
残桩一律隐藏，而不是展示恒为 0 的假数据。

## 读取路径

- **Windows**: ADL PMLog（运行时装载 `atiadlxx.dll`，调 `ADL2_New_QueryPMLogData_Get`）。
  这是 APU/核显上唯一可用的 AMD 官方用户态通道；OverdriveN/5 在 APU 上读不到功耗。
- **Linux**: amdgpu hwmon sysfs `power1_average`（µW）+ `tempN_input`（按 label 认
  edge/junction），CPU 温度走 k10temp（缺则 zenpower）的 Tctl/Tdie。

读数是传感器瞬时值，纯驱动/sysfs 调用，不影响推理。读不到的字段 API 返回 `null`，
前端自动隐藏该行。

## 实测证据（Windows，ADL PMLog）

测试方法：`tools/npuprobe/pmlog.cpp`（`pmlog dump` 打印全部支持的传感器），
三组对照——空闲 / 16 线程 CPU 满载 / GPU 满载（hipMemset 循环，ACT_GFX 99–100%）。

### gfx1151 (RYZEN AI MAX+ 395)

| 场景 | ASIC_P(23) | GFX_P(30) | CPU_P(33) |
|---|---|---|---|
| 空闲 | 17 W | 1 W | 0 W |
| CPU 满载 | 72 W | 1 W | 3 W |
| GPU 满载 | 79 W | 11 W | 0 W |

- 只有 ASIC_P 随负载真实变化，且数值合理（空闲 ~17W，满载 ~75W）。
- GFX_P(30) 是残桩：GPU 满载也只报 11W；此平台无电压/电流传感器（21/31）可交叉验证。
- CPU_P(33) 是残桩：CPU 满载只报 3W。
- 传感器 71/72 虽报 supported，但在 ADL 头文件里是 `PMLOG_RESERVED_13/14`（保留位），无意义。
- T_CPU(32) 恒 0；T_GFX(28)/T_SOC(29) 正常。

### 佐证：8745HS (Radeon 780M，非目标平台)

| 场景 | ASIC_P(23) | GFX_P(30) | GFX_V(21)×GFX_I(31) | CPU_P(33) |
|---|---|---|---|---|
| 空闲 | 10–22 W | 18–25 W | 1.26V×20A = 25.2 W | 2 W |
| CPU 满载（GPU 闲置） | 44 W | 36–48 W | 1.26V×33A = 41.5 W | 4 W |
| GPU 满载 | 49 W | 39 W | 0.97V×41A ≈ 39 W | 3 W |

- 这颗芯片上 GFX_P(30) **逐点等于 GFX_V×GFX_I**，是真实传感器——但纯 CPU 满载
  （GPU 800MHz/6% 活动）时它也冲到 40W+：CPU 核与 GPU 共用一条供电轨，
  传感器 30 是"核心轨功耗（CPU+GPU 合计）"，不是 GPU 单独功耗。
- CPU_P(33) 同样是残桩（满载 ≤6W）。
- 结论：即使在传感器"真实"的 APU 上，ADL 也给不出 CPU 或 GPU 的单独功耗。

## 代码行为

`power.cpp` 只读 gfx1151 上确认真实的传感器：

1. **整机封装**：ASIC_P(23)，回退 SSPAIRED_ASICPOWER(46)、BOARD_POWER(73)。
2. **温度**：T_GFX(28)（回退 EDGE(8)）、HOTSPOT(27)、T_CPU(32)、T_SOC(29)，
   只收 1–150 °C 区间的值，恒 0 的坏传感器（gfx1151 的 T_CPU）自动隐藏。
3. **GFX_P(30)/CPU_P(33) 不读**：gfx1151 上是残桩。接口里的 `gfx_watts`/`cpu_watts`
   恒为 -1，前端隐藏对应行。

AMD 驱动更新后如果行为变了，重跑一次 `pmlog dump`（空闲/CPU 满载/GPU 满载三组）
即可重新判定要不要放开某个传感器。

## 为什么不做单独的 CPU 功耗

CPU 真实功耗的唯一硬件来源是 SMU（电源管理协处理器）或每核能量 MSR
（`0xC001029A` 每核 / `0xC001029B` 整封装，Zen 能量单位 2⁻¹⁶ J），
**两条路都必须在内核态（ring 0）访问**。Windows 上的可行性与代价：

| 途径 | 结论 |
|---|---|
| ADL / ADLX | 本项目现用；APU 上无 CPU 功耗（ADLX 只有 GPU 指标） |
| WMI 电源计 / EMI 能量计数器 | 桌面/迷你机不存在或恒 0（电池设备，接交流电） |
| SRUM / E3 能量估算 | 按模型估算的每进程能耗，非实时功率，精度不够 |
| Ryzen Master 驱动 (`AMDRyzenMasterDriverV32`) | 设备节点存在但 ACL 拒绝非管理员；IOCTL 接口私有且按版本演进，脆弱 |
| WinRing0 / inpoutx64（RyzenAdj、旧版 LibreHardwareMonitor） | 已在微软易受攻击驱动黑名单上，开内核隔离（HVCI）的系统拒绝加载 |
| PawnIO（新版 LibreHardwareMonitor/SMUDebugTool） | 可行：签名驱动 + 脚本化 RDMSR/SMN，不在黑名单；需管理员装一次 |
| 自写 KMDF 驱动 | 技术上几十行（RDMSR 差分即可），但需 EV 证书 + 微软 Attestation 签名 |
| HWiNFO64 / AIDA64 共享内存 | 可行：它们自带驱动读 SMU，发布到共享内存，读取方免权限；但依赖第三方软件常驻 |

综上：单独的 CPU 功耗在 APU 上对纯用户态不可得，本项目的取舍是
"只显示确认真实的读数，残桩一律隐藏"，而不是展示恒为 0 的假数据。

## 复测工具

`tools/npuprobe/pmlog.cpp`（Windows，只依赖 KERNEL32/USER32，拷到任何装了
AMD 驱动的机器即可跑）：

```bat
pmlog.exe dump                     :: 打印全部支持的传感器（index=数值）
pmlog.exe watch 60 pmlog.log       :: 每 250ms 采样时钟/活动率/功耗到日志
```

判定流程：空闲 dump 一次 → CPU 满载（PowerShell `1..16 | % { Start-Job { while($true){} } }`）
dump 两次 → GPU 满载（跑推理或 hipMemset 循环）dump 两次，看哪些传感器跟随哪类负载。

---

## 附：解码冷启动归因——DVFS 频率爬升（2026-11-26 实测）

引擎重启或空闲数分钟后，前 ~35 秒 decode 慢 ~10%（34 → 37.1 平台期），
根因是**平台电源管理的频率爬升**，与代码、PLE 页缓存、预热缺失均无关：

- **排除 PLE 冷页**：同一 seeded prompt 的第 2 个请求（其 n-gram 行已在页
  缓存）并不变快；且 4 分钟空闲（缓存不失效）后性能重新回落。
- **排除"重负载热身"**：13 秒 ~1900 tok/s prefill（接近峰值 GEMM）之后，
  decode 依然只有 ~33。**引擎启动跑 warm pass 解决不了它。**
- **坐实电源管理**：`powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`
  （高性能）后，闲置 4 分钟首个请求立即 37.2 tok/s，无 ramp。

各平台旋钮：Windows 用上面的高性能 GUID（`381b4222-f694-41f0-9685-ff5bb260df2e`
回平衡），或直接用**网页启动器（8729）顶栏的一键「电源 → 设为高性能」**
（Windows 专属，已是高性能时不显示；走 PowrProf API，无需管理员权限）；Linux 用 `amd_pstate=active` + performance governor，并用
`echo high > /sys/class/drm/card*/device/power_dpm_force_performance_level`
直接锁 GPU DPM（效果更强的等价旋钮，`auto` 恢复）。

次要项：**进程重启后**（非空闲后）PLE 表（47.7 GiB mmap）页缓存为空，前
~1-2K decode token 伴随 ~500-2000 次/秒硬缺页，NVMe 上代价几个百分点、
自愈快，量级远小于电源 ramp；表放最快的盘即可（本机已在 NVMe）。

反模式：不要做引擎内"启动 warm decode"对抗 ramp（实测无效，ramp 由电源
策略的时间/空闲驱动而非利用率）；不要 keep-alive 心跳负载（偷带宽费电）。

---

## Linux 宿主同步、并发验证与 PLE 功耗控制

Strix Halo APU 的 Zen 5 CPU CCD 与 Radeon 8060S（`gfx1151`）共享整机封装功耗预算（`PPT`；主机设计持续高性能包络 `110 W`，上限 `120 W`）。若宿主线程或 ROCm 内部信号线程在等待 GPU 时持续自旋，或在并发验证中频繁建毁线程，会额外消耗 `15–25 W` 封装功率并将 `CPU Tctl` 推向高温区，进而使并发负载突破 `120 W` 红线。引擎在 Linux 下默认启用四项零精度损失的宿主省电策略：

1. **阻塞式设备同步（`hipDeviceScheduleBlockingSync`）**：引擎初始化 `gfx1151` 设备时在 Linux 默认设置 `hipDeviceScheduleBlockingSync`，使 `hipStreamSynchronize`、`hipDeviceSynchronize` 与阻塞式 `hipMemcpy`（D2H）在超过极短轮询窗口后转入 KFD 内核事件睡眠，而非占满单核无限忙等。设 `QWENOX_SPIN_SYNC=1` 可显式恢复忙等轮询；Windows 默认保持原 WDDM 调度策略，可通过 `QWENOX_BLOCKING_SYNC=1` 显式开启阻塞同步。
2. **MTP 单段验证图重放（`QWENOX_VGRAPH`）**：Linux 与 Windows 默认对单路 MTP 验证批次按 `P` 捕获单段 HIP Graph（`QWENOX_VGRAPH=0` 可退回逐算子 eager 发射）。图重放将每轮约 800 次算子入队与 80 次跨流 `se_st_` 事件同步收敛为图内硬件依赖，消除 ROCm 信号线程在 eager 跨流等待上的高频主机轮询。
3. **Eager / 并发验证单流共享专家（`QWENOX_SE_PAR_V`）**：在 Linux 上，`se_st_` 副流并行共享专家仅在单段验证图捕获内（`vg_capturing_` 为真，对应单路 `vgraph`）默认开启；在多路并发合批（`prefill_chunk_vseg`）等 Eager 验证路径下默认关闭，共享专家直接与路由专家同流顺序执行，避免每层跨流 `hipStreamWaitEvent` 唤醒 ROCm HSA 信号线程空转（可节省约 `15–20 W` 封装功耗并显著降低 `CPU Tctl`）。显式设置 `QWENOX_SE_PAR_V=1` 或 `QWENOX_SE_PAR_V=0` 可在两端覆盖默认行为。
4. **并发验证零线程内联 PLE 聚集（`P <= 48` / `PleUring` 1024 深度）**：Linux `io_uring` 通道默认以 `1024` 深度初始化（受限环境自动回退 `256`，可单批异步提交多达 `64` 行 `PLE` 读取），`madvise` 内联路径阈值覆盖至 `kVSnapRows = 48` 行，确保 `C=4` 贪心（`P=20`）乃至更高并发验证批次均在调用线程内联完成，避免每轮验证反复创建/销毁工作线程及 `yield()` 自旋屏障。

### Linux 实测基线（Ryzen AI MAX+ 395 / `gfx1151`, Linux 6.18.20, TheRock 10.1.0, 2026-12-07）

#### 单路长上下文（20K 上下文持续生成 1800–2400 token，稳态窗口 `t >= 4 s`）

模型：`Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf`（`QWENOX_GDN_STATE_BF16=0`，采样 `temperature=0.6, top_p=0.95, top_k=20`）：

| 模式与配置 | 进程 CPU 占用 | 稳态封装功耗 `PPT`（峰值） | 稳态 `CPU Tctl`（峰值） | 稳态 `GPU edge` | 解码吞吐 |
|---|---|---|---|---|---|
| MTP 默认（阻塞同步 + `QWENOX_VGRAPH=1`） | `14.8%` | `104.2 W`（`109.0 W`） | `75.8 °C`（`77.1 °C`） | `75.1 °C` | `76.2 tok/s`（2K 上下文 `82.2 tok/s`） |
| MTP 忙等对照（`QWENOX_SPIN_SYNC=1 QWENOX_VGRAPH=0`） | `163.5%` | `119.8 W`（`123.0 W`） | `96.8 °C`（`98.0 °C`） | `76.5 °C` | `77.8 tok/s` |
| 串行默认（`QWENOX_NOSPEC=1`，阻塞同步） | `13.9%` | `111.3 W`（`112.1 W`） | `75.5 °C`（`76.9 °C`） | `75.2 °C` | `74.4 tok/s`（2K 上下文 `76.1 tok/s`） |
| 串行忙等对照（`QWENOX_NOSPEC=1 QWENOX_SPIN_SYNC=1`） | `101.7%` | `112.0 W`（`113.0 W`） | `75.7 °C`（`77.2 °C`） | `75.3 °C` | `74.8 tok/s` |

#### 并发默认配置实测（`PARALLEL=4`, `PLE_URING=1`, `QWENOX_DRAFTER=mtp`, `conc_bench.py --max-tokens 700`, `power_guard.py` 稳态 `t >= 2 s`）

| 模型与并发 | 采样配置 | 稳态 `PPT`（峰值） | `>120 W` 持续 | 进程 `CPU%`（信号线程） | `Tgpu` / `Tcpu` 峰值 | 聚合吞吐 |
|---|---|---|---|---|---|---|
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=1` | `temp=0.6` | `104.2 W`（`110.1 W`） | `0.0 s` | `15.5%`（`6.1%`） | `67.0 / 63.8 °C` | `83.2 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=2` | `temp=0.6` | `105.5 W`（`108.1 W`） | `0.0 s` | `23.6%`（`~7%`） | `68.0 / 67.5 °C` | `104.5 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=4` | `temp=0.6` | `112.6 W`（`118.0 W`） | `0.0 s` | `24.0%`（`6.8%`） | `80.0 / 75.5 °C` | `142.3 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=4` | `temp=0`（`P=20`） | `112.8 W`（`119.0 W`） | `0.0 s` | `18.0%`（`3.5%`） | `79.0 / 76.8 °C` | `145.5 tok/s` |
| `qwen4-35b-a3b-ht4.hgn`（借用 GGUF PLE）`C=1` | `temp=0.6` | `100.5 W`（`105.0 W`） | `0.0 s` | `13.6%`（`5.3%`） | `72.0 / 70.4 °C` | `70.5 tok/s` |
| `qwen4-35b-a3b-ht4.hgn`（借用 GGUF PLE）`C=2` | `temp=0.6` | `106.7 W`（`111.0 W`） | `0.0 s` | `22.8%`（`6.7%`） | `77.0 / 75.9 °C` | `95.0 tok/s` |
| `qwen4-35b-a3b-ht4.hgn`（借用 GGUF PLE）`C=4` | `temp=0.6` | `110.1 W`（`114.1 W`） | `0.0 s` | `21.5%`（`5.9%`） | `81.0 / 79.0 °C` | `121.7 tok/s` |

#### 主板固件 `PPT` 放行与 Linux `amdgpu` `OD_SCLK` 频点上限（`2500 MHz` 生产基线）

Radeon 8060S（`gfx1151`，40 CU）标称的 `2900 MHz` 为轻载/带宽受限场景的最大加速频率（Max Boost Clock）。在 `100%` 占空比的稠密 FP16 WMMA Prefill 下（无论运行 80B `qwen38-flash-next-v2.hgn` 还是 35B `qwen4-35b-a3b-ht4.hgn`，此时宿主进程 `CPU%` 仅 `0–10%`），动态功耗在 `2500 → 2740+ MHz` 高压区间按 $P \propto C \cdot V^2 \cdot f$ 急剧攀升。严格执行 `120 W` 上限的主板固件会由硬件 SMU 自动将满载 WMMA 频率压制在 `~2550 MHz` 以内；而部分 Strix Halo 迷你机主板（如 Sixunited `AXB35-02` / BOSGAME BeyondMax 的 Performance 档位）在 BIOS 中将持续数十秒以上的 `sPPT` / `fPPT` 放宽至 `~150 W` 且未暴露 `hwmon` `power1_cap`，导致长 Prefill 持续顶在 `2730–2745 MHz`、`148–149.1 W` 超出主机 `110 W / 120 W` 安全设计包络。

对此类固件放行过宽的 Linux 主机，直接通过 `amdgpu` 原生 `pp_od_clk_voltage` 将 GPU 最高频 `OD_SCLK`（State 1）锁定为 **`2500 MHz`**（若需额外低温余量可选 `2400 MHz`），即可在不损失带宽受限解码性能的前提下，将长时 `100%` WMMA Prefill 稳态整机 `PPT` 精准压制在 **`108.8–109.0 W`**（严格落在 `<= 110 W` 常规高性能持续设计包络内，并距 `120 W` 上限留有 `11 W` 余量）；同时切除了单路解码等待内存时的 `2900 MHz` 高压空转损耗，使 35B `ht4` 单路解码（20K–30K 上下文 `91–96.7 tok/s`）稳态封装功耗进一步降至 **`64–70 W`（`~58 °C`）**：

| `OD_SCLK` 上限 | 实测满载 `SCLK` | 进程 `CPU%` | Prefill 稳态 / 峰值 `PPT` | `>110 W` / `>120 W` | 35B `ht4` Prefill 吞吐 | 峰值 `Tgpu` / `Tcpu` | 状态判定 |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1850 MHz` | `1809 MHz` | `0–10%` | `58.1 W` / `59.0 W` | `0.0 s` / `0.0 s` | `2436.3 tok/s`（`8K`） | `48.0 / 45.8 °C` | 低温低压区 |
| `2400 MHz`（冷静稳妥） | `2400 MHz` | `0–5%` | `97.1 W` / `98.0 W` | `0.0 s` / `0.0 s` | `3076.2 tok/s`（`32K`）/ `3100.0 tok/s`（`8K`） | `65.0 / 61.6 °C` | `~98 W` 低温持续甜点 |
| **`2500 MHz`（推荐基线）** | **`2500 MHz`** | **`0–5%`** | **`108.8 W` / `109.0 W`** | **`0.0 s` / `0.0 s`** | **`3168.9 tok/s`（`32K`）** | **`68.0 / 62.5 °C`** | **精准卡满 `<= 110 W` 设计包络** |
| `2600 MHz` | `2600 MHz` | `0–10%` | `120.1 W` / `121.1 W` | `8.2 s` / 擦过 `120 W` 线 | `3235.8 tok/s`（`32K`，仅快 `+5.2%`） | `74.0 / 67.1 °C` | `120 W` 硬件边界频点（`+23 W` 仅换 `+5.2%`） |
| `2900 MHz`（未限频） | `2743 MHz` | `4–8%` | `148.0 W` / `149.1 W` | 持续 `> 10 s` 超限 | —（`80B v2` 护栏中止） | `86.0 / 92.1 °C` | 高压陡墙区（禁止长跑） |

（实测平台：Sixunited `AXB35-02` / Ryzen AI MAX+ 395 / `gfx1151`, Linux 6.18.20, TheRock 10.1.0, 2026-12-08；`qwen4-35b-a3b-ht4.hgn` 借用 `Q8_0` GGUF PLE，`qwen38-flash-next-v2.hgn` 挂载 `ngram.hgn`。）

即时设置与开机/唤醒持久化方法（自动匹配 `0x1002` AMD GPU 设备节点）：

```bash
# 即时锁定 OD_SCLK 上限为 2500 MHz（写 r + c 并设回 auto 可恢复默认 2900 MHz）
sudo sh -c 'for d in /sys/class/drm/card*/device; do
  [ -f "$d/pp_od_clk_voltage" ] && grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue
  echo manual > "$d/power_dpm_force_performance_level"
  echo "s 1 2500" > "$d/pp_od_clk_voltage"
  echo c > "$d/pp_od_clk_voltage"
done'
```

持久化 `systemd` 单元（`/etc/systemd/system/amdgpu-sclk-cap.service`，`systemctl enable --now amdgpu-sclk-cap.service`）：

```ini
[Unit]
Description=Cap AMD gfx1151 GPU OD_SCLK to 2500 MHz (110W/120W PPT envelope)
After=sysinit.target systemd-suspend.service systemd-hibernate.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'for d in /sys/class/drm/card*/device; do [ -f "$d/pp_od_clk_voltage" ] || continue; grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue; echo manual > "$d/power_dpm_force_performance_level"; echo "s 1 2500" > "$d/pp_od_clk_voltage"; echo c > "$d/pp_od_clk_voltage"; done'
ExecStop=/bin/sh -c 'for d in /sys/class/drm/card*/device; do [ -f "$d/pp_od_clk_voltage" ] || continue; grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue; echo r > "$d/pp_od_clk_voltage"; echo c > "$d/pp_od_clk_voltage"; echo auto > "$d/power_dpm_force_performance_level"; done'

[Install]
WantedBy=multi-user.target sleep.target
```

---

## 专用功耗检查模块：`tools/power/power_guard.py`

1. **测试目的**：在开发与回归阶段统一监控 `gfx1151` 整机封装功耗（`PPT` / `ASIC_P`）、GPU 利用率与频率（`SCLK`）、GPU/CPU 温度及 Linux 进程/逐线程 `CPU%` 归因，自动判定是否符合 `110 W` 高性能持续包络与 `120 W` 上限红线，并在持续超限时主动中止负载以保护硬件。
2. **测试场景**：覆盖单路与多路并发（`C=1 / C=2 / C=4`）解码、贪心大 `P` 验证、长 Prefill 与混合抢占场景；支持 Linux 与 Windows。凡涉及引擎算子、调度、并发、KV/MTP/PLE、同步策略或性能优化的改动，在最终验证阶段均须运行。
3. **前置依赖**：仅需 Python 3 标准库（零第三方包）。Linux 依赖 `amdgpu` hwmon sysfs（`power1_average` 或 `power1_input`）与 `k10temp`/`zenpower`（CPU 温度）；Windows 依赖 AMD 显卡驱动自带的 `atiadlxx.dll`（或 `atiadlxy.dll`）ADL PMLog 接口。
4. **运行方法**（均在仓库根目录执行）：

```bash
# 单次瞬时传感器快照（验证当前机器传感器与包络阈值）
python3 tools/power/power_guard.py --once

# 监控运行中的 qwenox-engine 30 秒，并输出逐线程 CPU 归因
python3 tools/power/power_guard.py --proc-name qwenox-engine --duration 30 --interval 0.25

# 包装并发基准命令并开启超限自动中止保护（持续 >120W 达 5s 即中止负载并报 FAIL）
python3 tools/power/power_guard.py \
  --proc-name qwenox-engine --warmup 2.0 \
  --steady-limit 110 --peak-limit 120 --over-limit-sec 5.0 \
  --abort-on-violation --csv build/tmp/power.csv --json build/tmp/power.json \
  -- python3 tools/bench/conc_bench.py --levels 1,2,4 --rpw 1 --max-tokens 700 --temperature 0.6
```

关键参数：`--steady-limit`（默认 `110` W）、`--peak-limit`（默认 `120` W）、`--over-limit-sec`（默认 `3.0` s）、`--temp-limit`（默认 `95` °C）、`--strict-steady`（稳态均值超 `110 W` 即返回失败）、`--abort-on-violation`（持续超功耗或超温立即向子进程/`--abort-pid` 发终止信号）、`--pid` / `--proc-name`（Linux 逐线程归因目标）。

5. **判定标准**：
   - `PASS`（退出码 `0`）：稳态均值 `<= steady_limit`（`110 W`），且无持续 `>= over_limit_sec` 的 `> peak_limit`（`120 W`）或超温事件。
   - `WARN`（默认退出码 `0`；加 `--strict-steady` 时退出码 `1`）：稳态均值落在 `(110 W, 120 W]` 之间，但未发生持续 `> 120 W` 越线。
   - `FAIL`（退出码 `2`）：发生持续 `>= over_limit_sec` 的 `PPT > 120 W` 或持续超温（`>= 95 °C`），属于严重功耗/散热异常；若被包装命令自身退出非零则返回 `1`。
   - `ERROR`（退出码 `3`）：未能检测到可用功耗传感器。
6. **产物与清理**：默认仅向标准输出打印采样行与最终汇总，不落盘；若指定 `--csv` 或 `--json`，需由调用方按需清理输出文件（建议写入 `build/tmp/`）。脚本退出或触发 `--abort-on-violation` / `Ctrl+C` 时会自动终止所包装的子命令，不残留后台进程；被外部独立启动的引擎/API 服务仍由原启动方负责停止。
