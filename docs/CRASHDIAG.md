# 崩溃诊断

引擎或 API 在别人的机器上崩溃时，本机通常没法复现，只能靠对方发回来的材料定位。Qwenox 为此做了三件事：
进程崩溃时自己写一份**崩溃报告**（Windows 附带一个小 **minidump**）；运行中持续记录**飞行记录**，崩溃时一并写出；
API 把排查需要的东西打成一个**诊断包**（zip），对方只要把这个文件发回来。

## 用户怎么做

**Windows（网页启动器 / 托盘程序）**

- 引擎意外退出时，API 会自动生成诊断包。网页启动器的状态详情会带上包路径，也可以直接到 `logs\diag\` 获取。
  独立运行 `build\qwenox-win.exe` 的托盘模式时，还会弹出“引擎意外退出，已生成诊断包”；点击该提示可在资源管理器中选中 zip。
- 没有崩溃但觉得不对劲（卡住、变慢、输出异常）时，右键启动器或 API 的托盘图标 →“导出诊断包…”。几秒后资源管理器会打开并选中
  生成的 zip。引擎在运行时，包里还会多一份它当前的在线快照。
- 诊断包都在 `logs\diag\`，只保留最近 10 个。崩溃报告在 `logs\crash\`。

**Linux（start_hgn.sh / start_gguf.sh，或网页启动器）**

- 引擎意外退出时，启动脚本会自动生成诊断包。直接运行脚本时终端会打印路径；经网页启动器运行时，该输出位于本次 `logs/launcher-*.log`。
- 手动生成：`build/qwenox-api --collect-diag`。不监听端口，打完包后打印 zip 路径，引擎正在跑也可以用。

**HTTP**：`POST /admin/diag` 生成诊断包，返回 `{path, name, bytes, url}`；`GET /admin/diag/file?name=…`
下载。设置了 `QWENOX_API_ADMIN_KEY` 时，两个接口都要求管理密钥；没设密钥时不校验，与其它 `/admin` 接口一样。

## 预填充停滞

在引擎日志中搜索 `[prefill-watch]`。Windows API 启动的引擎写入
`logs/engine-api-*.log`。请保留故障进程的日志，自动重启后的进程另写一份。

服务请求的预填充分块提交完毕后，独立线程监控末层事件等待和最终读回。
连续 15 秒没有观察到新完成的层或探针时输出 `stall`，持续停滞时每 30 秒再报一次。
默认连续 120 秒无进展时输出 `timeout`，尝试写崩溃报告并以退出码 86 结束引擎。
各槽在途请求都会中断。监控线程不查询 HIP。排队、PLE 读盘、提交算子、层间让出、
后续 MTP 处理和解码均在计时范围之外。事件查询返回成功和未就绪以外的状态时，
引擎立即记录 `query-error` 和 HIP 错误码，以退出码 1 结束。

- `req/slot` 标识请求和槽位，`base/P` 是分块的绝对起点和实际长度。
  `done` 是已确认完成的最高层号，`next` 是下一个待确认层，均从 0 开始，
  `-1` 表示没有对应层。普通进度行的 token 数由已完成层数折算。
- `kind` 标明待确认层走 GDN 还是 QSA，`stage=layer` 仅定位到层。
  设置环境变量 `QWENOX_PREFILL_TRACE=1` 可在每层增加三个事件，将待确认范围细分为
  `hc-in`、`attention`、`hc-mlp`、`moe+write`。探针默认关闭，会影响提交时序。
  `stage=readback` 覆盖末层事件之后的尾部计算和拷贝。事件边界无法单独证明具体算子出错。
- `idle_ms` 为连续无进展时间，`cancel` 为采样时的取消标志，`hip_error/query_layer`
  在查询失败时标明错误码与查询层号。系统可用内存和进程驻留内存以 MiB 记录。
- 环境变量 `QWENOX_PREFILL_STALL_SEC` 接受 30–86400 秒，0 仅告警，非法值使用默认值。
  Windows 下在启动 API 前设置。显式 HIP 错误始终按致命错误处理。

Windows API 对自己启动且已就绪的引擎，在退出码为 86 时先走诊断打包流程，
再按启动配置自动重试一次。收到停止请求、端口被占用、重试进程再次退出时均不再拉起。
手动启动后重新获得一次重试机会。外部引擎和 Linux 脚本由各自的进程管理方决定如何恢复。
主机模拟回归见 [构建与测试](BUILD.md#预填充停滞回归)。

## 诊断包里有什么

| 文件 | 内容 |
| --- | --- |
| `summary.txt` | 打包原因、引擎退出码及其含义、各份崩溃报告的要点、包内文件清单 |
| `engine.log` / `api.log` | 引擎 / API 日志（引擎取开头 512 KB + 结尾 8 MB，API 取开头 256 KB + 结尾 4 MB） |
| `crash/*.txt` / `crash/*.dmp` | 本次引擎进程的全部崩溃报告与 minidump，外加时间窗内的其它崩溃文件，最多 6 个（`.txt` 和 `.dmp` 分别计数） |
| `crash/*.sym.txt` | Linux：用 `addr2line` 把报告里的栈帧还原成函数名与源码行 |
| `engine-live.txt` | 打包时引擎还在运行：经 `DIAG` 动词取回的飞行记录与最近 HIP 调用点 |
| `engine-live.dmp` | Windows，引擎由本 API 拉起且在运行：在线 minidump（看卡死时各线程停在哪） |
| `system.txt` | 系统版本、CPU、内存、显卡与驱动版本、TDR 设置、电源计划、GPU 相关环境变量 |
| `events.txt` | Windows 事件日志：显卡驱动复位（Display 4101）、意外重启/睡眠唤醒（Kernel-Power）、蓝屏、低内存、WHEA 硬件错误、程序崩溃/无响应（Application Error / WER / LiveKernelEvent） |
| `kernel.txt` | Linux：内核日志里与 amdgpu/kfd/drm/OOM/段错误/挂起相关的行 |
| `service.conf` | 配置；名字含 KEY / TOKEN / SECRET / PASSWORD / AUTH 的值打码为 `***` |
| `logs-index.txt` | `logs/`、`logs/crash/`、`logs/diag/` 的文件清单 |

事件日志与内核日志的时间窗覆盖引擎整个运行期，至少 72 小时，最多 7 天。

**隐私**：包里没有请求或回复的正文、模型文件、KV 缓存。minidump 只含线程栈、模块列表和栈上直接引用的少量内存，
其中可能夹带正在处理的文本片段；介意的话删掉 `crash/*.dmp` 与 `engine-live.dmp` 再发，`.txt` 报告已包含主要信息。

## 崩溃报告怎么读

文件名 `crash-<程序>-<pid>-<时间>.txt`，程序是 `engine` 或 `api`。从上到下：

- `kind` / `code` / `signal`：崩溃类别。Windows 是异常码（`0xC0000005` 访问冲突、`EXCEPTION_STACK_OVERFLOW` 栈溢出…），
  Linux 是信号与 `si_code`（`SEGV_MAPERR` = 地址没映射，`SEGV_ACCERR` = 有映射但权限不对）。`abort` / `terminate` /
  `fatal` 是程序主动结束（未捕获的 C++ 异常、HIP 调用失败、KV 页池耗尽等），`message` 写明原因。
- `last C++ exception thrown`（Windows）：最近一次抛出的 C++ 异常，abort / terminate 类报告靠它看出原因。
- `thread`：出错线程，标出是否主线程；Windows 另给出线程入口所在模块（例如 `amdhip64_7.dll+…` 就是 HIP 运行时自己的工作线程）。
- `fault`：访问冲突的读 / 写 / 执行，以及被访问的地址。
- `fault-region`：该地址当时的内存状态，这是区分问题类型的关键：
  - `FREE` / `UNMAPPED`：地址根本没映射，或者映射已经释放。如果前后相邻区里有一块大小合适的映射，多半是越界或释放后使用；
    如果地址完全不像正常指针（很小、或高位是乱码），多半是指针本身被写坏了。
  - `COMMIT … protect=READONLY`（或 `r--p`）：映射还在但只读，写它就会出错。
  - 显存 / 共享内存映射失效（例如驱动复位之后）时，常见的现象是地址落在一段刚好不存在的区间里，同时 `events.txt` 里有 Display 4101。
- `pc` / `pc-region`：出错指令所在的模块与偏移。
- `registers`、`stack`：寄存器与栈回溯；Windows 报告另含出错指令附近的 `code bytes`。Windows 用 `.pdata` 展开，Linux 用 `backtrace()`。
  `pc` 不在可执行映射里时（跳到了坏地址），Linux 跳过回溯，只给 `stack scan`。
- `stack scan`：栈上指向代码区的值，栈展开失败时可以从这里找线索。
- `first-chance …`（Windows）：最近出现过的致命类异常，包括被接住的。
- `last HIP calls`：引擎最近的 HIP 调用点（`CK(...)` 宏所在的文件:行与表达式），可以看出崩溃前在做什么拷贝或同步。
- `flight recorder`：最近 512 条事件，包括请求进槽、命中缓存、prefill 进度、解码进度、kvsnap / rckpt 存取、图捕获、连接进出。
- `environment`：启动时的系统、驱动、电源、TDR、HIP 设备与 GPU 栈 DLL 版本、`QWENOX_*`/`HIP_*` 等环境变量。
- `loaded modules`（Windows）/ `/proc/self/maps`（Linux）：模块地址表，用来把地址换成"模块+偏移"。

引擎日志里同时会有两行摘要：`[crashdiag] CRASH …` 与 `[crashdiag] report: <路径>`。

## 开发者：把 minidump 还原成源码行（Windows）

`build_win.sh` 默认给引擎和 API 生成 PDB（`build/qwenox-engine-win.pdb`、`build/qwenox-win.pdb`）。PDB 只对应**同一次编译**
的 exe。`release_win.sh` 默认把 PDB 一起放进发行包的 `build/`（`--no-symbols`
可排除），所以用户拿到的包本身就带符号，不需要再单独发符号包；发版时确认
`dist/<包名>/build/qwenox-engine-win.pdb` 和 `qwenox-win.pdb` 存在即可。

如果不想让用户拿到 PDB，可在打包时加 `--no-symbols`，然后用
`bash tools/pipeline/pack_symbols_win.sh` 另存一份自己留档。

收到 `.dmp` 后，用发行包 `build/` 里的 PDB（或自己另存的符号包），用 WinDbg 或 cdb 打开：

```
cdb -z crash-engine-1234-20261022-103433.dmp -y "<发行包>\build;srv*%LOCALAPPDATA%\symbols*https://msdl.microsoft.com/download/symbols" -c ".ecxr; kv; ~*k; q"
```

`.ecxr` 切到出错现场，`kv` 是出错线程的栈，`~*k` 是所有线程的栈。崩溃报告也已经嵌在 dump 的注释流里（WinDbg 的 `.dumpdebug` 可以看到）。
AMD 的 DLL 没有公开符号，栈里落在 `amdhip64_7.dll` 内的帧只能看到"模块+偏移"；用 `BUILD-INFO.txt` 里的 PE 时间戳核对是同一版本的 DLL，
再反汇编该偏移所在的函数（`dumpbin /disasm` 或 `objdump -d --start-address=…`），结合导出表和内嵌的源码路径字符串判断是哪段运行时代码。

Linux 下 `build.sh` 给引擎主机代码加 `-g1`（只有行号表，GPU kernel 与代码生成不变，`QWENOX_HOST_DEBUG=0` 关闭），诊断包里的
`crash/*.sym.txt` 已经是还原好的函数与源码行。

## 自测

分发前，或者在一台新机器上第一次运行时，用一条命令验证整条链路：

- Windows（Git Bash，先 `bash build_win.sh all`）：`bash tools/crashdiag_test_win.sh`。约 1–2 分钟，不读取模型内容。
  A 段逐种制造崩溃并检查报告和 minidump，但仍需可用的 `gfx1151` GPU 与 HIP 运行库；B 段生成并检查诊断包；
  C 段让 API 拉起一个启动即崩溃的引擎并检查自动打包，API 启动前会检查 `service.conf` 中主模型、n-gram 及未置空的附加权重路径是否存在。
  C 段还要求引擎端口 8730 和测试 API 端口 18731 都空闲，任一被占用就跳过。D 段检查 PDB。最后一行是 `CRASHDIAG WIN TEST: PASS / FAIL`。
- Linux：`bash tools/crashdiag_test.sh`。A、B 两段不需要 GPU（独立测试程序逐种崩溃，再打一个诊断包）；
  有 `build/qwenox-engine` 时执行 C 段引擎自测，需要可用的 `gfx1151` GPU 与运行库；有 `build/qwenox-api` 时执行 D 段真实诊断包测试。
  最后一行是 `CRASHDIAG LINUX TEST: PASS / FAIL`。

单独触发一次崩溃：`qwenox-engine --crash-test <kind>`，kind 为 `write read exec abort throw stack thread fatal hipfatal`。
也可以用环境变量 `QWENOX_CRASH_TEST=<kind>` 配合 `QWENOX_CRASH_TEST_AT=start|ready|gen`，分别在启动后、模型就绪后、第一个请求进槽时崩溃。
直接引擎自测也会先执行 `gfx1151` 设备选择与 HIP 初始化；没有受支持的 GPU 时，不会进入崩溃处理器自测。

## 开关

| 设置 | 作用 |
| --- | --- |
| `QWENOX_CRASH_DIAG=0` | 不安装崩溃处理，不生成崩溃报告或 minidump |
| `QWENOX_CRASH_DUMP=0` | 只写文本报告，不写 `.dmp`；Windows API 拉起引擎时也支持 service.conf `CRASH_DUMP=0`，环境变量优先 |
| `QWENOX_CRASH_DIR` | 崩溃报告目录（默认 `<工作目录>/logs/crash`，启动器通常将工作目录设为项目根） |
| `QWENOX_PDB=0`（编译时） | `build_win.sh` 不生成 PDB |
| `QWENOX_HOST_DEBUG=0`（编译时） | `build.sh` 不给引擎主机代码加行号表 |

## 实现要点与取舍

- 代码在 `src/crashdiag.h`（引擎与 API 共用，header-only）与 `src/api/diagpack.cpp`。
- **Windows 的报告由未处理异常过滤器写**：只有没人接住的异常才会到这里，运行库自己用 `__try` 接住的探测性访问冲突不会产生误报。
  amd_comgr 里的 LLVM 在 HIP 初始化时会把顶层过滤器换成它自己的，而且不往下传，所以引擎在 HIP 初始化之后、模型就绪时、
  每个请求进槽时，以及每 1024 次 HIP 调用，都会把我们的过滤器装回顶层；写完报告再调用 LLVM 的过滤器，它的栈打印仍会出现在日志里。
  栈溢出和堆损坏不可能被正常接住，由向量化异常处理当场写。
- **未捕获的 C++ 异常**：MSVC 的 terminate 处理器是每线程的，工作线程里没接住的异常会直接 abort，报告里看不到原因。
  所以向量化异常处理在每次 C++ 抛出时记下类型名与 `what()`，报告里给出 `last C++ exception thrown`。
- **写报告的工作交给预先创建的线程**：栈溢出时出错线程没有余下的栈可用，minidump 也应该由别的线程来写。报告分三段落盘：
  先写核心信息（不取任何锁），再写模块表，最后写 minidump，所以即使某一步卡住，前面的内容也已经保存。
- **Linux 信号处理只用异步信号安全的调用**（`open`/`write`/`read`，数字格式化是自己写的），在备用栈上运行。写完后返回，让出错指令重新执行，
  进程按默认动作结束，退出码和 core 不受影响。
- **minidump 保持很小**：只含线程信息、模块表、栈与栈上直接引用的内存，没有进程里那 90 多 GB 的权重和 KV。
- **飞行记录是无锁环形缓冲**：每条 120 字节，记一条约几百纳秒，只在请求级和秒级的位置埋点。HIP 调用点每次只记一个编译期字符串指针和时间戳。
- **后台进程不弹"已停止工作"对话框**：否则崩溃进程会停在对话框上不退出，监管方拿不到退出码。Windows 错误报告（WER）照常记事件日志。
- **`__fastfail`（`0xC0000409`）不经过任何进程内处理器**，这种情况只有退出码，以及 `events.txt` 里 Application Error 1000 给出的出错模块与偏移。
