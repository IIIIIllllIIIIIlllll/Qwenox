"use strict";
/* qwenox-api 控制台 v1（中英双语）
 * - 四个页面（总览/用量/请求/采样），hash 路由，左侧按钮分页。
 * - 文案双语：静态文本在 index.html 挂 data-i18n 键，动态文案走 t()；
 *   语言存 localStorage，首次按浏览器语言自动选择，侧栏 EN/中文 按钮切换。
 * - 数据源：/health /memory /power（功耗 + 温度）/admin/overrides /reqstat/page /reqstat/tail。
 *   请求页无筛选条件时走 /reqstat/page 服务端分页（可翻阅全部历史）；
 *   设了筛选条件回退到 tail 最近 1000 条内存过滤。用量页走 /reqstat/usage
 *   的小时聚合（后端进程内缓存，已结束的小时只扫描一次），前端再按本地日汇总。
 * - 界面风格（卡带 / 打孔机 / 构成主义 / Frutiger Aero / 褪色包装 / 千禧艺术字）存 localStorage，<html data-style> 切换皮肤，见"界面风格"一节。
 */

// ---------------- 多语言 ----------------

const I18N = {
  zh: {
    "app.title": "Qwenox 控制台",
    "hint.theme": "切换明暗主题",
    "hint.style": "切换界面风格",
    "style.cassette": "卡带", "style.punch": "打孔机", "style.constructivist": "构成主义",
    "style.aero": "Frutiger Aero", "style.faded": "褪色包装", "style.wordart": "千禧艺术字",
    "nav.overview": "总览", "nav.weights": "权重", "nav.usage": "用量", "nav.requests": "请求", "nav.logs": "日志",
    "common.loading": "加载中…",
    "common.refresh": "刷新", "common.all": "全部", "common.read_failed": "读取失败",
    "common.close": "关闭",
    "common.requests": "请求数",
    "stamp.updated": "更新", "stamp.failed": "请求失败",
    "ov.status": "服务状态", "ov.perf": "实时性能", "ov.model": "模型配置",
    "ov.mem": "显存与内存", "ov.power": "功耗", "ov.kv": "KV 池",
    "perf.state": "当前阶段", "perf.decode": "解码速率", "perf.prefill": "填充速率",
    "perf.accept": "投机接受率", "perf.pp_prog": "填充进度",
    "perf.offline": "未连接", "perf.idle": "空闲",
    "perf.decoding": "解码中", "perf.decoding_n": "解码中（{n} 路）",
    "perf.prefilling": "预填充中", "perf.prefilling_n": "预填充中（{n} 路）",
    "perf.mixed": "填充 {pp} 路 · 解码 {tg} 路",
    "perf.avg_single": "均 {v}", "perf.avg_slot": "均 {v}/路",
    "perf.pp_eff_n": "{n} 路有效",
    "power.socket": "整机封装", "power.gfx": "GPU 功耗", "power.cpu": "CPU 功耗",
    "power.na": "功耗读数不可用",
    "ov.temp": "温度",
    "temp.gpu": "GPU 核心", "temp.hotspot": "GPU 热点", "temp.cpu": "CPU", "temp.soc": "SoC",
    "temp.na": "温度读数不可用",
    "temp.note": "刻度 0–100 °C；≥80 °C 偏热，≥90 °C 过热",
    "temp.warm": "偏热", "temp.hot": "过热",
    "health.status": "状态", "health.busy_field": "忙闲",
    "health.busy_yes": "推理中", "health.busy_no": "空闲",
    "health.inflight": "在途请求", "health.model": "模型",
    "health.context": "上下文", "health.slots": "并发槽位",
    "health.slots_shared": "（共享池 ",
    "health.rope_off": "未启用", "health.tool": "工具调用",
    "health.tool_on": "解析已启用", "health.tool_off": "透传",
    "health.vision": "视觉输入", "health.vision_on": "接受", "health.vision_off": "拒绝",
    "health.chat_template": "聊天模板",
    "log.cat": "分类", "log.level": "级别", "log.source": "来源", "log.endpoint": "接口", "log.detail": "详情",
    "log.time": "时间", "log.clear_logs": "清空日志", "log.confirm_clear": "确认清空所有事件日志（包括磁盘日志文件）？",
    "log.empty": "暂无事件日志",
    "log.meta_file": "日志文件：{p}（共 {n} 条）",
    "log.meta_mem": "仅内存记录（共 {n} 条）",
    "log.note": "记录服务端感知到的结构化错误与告警（如模型聊天模板渲染失败，非引擎故障）。日志文件以 JSONL 持久化，重启后仍可查看。",
    "log.cat_chat_template": "聊天模板",
    "log.src_gguf": "GGUF 内置模板", "log.src_internal_hgn": "HGN 内置模板", "log.src_custom": "自定义模板",
    "log.hint_chat_template": "此错误由模型聊天模板触发，并非推理引擎故障。",
    "log.alert_tpl": "检测到 {n} 条聊天模板报错（非引擎故障，来自 {src}）",
    "log.alert_generic": "检测到 {n} 条服务端错误日志",
    "log.alert_btn": "查看日志",
    "log.cleared": "日志已清空", "log.clear_failed": "清空失败：{m}",
    "led.pwr_tip": "电源：控制台页面已加载",
    "led.link_tip": "与 API 的连接：熄灭 = 页面与 API 断开",
    "led.warn_tip": "告警：绿 = 无告警；红 = API 断连或引擎异常退出",
    "led.eng": "引擎",
    "led.eng_tip_idle": "引擎就绪（空闲）",
    "led.eng_tip_busy": "引擎推理中",
    "led.eng_tip_starting": "引擎启动中…",
    "led.eng_tip_stopped": "引擎未启动（到引擎页或托盘菜单启动）",
    "led.eng_tip_exited": "引擎异常退出（见引擎日志）",
    "led.eng_tip_down": "与 API 断开连接",
    "led.eng_external": "（外部进程）",
    "mem.vram": "显存", "mem.resident": "引擎驻留",
    "mem.vram_peak": "引擎显存峰值", "mem.rss": "常驻主机内存 RSS",
    "mem.pinned": "锁页内存", "mem.accessible": "可访问已提交",
    "mem.offline": "引擎未连接（/memory 不可用）",
    "kv.pool": "页池占用", "kv.active": "活跃会话", "kv.idle_cache": "空闲热槽",
    "kv.rckpt_only": "仅检查点", "kv.free": "空闲可用",
    "kv.type": "KV 精度", "kv.shared": "共享页 / COW", "kv.reserved": "准入预留",
    "kv.rckpt": "RAM 检查点", "kv.rckpt_off": "未启用",
    "kv.rckpt_pinned": "钉住 {p} 页", "kv.pages": "{n} 页",
    "kv.cow": "COW {n} 次", "kv.unpaged": "非分页模式（单槽独占）",
    "kv.offline": "引擎未连接（/kv 不可用）", "kv.unsupported": "引擎版本不支持 KV 池监控",
    "kv.th_slot": "槽位", "kv.th_state": "状态", "kv.th_ctx": "上下文",
    "kv.th_mapped": "池占用", "kv.th_share": "共享 / 独占", "kv.th_req": "请求 / 预留",
    "kv.st_prefill": "填充中", "kv.st_decode": "解码中", "kv.st_busy": "运行中",
    "kv.st_cached": "热缓存", "kv.st_empty": "空闲",
    "kv.resv_tag": "预留 {n} 页",
    "ovr.on": "开", "ovr.off": "关",
    "usage.range": "范围", "usage.d7": "近 7 天", "usage.d14": "近 14 天",
    "usage.d30": "近 30 天",
    "usage.cached": "缓存命中",
    "usage.prompt_tokens": "prompt tokens", "usage.output_tokens": "output tokens",
    "usage.total_tokens": "合计 tokens",
    "usage.empty": "范围内没有请求记录",
    "usage.note": "数据来自 /reqstat/usage 的全历史小时聚合（后端进程内缓存，已结束的小时只扫描一次），按本地日期汇总显示。",
    "req.from": "起", "req.to": "止", "req.size": "每页", "req.clear": "清除筛选",
    "req.time": "时间", "req.input": "输入", "req.prefill_cache": "prefill / 缓存",
    "req.cache": "缓存", "req.uncached": "新增", "req.accept": "接受率 MTP / ngram",
    "req.conc": "并发",
    "req.conc_title": "生成开始→峰值→结束时的在途请求数（含自身）；旧记录无此字段",
    "req.avg": "均值",
    "req.accept_all": "合计", "req.accept_rounds": "轮",
    "req.prev_page": "上一页", "req.next_page": "下一页",
    "req.note_server": "服务端分页（/reqstat/page），可翻阅全部历史；日期与 finish/drafter 为前端过滤（过滤时仅覆盖最近 1000 条）。",
    "req.note_filtered": "已设筛选：后端不支持按条件检索，仅在 /reqstat/tail 最近 1000 条内过滤分页。",
    "nav.sample": "采样", "nav.engine": "引擎",
    "nav.viz_live": "运行视图", "nav.viz_model": "模型结构",
    "hint.viz_live": "实时显示每个 token 选了哪些专家（需 service.conf VIZ=1）",
    "hint.viz_model": "模型结构的 3D 视图",
    "ovr.title": "采样 / 思考参数（服务端覆盖）",
    "ovr.hint": "跟随客户端：不干预。默认值：只在客户端没传该字段时使用。" +
      "强制：不管客户端传什么都改成这个值（max_tokens 的“强制”是上限，超过才压到此值）。" +
      "对 /v1/chat/completions、/v1/responses、/v1/completions 都生效，思考相关字段对 completions 不起作用。" +
      "客户端传入或覆盖注入任一 repeat 字段都会启用 llama.cpp 共享窗口；两个字段都不出现则保持旧 presence/frequency 语义。" +
      "被改写的字段会写进响应头 X-Qwenox-Overrides。保存后立即生效，并持久化到服务端文件，重启后仍有效。",
    "ovr.th_param": "参数", "ovr.th_mode": "模式", "ovr.th_value": "值", "ovr.th_note": "说明",
    "ovr.mode_client": "跟随客户端", "ovr.mode_default": "默认值", "ovr.mode_force": "强制",
    "ovr.bool_on": "开 (true)", "ovr.bool_off": "关 (false)",
    "ovr.save": "保存并生效", "ovr.reload": "从服务端重新读取", "ovr.clear": "全部改为跟随客户端",
    "ovr.key_ph": "管理密钥 (QWENOX_API_ADMIN_KEY)",
    "ovr.s_dirty": "有未保存的修改", "ovr.s_loaded": "已读取", "ovr.s_saved": "已保存并生效",
    "ovr.s_applied": "已生效，但未能写入文件",
    "ovr.e_read": "读取失败：{m}", "ovr.e_save": "保存失败：{m}",
    "ovr.e_persist": "持久化失败：{m}（重启后会丢失）", "ovr.e_http": "HTTP {s}",
    "ovr.confirm_reload": "丢弃未保存的修改？",
    "ovr.confirm_clear": "清空服务端覆盖表，所有参数改为跟随客户端？",
    "ovr.meta_persist": "持久化文件：{p}", "ovr.meta_memory": "仅内存（未持久化）",
    "ovr.e_need": "{k} 需要填写数值", "ovr.e_num": "{k} 不是有效数字",
    "ovr.e_int": "{k} 必须是整数", "ovr.e_range": "{k} 超出范围 {lo} ~ {hi}",
    "ovr.e_positive": "{k} 必须大于 0",
    "ovr.e_effort_unsupported": "当前模板不支持思考强度“{v}”，可选：{opts}",
    "ovr.e_effort_conflict": "35B 模板下「思考开关」与「思考强度」不能冲突（关思考仅能配 off 或跟随客户端，开思考不能配 off）",
    "ovr.effort_off": "off（关闭思考）", "ovr.effort_high_def": "high（默认）",
    "ovr.effort_unsupported_opt": "{v}（当前模板不支持）",
    "ovr.f_thinking": "思考开关", "ovr.f_effort": "思考强度", "ovr.f_preserve": "保留历史思考",
    "ovr.n_thinking": "关 = 模板关闭思考，不输出 reasoning_content；客户端不传时为开",
    "ovr.n_thinking_35b": "35B 模板：关 = 关闭思考（等价 effort=off），开 = 开启思考（默认 high）；留空时由思考强度决定，不可与思考强度冲突",
    "ovr.n_effort": "low / medium / xhigh（客户端传 high→xhigh，minimal→low）；仅思考开启时有效",
    "ovr.n_effort_35b": "35B 模板：off / low / high / xhigh（默认 high，不支持 medium；off = 关闭思考，不可与思考开关冲突）",
    "ovr.n_effort_gguf": "off / low / medium / high / xhigh（按当前 GGUF 聊天模板透传）",
    "ovr.n_preserve": "多轮时历史 assistant 的思考是否放回提示词；不传时保留",
    "ovr.n_preserve_35b": "35B 模板：多轮时历史 assistant 的思考是否保留在提示词中；关 = 仅保留最后一轮 user 之后的思考（默认保留）",
    "ovr.n_temperature": "0 = 贪心；默认 1.0（llama.cpp 默认 0.8），作用于 top_k → top_p → min_p 之后。强制 0 时会去掉请求里的 logprobs",
    "ovr.n_top_p": "默认 0.95；1.0 = 禁用，0 = 仅保留最高概率候选（对齐 llama.cpp，作用于 temperature 之前）",
    "ovr.n_top_k": "默认 20（llama.cpp 默认 40）；0 = 不限（全词表）",
    "ovr.n_min_p": "默认 0（llama.cpp 默认 0.05）；0 = 禁用（作用于 temperature 之前）",
    "ovr.n_seed": "-1 = 每次请求随机（默认）；0 ~ 2147483647 = 固定种子，相同请求可复现；强制 -1 会剥掉客户端传入的 seed",
    "ovr.n_presence": "-2 ~ 2；默认 0（禁用）；与 repeat_penalty / frequency_penalty 共用 repeat_last_n 窗口",
    "ovr.n_frequency": "-2 ~ 2；默认 0（禁用）；与 repeat_penalty / presence_penalty 共用 repeat_last_n 窗口",
    "ovr.n_repeat_last_n": "默认 64；0 = 禁用整个 penalties，-1 = 本请求全历史；共享 prompt + accepted tokens 窗口",
    "ovr.n_repeat_penalty": "默认 1.0，必须 > 0（兼容 repetition_penalty 别名）；与 presence/frequency 共用 repeat_last_n 窗口",
    "ovr.n_max_tokens": "默认值 = 客户端没给输出上限时用它；强制 = 输出上限，客户端给得更大时压到此值",
    "ovr.preset_label": "方案",
    "ovr.preset_save": "另存为方案…", "ovr.preset_del": "删除方案",
    "ovr.preset_name_ph": "方案名称（保存当前编辑框内容）：",
    "ovr.preset_confirm_overwrite": "方案“{n}”已存在，覆盖它？",
    "ovr.preset_confirm_del": "删除方案“{n}”？不影响当前生效的覆盖表。",
    "ovr.preset_applied": "已应用方案：{n}", "ovr.preset_saved": "已保存方案：{n}",
    "ovr.preset_deleted": "已删除方案：{n}",
    "ovr.preset_default_name": "默认",
    "ovr.preset_preview": "预览方案：{n}（尚未生效，点「应用」生效）",
    "ovr.help_sum": "模式说明", "ovr.preset_manual": "手动设置",
    "ovr.save_apply": "应用「{n}」", "ovr.st_live": "● 生效中", "ovr.st_preview": "预览中 · 未生效",
    "eng.status": "引擎状态", "eng.start": "启动引擎", "eng.stop": "停止引擎",
    "eng.state_stopped": "已停止", "eng.state_starting": "启动中（冷加载可能要几分钟）",
    "eng.state_running": "运行中", "eng.state_exited": "异常退出",
    "eng.pid": "PID", "eng.log": "日志", "eng.external_tag": "外部进程（由其它启动器拉起，此处不能停止）",
    "eng.nocontrol": "当前平台（Linux）不支持网页启停引擎：下方配置保存后由下次启动（start_hgn.sh / start_gguf.sh）生效。",
    "eng.confirm_stop": "停止引擎会中断正在进行的生成。确定停止？",
    "eng.e_start": "启动失败：{m}", "eng.e_stop": "停止失败：{m}",
    "cfg.title": "服务配置（service.conf）",
    "cfg.hint": "保存写入 service.conf（原内容备份为 .bak），下次启动引擎时生效；运行中的引擎与 API 端口不受影响。环境变量覆盖的键已置灰。",
    "cfg.grp_weights": "权重文件", "cfg.grp_ctx": "推理设置", "cfg.grp_net": "端口与监听",
    "cfg.aff_off": "不限制（默认）", "cfg.aff_ccd0": "钉到 CCD 0", "cfg.aff_ccd1": "钉到 CCD 1",
    "cfg.cvec_project": "project（投影消融，默认）", "cfg.cvec_add": "add（加法引导）",
    "cfg.weights_ver": "权重版本",
    "cfg.ver_v1": "V1（单文件，n-gram 内嵌主权重）",
    "cfg.ver_v2": "V2（主权重 + 独立 n-gram 文件）",
    "cfg.ver_gguf": "GGUF",
    "cfg.save": "保存配置", "cfg.reload": "重新读取",
    "cfg.s_dirty": "有未保存的修改", "cfg.s_loaded": "已读取",
    "cfg.s_saved": "已保存，下次启动引擎时生效",
    "cfg.s_saved_env": "已保存，但这些键被环境变量覆盖，需清除环境变量才生效：{k}",
    "cfg.e_read": "读取失败：{m}", "cfg.e_save": "保存失败：{m}",
    "cfg.env_badge": "env 覆盖", "cfg.confirm_reload": "丢弃未保存的修改？",
    "cfg.pick_ph": "手动输入，或点浏览选择（项目根目录）",
    "cfg.browse": "浏览", "cfg.pick_empty": "此目录下没有可选条目",
    "cfg.pick_here": "选择此目录", "cfg.up": "上一级",
    "cfg.dir_tag": "目录", "cfg.e_files": "文件列表加载失败：{m}",
    "wt.overview": "模型体量", "wt.accels": "加速开关", "wt.dtypes": "精度分布", "wt.groups": "各模块张量精度",
    "wt.model": "模型", "wt.format": "权重格式", "wt.arch": "结构规模",
    "wt.total_vram": "常驻权重体积", "wt.avg_bpw": "平均位宽", "wt.active_read": "每 Token 活跃读取",
    "wt.off_vram": "盘上权重 (PLE)", "wt.heaviness_note": "解码速度受显存带宽限制：每 Token 活跃读取量越大，权重越“重”，生成速度越慢。",
    "wt.experts_mix_prefix": "路由专家：", "wt.dtype_note": "按常驻显存权重字节占比排序（不含盘上 PLE 表）。",
    "wt.th_group": "模块", "wt.th_dtypes": "主精度", "wt.th_size": "体积",
    "wt.th_bpw": "均位宽", "wt.th_params": "参数量", "wt.th_tensors": "张量数",
    "wt.other_dtypes": "其他", "wt.hover_hint": "悬浮在各项上可查看详细参数、张量数、加速细节与完整精度分布。",
    "wt.grp_experts": "路由专家 (MoE)", "wt.grp_attention": "注意力 (GDN / QSA)",
    "wt.grp_shared_experts": "共享专家", "wt.grp_hc": "超连接 (HC)",
    "wt.grp_lm_head": "输出头 (LM Head)", "wt.grp_embed": "词嵌入 (Embedding)",
    "wt.grp_router_norm": "路由与归一化", "wt.grp_draft": "投机草稿头 (MTP / DFlash2)",
    "wt.grp_ple": "PLE n-gram 表（盘上）",
    "wt.ac_hc_q4": "HC 权重 Q4 加速", "wt.ac_hc_fuse": "HC 融合核",
    "wt.ac_dense_q6": "Dense Q6 重压缩", "wt.ac_moe_i4r": "i4r 专家快路径",
    "wt.ac_moe_a4": "Prefill 4-bit 激活 (W4A4)", "wt.ac_router_q8": "Router Q8 量化镜像",
    "wt.ac_mtp": "MTP 投机解码", "wt.ac_dflash2": "DFlash2 块级投机",
    "wt.ac_kv_cache": "KV 缓存", "wt.ac_ple_uring": "PLE 异步聚集读",
    "wt.ac_gdn_bf16": "GDN BF16 状态", "wt.ac_cvec": "控制向量 (CVEC)",
    "wt.ac_on": "已激活", "wt.ac_off": "未激活",
    "wt.offline": "引擎未连接或不支持权重查询（/weights 不可用）",
  },
  en: {
    "app.title": "Qwenox console",
    "hint.theme": "toggle light/dark theme",
    "hint.style": "Switch UI style",
    "style.cassette": "Cassette", "style.punch": "Punch card", "style.constructivist": "Constructivist",
    "style.aero": "Frutiger Aero", "style.faded": "Faded packaging", "style.wordart": "Millennium WordArt",
    "nav.overview": "Overview", "nav.weights": "Weights", "nav.usage": "Usage", "nav.requests": "Requests", "nav.logs": "Logs",
    "common.loading": "Loading…",
    "common.refresh": "Refresh", "common.all": "All", "common.read_failed": "read failed",
    "common.close": "Close",
    "common.requests": "Requests",
    "stamp.updated": "Updated", "stamp.failed": "request failed",
    "ov.status": "Service status", "ov.perf": "Live performance", "ov.model": "Model config",
    "ov.mem": "VRAM & memory", "ov.power": "Power", "ov.kv": "KV pool",
    "perf.state": "Stage", "perf.decode": "Decode", "perf.prefill": "Prefill",
    "perf.accept": "Draft accept", "perf.pp_prog": "Prefill",
    "perf.offline": "offline", "perf.idle": "idle",
    "perf.decoding": "decoding", "perf.decoding_n": "decoding ({n} slots)",
    "perf.prefilling": "prefilling", "perf.prefilling_n": "prefilling ({n} slots)",
    "perf.mixed": "prefill {pp} · decode {tg}",
    "perf.avg_single": "avg {v}", "perf.avg_slot": "{v}/slot",
    "perf.pp_eff_n": "{n} slots eff.",
    "power.socket": "Package", "power.gfx": "GPU", "power.cpu": "CPU",
    "power.na": "power reading unavailable",
    "ov.temp": "Temperature",
    "temp.gpu": "GPU core", "temp.hotspot": "GPU hotspot", "temp.cpu": "CPU", "temp.soc": "SoC",
    "temp.na": "temperature reading unavailable",
    "temp.note": "Scale 0–100 °C; ≥80 °C warm, ≥90 °C hot",
    "temp.warm": "warm", "temp.hot": "hot",
    "health.status": "Status", "health.busy_field": "Busy",
    "health.busy_yes": "generating", "health.busy_no": "idle",
    "health.inflight": "In flight", "health.model": "Model",
    "health.context": "Context", "health.slots": "Slots",
    "health.slots_shared": " (shared pool ",
    "health.rope_off": "off", "health.tool": "Tool calls",
    "health.tool_on": "parsing enabled", "health.tool_off": "passthrough",
    "health.vision": "Vision input", "health.vision_on": "accepted", "health.vision_off": "rejected",
    "health.chat_template": "Chat template",
    "log.cat": "Category", "log.level": "Level", "log.source": "Source", "log.endpoint": "Endpoint", "log.detail": "Detail",
    "log.time": "Time", "log.clear_logs": "Clear logs", "log.confirm_clear": "Clear all event logs (including the on-disk log file)?",
    "log.empty": "No event logs yet",
    "log.meta_file": "Log file: {p} ({n} entries)",
    "log.meta_mem": "In-memory only ({n} entries)",
    "log.note": "Structured server-side errors and alerts (e.g. model chat-template failures, which are not engine errors). Persisted as JSONL across restarts.",
    "log.cat_chat_template": "Chat template",
    "log.src_gguf": "GGUF embedded", "log.src_internal_hgn": "HGN built-in", "log.src_custom": "Custom template",
    "log.hint_chat_template": "Raised by the model's chat template, not an inference engine error.",
    "log.alert_tpl": "{n} chat-template error(s) detected (not an engine error; source: {src})",
    "log.alert_generic": "{n} server error log(s) detected",
    "log.alert_btn": "View logs",
    "log.cleared": "Logs cleared", "log.clear_failed": "Clear failed: {m}",
    "led.pwr_tip": "Power: console page loaded",
    "led.link_tip": "Connection to the API: off = page lost contact with the API",
    "led.warn_tip": "Warning: green = all clear; red = API unreachable or engine exited unexpectedly",
    "led.eng": "Engine",
    "led.eng_tip_idle": "Engine ready (idle)",
    "led.eng_tip_busy": "Engine generating",
    "led.eng_tip_starting": "Engine starting…",
    "led.eng_tip_stopped": "Engine not started (start it from the Engine page or tray menu)",
    "led.eng_tip_exited": "Engine exited unexpectedly (see engine log)",
    "led.eng_tip_down": "Lost connection to the API",
    "led.eng_external": " (external)",
    "mem.vram": "VRAM", "mem.resident": "Engine resident",
    "mem.vram_peak": "Engine VRAM peak", "mem.rss": "RSS (host)",
    "mem.pinned": "Pinned memory", "mem.accessible": "Accessible committed",
    "mem.offline": "engine offline (/memory unavailable)",
    "kv.pool": "Pool usage", "kv.active": "Active", "kv.idle_cache": "Idle slots",
    "kv.rckpt_only": "Ckpt-only", "kv.free": "Free",
    "kv.type": "KV type", "kv.shared": "Shared / COW", "kv.reserved": "Admitted resv.",
    "kv.rckpt": "RAM checkpoints", "kv.rckpt_off": "disabled",
    "kv.rckpt_pinned": "{p} pinned pages", "kv.pages": "{n} pages",
    "kv.cow": "{n} COW", "kv.unpaged": "unpaged mode (single slot)",
    "kv.offline": "engine offline (/kv unavailable)", "kv.unsupported": "engine does not support KV pool monitoring",
    "kv.th_slot": "Slot", "kv.th_state": "Stage", "kv.th_ctx": "Context",
    "kv.th_mapped": "Pool mapped", "kv.th_share": "Shared / Excl.", "kv.th_req": "Req / Resv.",
    "kv.st_prefill": "prefill", "kv.st_decode": "decode", "kv.st_busy": "busy",
    "kv.st_cached": "cached", "kv.st_empty": "empty",
    "kv.resv_tag": "resv {n}p",
    "ovr.on": "on", "ovr.off": "off",
    "usage.range": "Range", "usage.d7": "7 days", "usage.d14": "14 days",
    "usage.d30": "30 days",
    "usage.cached": "Cache hit",
    "usage.prompt_tokens": "prompt tokens", "usage.output_tokens": "output tokens",
    "usage.total_tokens": "total tokens",
    "usage.empty": "no requests in range",
    "usage.note": "Full-history hourly aggregates via /reqstat/usage (in-process cache; ended hours are scanned once), grouped into local days.",
    "req.from": "From", "req.to": "To", "req.size": "Per page", "req.clear": "Clear filters",
    "req.time": "Time", "req.input": "Input", "req.prefill_cache": "prefill / cache",
    "req.cache": "Cache", "req.uncached": "Uncached", "req.accept": "Acceptance MTP / ngram",
    "req.conc": "Conc.",
    "req.conc_title": "In-flight requests (self included) at generation start→peak→end; old records have no such field",
    "req.avg": "avg",
    "req.accept_all": "all", "req.accept_rounds": "rounds",
    "req.prev_page": "Prev", "req.next_page": "Next",
    "req.note_server": "Server-side paging (/reqstat/page) over the full history; date and finish/drafter filters are client-side (newest 1000 records only).",
    "req.note_filtered": "Filters active: the backend has no conditional search, so filtering covers only the newest 1000 records from /reqstat/tail.",
    "nav.sample": "Sampling", "nav.engine": "Engine",
    "nav.viz_live": "Live view", "nav.viz_model": "Model",
    "hint.viz_live": "Which experts each token routes to, live (needs VIZ=1 in service.conf)",
    "hint.viz_model": "3D view of the model structure",
    "ovr.title": "Sampling / thinking parameters (server overrides)",
    "ovr.hint": "Follow client: no interference. Default: used only when the client omitted the field. " +
      "Force: replaces whatever the client sent (for max_tokens it is a cap: larger values clamp to it). " +
      "Applies to /v1/chat/completions, /v1/responses and /v1/completions; thinking fields have no " +
      "effect on completions. A repeat field sent by the client or injected by an override enables " +
      "llama.cpp's shared window; with neither repeat field, legacy presence/frequency semantics stay unchanged. " +
      "Rewritten fields are reported in the X-Qwenox-Overrides response header. " +
      "Saving takes effect immediately and is persisted server-side, surviving restarts.",
    "ovr.th_param": "Parameter", "ovr.th_mode": "Mode", "ovr.th_value": "Value", "ovr.th_note": "Note",
    "ovr.mode_client": "Follow client", "ovr.mode_default": "Default", "ovr.mode_force": "Force",
    "ovr.bool_on": "on (true)", "ovr.bool_off": "off (false)",
    "ovr.save": "Save & apply", "ovr.reload": "Reload from server", "ovr.clear": "All follow client",
    "ovr.key_ph": "Admin key (QWENOX_API_ADMIN_KEY)",
    "ovr.s_dirty": "unsaved changes", "ovr.s_loaded": "loaded", "ovr.s_saved": "saved & applied",
    "ovr.s_applied": "applied, but not written to file",
    "ovr.e_read": "read failed: {m}", "ovr.e_save": "save failed: {m}",
    "ovr.e_persist": "persist failed: {m} (lost on restart)", "ovr.e_http": "HTTP {s}",
    "ovr.confirm_reload": "Discard unsaved changes?",
    "ovr.confirm_clear": "Clear the override table so every field follows the client?",
    "ovr.meta_persist": "persist file: {p}", "ovr.meta_memory": "memory only (not persisted)",
    "ovr.e_need": "{k} needs a value", "ovr.e_num": "{k} is not a valid number",
    "ovr.e_int": "{k} must be an integer", "ovr.e_range": "{k} out of range {lo} ~ {hi}",
    "ovr.e_positive": "{k} must be greater than 0",
    "ovr.e_effort_unsupported": "thinking effort \"{v}\" is not supported by the current template (allowed: {opts})",
    "ovr.e_effort_conflict": "35B template rejects conflicting thinking toggle and effort (off toggle only allows effort=off or follow client; on toggle cannot use effort=off)",
    "ovr.effort_off": "off (no thinking)", "ovr.effort_high_def": "high (default)",
    "ovr.effort_unsupported_opt": "{v} (unsupported)",
    "ovr.f_thinking": "thinking toggle", "ovr.f_effort": "thinking effort",
    "ovr.f_preserve": "preserve history",
    "ovr.n_thinking": "off = template disables thinking, no reasoning_content; on when client omits",
    "ovr.n_thinking_35b": "35B template: off = disable thinking (same as effort=off), on = enable thinking (default high); omitted defers to effort, must not conflict",
    "ovr.n_effort": "low / medium / xhigh (client high→xhigh, minimal→low); only when thinking is on",
    "ovr.n_effort_35b": "35B template: off / low / high / xhigh (default high, no medium; off disables thinking, must not conflict with thinking toggle)",
    "ovr.n_effort_gguf": "off / low / medium / high / xhigh (passed through to the active GGUF chat template)",
    "ovr.n_preserve": "whether past assistant reasoning goes back into the prompt; kept when omitted",
    "ovr.n_preserve_35b": "35B template: whether past assistant reasoning stays in prompt; off = keep only after the last user turn (kept by default)",
    "ovr.n_temperature": "0 = greedy; default 1.0 (llama.cpp default 0.8), applied after top_k → top_p → min_p. Forcing 0 strips logprobs",
    "ovr.n_top_p": "default 0.95; 1.0 = disabled, 0 = keep top-1 candidate (llama.cpp semantics, before temperature)",
    "ovr.n_top_k": "default 20 (llama.cpp default 40); 0 = unlimited (full vocab)",
    "ovr.n_min_p": "default 0 (llama.cpp default 0.05); 0 = disabled (before temperature)",
    "ovr.n_seed": "-1 = random per request (default); 0..2147483647 = fixed seed, reproducible for identical requests; forcing -1 strips a client-sent seed",
    "ovr.n_presence": "-2 ~ 2; default 0 (disabled); shares the repeat_last_n window with repeat_penalty / frequency_penalty",
    "ovr.n_frequency": "-2 ~ 2; default 0 (disabled); shares the repeat_last_n window with repeat_penalty / presence_penalty",
    "ovr.n_repeat_last_n": "64 by default; 0 disables all penalties, -1 uses this request's full history; shared prompt + accepted-token window",
    "ovr.n_repeat_penalty": "1.0 by default, must be > 0 (also accepts repetition_penalty); shares the repeat_last_n window with presence/frequency penalties",
    "ovr.n_max_tokens": "default = used when the client gives no output cap; " +
      "force = cap, larger client values clamp to it",
    "ovr.preset_label": "Preset",
    "ovr.preset_save": "Save as preset…", "ovr.preset_del": "Delete preset",
    "ovr.preset_name_ph": "Preset name (saves the current edits):",
    "ovr.preset_confirm_overwrite": "Preset \"{n}\" exists. Overwrite it?",
    "ovr.preset_confirm_del": "Delete preset \"{n}\"? The live override table is not affected.",
    "ovr.preset_applied": "preset applied: {n}", "ovr.preset_saved": "preset saved: {n}",
    "ovr.preset_deleted": "preset deleted: {n}",
    "ovr.preset_default_name": "Default",
    "ovr.preset_preview": "previewing preset: {n} (not live — click \"Apply\")",
    "ovr.help_sum": "How modes work", "ovr.preset_manual": "Manual",
    "ovr.save_apply": "Apply \u201c{n}\u201d", "ovr.st_live": "● live", "ovr.st_preview": "preview · not live",
    "eng.status": "Engine status", "eng.start": "Start engine", "eng.stop": "Stop engine",
    "eng.state_stopped": "stopped", "eng.state_starting": "starting (a cold load can take minutes)",
    "eng.state_running": "running", "eng.state_exited": "exited unexpectedly",
    "eng.pid": "PID", "eng.log": "Log",
    "eng.external_tag": "external process (started by another launcher; cannot be stopped here)",
    "eng.nocontrol": "Engine start/stop from the web console is not supported on this platform " +
      "(Linux): saved config takes effect on the next start via start_hgn.sh / start_gguf.sh.",
    "eng.confirm_stop": "Stopping the engine interrupts any ongoing generation. Stop now?",
    "eng.e_start": "start failed: {m}", "eng.e_stop": "stop failed: {m}",
    "cfg.title": "Service configuration (service.conf)",
    "cfg.hint": "Saving writes service.conf (previous content backed up to .bak) and takes effect " +
      "on the next engine start; the running engine and API port are unaffected. " +
      "Keys overridden by environment variables are disabled.",
    "cfg.grp_weights": "Weight files", "cfg.grp_ctx": "Inference", "cfg.grp_net": "Ports & listen",
    "cfg.aff_off": "Unrestricted (default)", "cfg.aff_ccd0": "Pin to CCD 0", "cfg.aff_ccd1": "Pin to CCD 1",
    "cfg.cvec_project": "project (ablation, default)", "cfg.cvec_add": "add (steering)",
    "cfg.weights_ver": "Weights version",
    "cfg.ver_v1": "V1 (single file, n-gram embedded)",
    "cfg.ver_v2": "V2 (main weights + separate n-gram)",
    "cfg.ver_gguf": "GGUF",
    "cfg.save": "Save config", "cfg.reload": "Reload",
    "cfg.s_dirty": "unsaved changes", "cfg.s_loaded": "loaded",
    "cfg.s_saved": "saved; takes effect on the next engine start",
    "cfg.s_saved_env": "saved, but these keys are overridden by environment variables: {k}",
    "cfg.e_read": "read failed: {m}", "cfg.e_save": "save failed: {m}",
    "cfg.env_badge": "env override", "cfg.confirm_reload": "Discard unsaved changes?",
    "cfg.pick_ph": "type manually, or browse (project root)",
    "cfg.browse": "Browse", "cfg.pick_empty": "no selectable entries in this folder",
    "cfg.pick_here": "Select this folder", "cfg.up": "up one level",
    "cfg.dir_tag": "dir", "cfg.e_files": "file list load failed: {m}",
    "wt.overview": "Model footprint", "wt.accels": "Accelerations", "wt.dtypes": "Precision breakdown", "wt.groups": "Tensor precision by module",
    "wt.model": "Model", "wt.format": "Format", "wt.arch": "Architecture",
    "wt.total_vram": "Resident weights", "wt.avg_bpw": "Avg bits/weight", "wt.active_read": "Active read / token",
    "wt.off_vram": "Off-VRAM (PLE)", "wt.heaviness_note": "Decode is memory-bandwidth bound: larger active read per token means heavier weights and slower decode.",
    "wt.experts_mix_prefix": "Routed experts: ", "wt.dtype_note": "Share of resident VRAM weight bytes (excludes off-VRAM PLE table).",
    "wt.th_group": "Module", "wt.th_dtypes": "Primary quant", "wt.th_size": "Size",
    "wt.th_bpw": "Avg bpw", "wt.th_params": "Params", "wt.th_tensors": "Tensors",
    "wt.other_dtypes": "Other", "wt.hover_hint": "Hover any item to view detailed parameters, tensor counts, acceleration details, and full precision breakdown.",
    "wt.grp_experts": "Routed experts (MoE)", "wt.grp_attention": "Attention (GDN / QSA)",
    "wt.grp_shared_experts": "Shared experts", "wt.grp_hc": "Hyper-Connection (HC)",
    "wt.grp_lm_head": "LM Head", "wt.grp_embed": "Embedding",
    "wt.grp_router_norm": "Router & norms", "wt.grp_draft": "Draft head (MTP / DFlash2)",
    "wt.grp_ple": "PLE n-gram table (disk)",
    "wt.ac_hc_q4": "HC Q4 weight accel", "wt.ac_hc_fuse": "HC fused kernels",
    "wt.ac_dense_q6": "Dense Q6 requant", "wt.ac_moe_i4r": "i4r expert fast path",
    "wt.ac_moe_a4": "Prefill 4-bit act (W4A4)", "wt.ac_router_q8": "Router Q8 mirror",
    "wt.ac_mtp": "MTP speculative draft", "wt.ac_dflash2": "DFlash2 block draft",
    "wt.ac_kv_cache": "KV cache", "wt.ac_ple_uring": "PLE async gather",
    "wt.ac_gdn_bf16": "GDN BF16 state", "wt.ac_cvec": "Control vector (CVEC)",
    "wt.ac_on": "Active", "wt.ac_off": "Off",
    "wt.offline": "Engine offline or does not support /weights",
  },
};

let LANG = null;
try { LANG = localStorage.getItem("qwenox-lang"); } catch (e) { /* 隐私模式 */ }
if (LANG !== "zh" && LANG !== "en")
  LANG = (navigator.language || "zh").toLowerCase().startsWith("zh") ? "zh" : "en";

function t(key, vars) {
  const v = I18N[LANG][key];
  let s = v !== undefined ? v : (I18N.zh[key] || key);
  if (vars) {
    for (const [k, val] of Object.entries(vars))
      s = s.replaceAll("{" + k + "}", String(val));
  }
  return s;
}

function applyLang() {
  document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
  for (const el of document.querySelectorAll("[data-i18n]"))
    el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-title]"))
    el.title = t(el.dataset.i18nTitle);
  for (const el of document.querySelectorAll("[data-i18n-placeholder]"))
    el.placeholder = t(el.dataset.i18nPlaceholder);
  const btn = document.getElementById("lang-btn");
  btn.querySelector(".hw-switch-label").textContent = LANG === "zh" ? "中文" : "EN";
  btn.classList.toggle("on", LANG === "zh");
  btn.title = LANG === "zh" ? "Switch to English" : "切换到中文";
}

document.getElementById("lang-btn").addEventListener("click", () => {
  LANG = LANG === "zh" ? "en" : "zh";
  try { localStorage.setItem("qwenox-lang", LANG); } catch (e) { /* 同上 */ }
  applyLang();
  // 动态文案（徽章/表格外新增文本/时间戳）随当前页面重渲染，不重新发请求
  if (currentPage === "overview") { refreshHealth(); refreshMemory(); refreshPower(); renderPerf(lastPerf); renderKv(lastKv); }
  else if (currentPage === "weights") { if (weightsCache) renderWeights(weightsCache); }
  else if (currentPage === "usage") { if (usageCache.buckets.length) renderUsage(); }
  else if (currentPage === "requests") renderRequests();
  else if (currentPage === "logs") renderLogs();
  else if (currentPage === "sample") syncSampleLang();
  else if (currentPage === "engine") renderEngineAll();
});

// ---------------- 主题 ----------------

function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  const btn = document.getElementById("theme-btn");
  btn.querySelector(".hw-switch-label").textContent = t === "dark" ? "☾" : "☀";
  btn.classList.toggle("on", t === "dark");
  try { localStorage.setItem("qwenox-theme", t); } catch (e) { /* 隐私模式 */ }
}
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("qwenox-theme"); } catch (e) { /* 同上 */ }
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(saved || (prefersDark ? "dark" : "light"));
}
document.getElementById("theme-btn").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  applyTheme(cur === "dark" ? "light" : "dark");
  if (currentPage === "usage") drawUsageChart();  // 图表颜色跟随主题
});

// ---------------- 界面风格 ----------------
// 每种风格一份 skin-<名>.css，规则全部挂在 <html data-style="<名>"> 下，页面预加载全部皮肤，
// 切换只改属性。#style-sel 下拉直接选风格，无需轮换。
// 新增风格：STYLES 加一项；index.html 加 link、下拉 option 与首帧脚本白名单。
const STYLES = ["cassette", "punch", "constructivist", "aero", "faded", "wordart"];
// 显示累计请求数的风格（打孔机读卡计数器 / 构成主义海报大数字 / 褪色包装小票流水号 / 千禧艺术字访客计数器）
const COUNT_STYLES = ["punch", "constructivist", "faded", "wordart"];

function applyStyle(s) {
  if (!STYLES.includes(s)) s = STYLES[0];
  document.documentElement.dataset.style = s;
  document.getElementById("style-sel").value = s;
  try { localStorage.setItem("qwenox-style", s); } catch (e) { /* 隐私模式 */ }
  if (COUNT_STYLES.includes(s)) readerCountRefresh();
}
function initStyle() {
  let saved = null;
  try { saved = localStorage.getItem("qwenox-style"); } catch (e) { /* 同上 */ }
  applyStyle(saved || document.documentElement.dataset.style);
}
document.getElementById("style-sel").addEventListener("change", (e) => {
  applyStyle(e.target.value);
  if (currentPage === "usage") drawUsageChart();  // 图表颜色/字体跟随皮肤
});

// 打孔机风格的装饰件（其它风格下 .deco-punch 隐藏，启动时一次性生成，开销可忽略）
function buildPunchDeco() {
  // 寄存器灯板：32 盏灯各自的闪烁周期/相位（固定种子，每次加载一样）；.p = 空闲时常亮的图案
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const lamps = document.getElementById("lamps");
  for (let i = 0; i < 32; i++) {
    const l = document.createElement("i");
    l.style.setProperty("--d", (0.35 + rnd() * 1.1).toFixed(2) + "s");
    l.style.setProperty("--o", (-rnd()).toFixed(2) + "s");
    if (rnd() < 0.38) l.className = "p";
    lamps.appendChild(l);
  }

  // 卡片右端 73–80 列序号区：data-seq 的 8 个字符按 Hollerith 编码打孔（行序 12、11、0–9）
  const holes = (ch) => {
    const A = "ABCDEFGHI", J = "JKLMNOPQR", S = "STUVWXYZ";
    if (/[0-9]/.test(ch)) return [ch];
    if (A.includes(ch)) return ["12", String(A.indexOf(ch) + 1)];
    if (J.includes(ch)) return ["11", String(J.indexOf(ch) + 1)];
    if (S.includes(ch)) return ["0", String(S.indexOf(ch) + 2)];
    return [];
  };
  const ROWS = ["12", "11", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
  for (const card of document.querySelectorAll(".card[data-seq]")) {
    const seq = card.dataset.seq.toUpperCase().padEnd(8).slice(0, 8);
    const g = document.createElement("div");
    g.className = "seq deco-punch";
    g.setAttribute("aria-hidden", "true");
    for (const ch of seq) {
      const c = document.createElement("span"); c.className = "ip"; c.textContent = ch; g.appendChild(c);
    }
    for (const r of ROWS) {
      for (const ch of seq) {
        const c = document.createElement("span");
        c.textContent = /^\d$/.test(r) ? r : "";
        if (holes(ch).includes(r)) c.className = "h";
        g.appendChild(c);
      }
    }
    const cols = document.createElement("span");
    cols.className = "seq-cols";
    cols.innerHTML = "<span>73</span><span>80</span>";
    g.appendChild(cols);
    card.appendChild(g);
  }

  // 铭牌纸带：8 通道 ASCII 打出文字，中间一排小送带孔
  const svg = document.getElementById("plate-tape");
  const text = " QWENOX  GFX1151 ", pitch = 7, W = text.length * pitch + 6, H = 26;
  let body = `<rect x="0" y="0" width="${W}" height="${H}" rx="1" fill="#e9dfb6"/>`;
  [...text].forEach((ch, i) => {
    const x = 3 + i * pitch + pitch / 2, code = ch.charCodeAt(0);
    body += `<circle cx="${x}" cy="13" r="1" fill="#3c3a35"/>`;
    for (let b = 0; b < 8; b++) {
      if (!(code & (1 << b))) continue;
      const y = b < 3 ? 3.5 + b * 2.6 : 15.9 + (b - 3) * 2.2;
      body += `<circle cx="${x}" cy="${y.toFixed(1)}" r="1.1" fill="#3c3a35"/>`;
    }
  });
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", String(W * 1.6));
  svg.innerHTML = body;
}

// 褪色包装的装饰件：盒面插画 + 一维码（其它风格下 .deco-faded 隐藏，启动时一次性生成）
const EAN_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"];
const EAN_G = ["0100111", "0110011", "0011011", "0100001", "0011101", "0111001", "0000101", "0010001", "0001001", "0010111"];
const EAN_R = ["1110010", "1100110", "1101100", "1000010", "1011100", "1001110", "1010000", "1000100", "1001000", "1110100"];
const EAN_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"];

function ean13Svg(code) {
  const d = [...code].map(Number), parity = EAN_PARITY[d[0]];
  let bits = "101";
  for (let i = 1; i <= 6; i++) bits += (parity[i - 1] === "L" ? EAN_L : EAN_G)[d[i]];
  bits += "01010";
  for (let i = 7; i <= 12; i++) bits += EAN_R[d[i]];
  bits += "101";
  let body = "";
  for (let i = 0; i < bits.length; i++) {
    if (bits[i] !== "1") continue;
    // 起始/中间/终止护线比数据条长
    const guard = i < 3 || (i >= 45 && i < 50) || i >= 92;
    body += `<rect x="${i * 2}" width="2" height="${guard ? 50 : 44}" fill="currentColor"/>`;
  }
  return `<svg viewBox="0 0 ${bits.length * 2} 50" preserveAspectRatio="none" shape-rendering="crispEdges">${body}</svg>`;
}

// 盒面插画：右上消失点放出的光束、顺着光线的数据碎片与玻璃板、Neo-Y2K 弧形光带、轨道环、HUD 细节。
// 固定种子；褪色层与价签下的原色层画同一张，颜色只由 skin-faded.css 的 --fa-* 决定。
// 渐变/蒙版 id 带前缀，两份 SVG 才不会互相引用到对方的定义。
function fadedArtSvg(px) {
  let seed = 1151;
  const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const R = (a, b) => a + (b - a) * rnd();
  const W = 1600, H = 1000, vx = 1270, vy = 160;
  const at = (deg, len) => [vx + Math.cos(deg * Math.PI / 180) * len, vy + Math.sin(deg * Math.PI / 180) * len];
  const f = (n) => n.toFixed(1);
  let rays = "";
  for (let i = 0; i < 18; i++) {  // 宽光束，扇形向左下散开
    const a = R(96, 214), w = R(1.2, 5.5), [x1, y1] = at(a, 2600), [x2, y2] = at(a + w, 2600);
    rays += `<polygon class="fa-sh" opacity="${f(R(.05, .2))}" points="${vx},${vy} ${f(x1)},${f(y1)} ${f(x2)},${f(y2)}"/>`;
  }
  for (let i = 0; i < 95; i++) {  // 细光线，部分断成数据段
    const a = R(92, 222), d0 = R(20, 700), [x1, y1] = at(a, d0), [x2, y2] = at(a, d0 + R(180, 1500));
    const dash = rnd() < .35 ? ` stroke-dasharray="${f(R(20, 90))} ${f(R(6, 20))} ${f(R(3, 10))} ${f(R(6, 20))}"` : "";
    rays += `<line class="fa-ray" x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}" stroke-width="${f(R(.5, 2.4))}" opacity="${f(R(.18, .8))}"${dash}/>`;
  }
  for (let i = 0; i < 80; i++) {  // 碎片
    const a = R(95, 218), [x, y] = at(a, R(160, 1550));
    rays += `<rect class="fa-shard" x="${f(x)}" y="${f(y)}" width="${f(R(5, 64))}" height="${f(R(2, 9))}" opacity="${f(R(.2, .75))}" transform="rotate(${f(a)} ${f(x)} ${f(y)})"/>`;
  }
  for (let i = 0; i < 12; i++) {  // 玻璃板
    const a = R(110, 205), [x, y] = at(a, R(300, 1300)), s = R(60, 230), k = R(.2, .7);
    rays += `<polygon class="fa-pane" opacity="${f(R(.12, .3))}" points="${f(x)},${f(y)} ${f(x + s)},${f(y - s * k)} ${f(x + s * 1.1)},${f(y + s * .5)} ${f(x + s * .1)},${f(y + s * (1 - k) * .9)}" transform="rotate(${f(a - 180)} ${f(x)} ${f(y)})"/>`;
  }
  let fg = "";
  for (const d of [  // 光带：宽的半透明外层 + 中层 + 亮芯
    "M -120 830 C 300 600, 720 990, 1080 430 S 1480 90, 1720 250",
    "M 180 1120 C 380 720, 900 720, 1010 390 S 1150 120, 1290 150",
    "M -80 420 C 380 280, 820 620, 1270 160",
    "M 560 1120 C 820 820, 1380 930, 1720 520",
  ]) {
    fg += `<path class="fa-rib" d="${d}" stroke-width="78" opacity=".1"/><path class="fa-rib" d="${d}" stroke-width="20" opacity=".2"/><path class="fa-core" d="${d}" stroke-width="2.2" opacity=".75"/>`;
  }
  fg += `<ellipse class="fa-ring" cx="${vx}" cy="${vy}" rx="430" ry="118" transform="rotate(-17 ${vx} ${vy})" stroke-width="1.3" opacity=".55"/>`;
  fg += `<ellipse class="fa-ring" cx="${vx}" cy="${vy}" rx="720" ry="205" transform="rotate(-23 ${vx} ${vy})" stroke-width="1" opacity=".35" stroke-dasharray="2 7"/>`;
  for (let r = 0; r < 6; r++) for (let c = 0; c < 14; c++) fg += `<circle class="fa-hud" cx="${1370 + c * 13}" cy="${640 + r * 13}" r="1.7" opacity="${f(R(.3, .8))}"/>`;
  for (let i = 0; i < 7; i++) fg += `<rect class="${rnd() < .5 ? "fa-hud" : "fa-hud-l"}" x="${1080 + i * 14}" y="642" width="9" height="9" opacity=".75"/>`;
  fg += `<g class="fa-hud-l" opacity=".7"><circle cx="1470" cy="420" r="15"/><line x1="1440" y1="420" x2="1500" y2="420"/><line x1="1470" y1="390" x2="1470" y2="450"/></g>`;
  fg += `<path class="fa-hud-l" opacity=".6" d="M1062 586 v-22 h22 M1540 564 h22 v22 M1562 738 v22 h-22 M1084 760 h-22 v-22"/>`;
  fg += `<text class="fa-hud-t" x="1080" y="620" opacity=".75">NEURAL INFERENCE / LOCAL 1151</text>`;
  fg += `<text class="fa-hud-t" x="1080" y="700" opacity=".55" style="font-size:12px">MIXTURE OF EXPERTS / 262K CONTEXT</text>`;
  return `<svg class="fade-art" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid slice">
    <defs>
      <linearGradient id="${px}bg" x1="0" y1="1" x2="1" y2="0"><stop offset="0" class="fa-st-deep"/><stop offset=".6" class="fa-st-mid"/><stop offset="1" class="fa-st-mid2"/></linearGradient>
      <radialGradient id="${px}glow" gradientUnits="userSpaceOnUse" cx="${vx}" cy="${vy}" r="900"><stop offset="0" class="fa-st-light" stop-opacity=".85"/><stop offset=".3" class="fa-st-light" stop-opacity=".22"/><stop offset="1" class="fa-st-light" stop-opacity="0"/></radialGradient>
      <radialGradient id="${px}fall" gradientUnits="userSpaceOnUse" cx="${vx}" cy="${vy}" r="1700"><stop offset="0" stop-color="#fff"/><stop offset=".65" stop-color="#666"/><stop offset="1" stop-color="#111"/></radialGradient>
      <mask id="${px}m"><rect width="${W}" height="${H}" fill="url(#${px}fall)"/></mask>
    </defs>
    <rect width="${W}" height="${H}" fill="url(#${px}bg)"/>
    <rect width="${W}" height="${H}" fill="url(#${px}glow)"/>
    <g mask="url(#${px}m)">${rays}</g>
    ${fg}
  </svg>`;
}

function buildFadedDeco() {
  for (const [sel, px] of [[".fade-print-old", "fao"], [".fade-print-orig", "far"]]) {
    const el = document.querySelector(sel);
    if (el) el.insertAdjacentHTML("afterbegin", fadedArtSvg(px));
  }
  for (const el of document.querySelectorAll(".fade-barcode[data-code]")) {
    if (/^\d{13}$/.test(el.dataset.code)) el.innerHTML = ean13Svg(el.dataset.code);
  }
}

// 读卡机计数器 / 构成主义海报数字 / 褪色包装的流水号与批号 = 累计请求数（/reqstat/page 的 total）。
// 只在这几种风格下取：一次推理结束（ENG 灯离开 busy）时刷新，平时最多 30 秒一次。
const readerCount = { at: 0, lastDot: "" };
async function readerCountRefresh() {
  if (!COUNT_STYLES.includes(document.documentElement.dataset.style)) return;
  readerCount.at = Date.now();
  try {
    const j = await getJSON("/reqstat/page?offset=0&limit=1");
    const txt = String(Math.min(j.total || 0, 999999)).padStart(6, "0");
    for (const el of document.querySelectorAll("#reader-count, #proun-count, .fade-count, #wordart-count")) el.textContent = txt;
  } catch (e) { /* 计数器只是装饰，失败保持原值 */ }
}
function readerCountTick(dotCls) {
  const finished = readerCount.lastDot === "busy" && dotCls !== "busy";
  readerCount.lastDot = dotCls;
  if (finished || Date.now() - readerCount.at > 30000) readerCountRefresh();
}

// ---------------- 工具 ----------------

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) {
    let detail = "";
    try {
      const t = await r.text();
      const m = t.match(/"message"\s*:\s*"([^"]*)"/);
      if (m) detail = ": " + m[1];
    } catch (e) { /* 忽略 */ }
    throw new Error(r.status + " " + r.statusText + detail);
  }
  return r.json();
}

const fmtInt = (n) => Number(n).toLocaleString("en-US");
function fmtBytes(b) {
  if (b == null) return "—";
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return (i === 0 ? b : b.toFixed(2)) + " " + u[i];
}
const fmtMs = (ms) => (ms >= 10000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms");
const locale = () => (LANG === "zh" ? "zh-CN" : "en-US");
const fmtTime = (ts) => new Date(ts).toLocaleString(locale(), { hour12: false });
const pad2 = (n) => String(n).padStart(2, "0");
function fmtDay(ts) {
  const d = new Date(ts);
  return d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate());
}
// 吞吐：有效 token 数 ÷ 耗时。prefill 口径为 (prompt − 缓存命中)/prefill 时间，
// 与后端 /reqstat/summary 的 prefill_tok_per_s / decode_tok_per_s 一致。
const tokPerS = (tokens, ms) => (ms > 0 ? fmtInt(Math.round((tokens * 1000) / ms)) : "—");
function compactNum(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(Math.round(n));
}
const stampNow = (el) => {
  el.textContent = t("stamp.updated") + " " +
    new Date().toLocaleTimeString(locale(), { hour12: false });
};
const stampErr = (el, e) => { el.textContent = t("stamp.failed") + " " + e.message; };

// 用 [[dt, dd], ...] 填充 <dl class="kv">
function fillKv(el, rows) {
  el.textContent = "";
  el.classList.remove("placeholder");
  for (const [dt, dd] of rows) {
    const row = document.createElement("div");
    row.className = "kv-row";
    const t = document.createElement("dt");
    t.textContent = dt;
    const d = document.createElement("dd");
    if (dd && dd.nodeType === Node.ELEMENT_NODE) d.appendChild(dd);
    else d.textContent = String(dd);
    row.append(t, d);
    el.appendChild(row);
  }
}
function pill(text, cls) {
  const s = document.createElement("span");
  s.className = "pill " + cls;
  s.textContent = text;
  return s;
}

// ---------------- reqstat 共享缓存 ----------------

const reqCache = { records: [], fetchedAt: 0, error: null };
async function loadReqstat(force) {
  const fresh = Date.now() - reqCache.fetchedAt < 30000;
  if (!force && reqCache.records.length && fresh) return;
  const j = await getJSON("/reqstat/tail?n=1000");
  reqCache.records = (j.records || []).slice().sort((a, b) => b.ts_ms - a.ts_ms);
  reqCache.fetchedAt = Date.now();
  reqCache.error = null;
}

// ---------------- 路由 ----------------

// 引擎页（启停 + service.conf 表单）：配置已统一到启动器（launcher_settings），控制台默认不显示。
// 改 true 即恢复导航按钮与路由；页面代码保留不动。
const SHOW_ENGINE_PAGE = false;
const PAGES = ["overview", "weights", "usage", "requests", "logs", "sample"].concat(SHOW_ENGINE_PAGE ? ["engine"] : []);
if (!SHOW_ENGINE_PAGE) document.querySelector('.nav-btn[data-route="engine"]')?.remove();
let currentPage = "";
const onEnter = { overview: enterOverview, weights: enterWeights, usage: enterUsage,
  requests: enterRequests, logs: enterLogs, sample: enterSample, engine: enterEngine };

function showPage(name) {
  if (!PAGES.includes(name)) name = "overview";
  currentPage = name;
  for (const sec of document.querySelectorAll(".main > .page"))
    sec.classList.toggle("hidden", sec.id !== "page-" + name);
  for (const b of document.querySelectorAll(".nav-btn"))
    b.classList.toggle("active", b.dataset.route === name);
  onEnter[name]();
}
document.getElementById("nav").addEventListener("click", (ev) => {
  const b = ev.target.closest(".nav-btn");
  if (b && b.dataset.open) window.open(b.dataset.open, "_blank", "noopener");
  else if (b) location.hash = "#/" + b.dataset.route;
});
window.addEventListener("hashchange", () => showPage(location.hash.replace(/^#\/?/, "") || "overview"));

// ---------------- 总览 ----------------

let ovTimer = null;
let perfEs = null;
let lastPerf = null;

function openPerfStream() {
  if (perfEs) { try { perfEs.close(); } catch (e) {} perfEs = null; }
  try {
    perfEs = new EventSource("/perf/stream");
    perfEs.addEventListener("perf", ev => {
      try {
        lastPerf = JSON.parse(ev.data);
        if (currentPage === "overview" && !document.hidden) renderPerf(lastPerf);
      } catch (e) {}
    });
    perfEs.onerror = () => {
      if (perfEs && perfEs.readyState === EventSource.CLOSED) {
        lastPerf = null;
        if (currentPage === "overview") renderPerf(null);
      }
    };
  } catch (e) {
    renderPerf(null);
  }
}

function closePerfStream() {
  if (perfEs) { try { perfEs.close(); } catch (e) {} perfEs = null; }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && currentPage === "overview" && lastPerf) renderPerf(lastPerf);
});

function enterOverview() {
  refreshHealth();
  refreshMemory();
  refreshPower();
  refreshKv();
  openPerfStream();
  if (ovTimer) clearInterval(ovTimer);
  let tick = 0;
  ovTimer = setInterval(() => {
    if (currentPage !== "overview" || document.hidden) return;
    refreshHealth();
    refreshPower();
    refreshKv();
    if (++tick % 5 === 0) refreshMemory();
  }, 2000);
  // 离开页面时停掉轮询与实时流
  const stop = () => {
    if (ovTimer) { clearInterval(ovTimer); ovTimer = null; }
    closePerfStream();
  };
  const obs = new MutationObserver(() => {
    if (currentPage !== "overview") { stop(); obs.disconnect(); }
  });
  obs.observe(document.getElementById("page-overview"), { attributes: true, attributeFilter: ["class"] });
}

// ---------------- 权重与加速 ----------------

let weightsCache = null;

function enterWeights() {
  refreshWeights();
}

function fmtParams(n) {
  if (n == null || n <= 0) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
  return String(n);
}

async function refreshWeights() {
  const errEl = document.getElementById("wt-err");
  const stamp = document.getElementById("wt-stamp");
  try {
    const w = await getJSON("/weights");
    weightsCache = w;
    errEl.classList.add("hidden");
    errEl.textContent = "";
    renderWeights(w);
    stampNow(stamp);
  } catch (e) {
    errEl.textContent = t("wt.offline") + " (" + e.message + ")";
    errEl.classList.remove("hidden");
    stampErr(stamp, e);
  }
}

function wtSpan(text, tip) {
  const s = document.createElement("span");
  s.textContent = text;
  if (tip) {
    s.className = "wt-has-tip wt-tip-mark";
    s.dataset.tip = tip;
  }
  return s;
}

function renderWeights(w) {
  const arch = w.arch || {};
  const sum = w.summary || {};

  // 1. 模型体量概览（简洁主值，细节放悬浮提示）
  const archShort = arch.layers
    ? (LANG === "zh"
        ? `${arch.layers} 层 · ${arch.experts} 专家 (Top-${arch.topk})`
        : `${arch.layers}L · ${arch.experts} experts (Top-${arch.topk})`)
    : "—";
  const archTip = arch.layers
    ? (LANG === "zh"
        ? `注意力层：${arch.gdn_layers} GDN + ${arch.qsa_layers} QSA\n隐藏维度 d=${arch.d} · 分支=${arch.branches} · 词表=${fmtInt(arch.vocab)}\n专家中间维：moe_mid=${arch.moe_mid} · 共享专家=${arch.shexp_mid}`
        : `Layers: ${arch.gdn_layers} GDN + ${arch.qsa_layers} QSA\nHidden d=${arch.d} · branches=${arch.branches} · vocab=${fmtInt(arch.vocab)}\nMoE mid=${arch.moe_mid} · shared=${arch.shexp_mid}`)
    : "";
  const activePill = sum.active_bytes_per_token != null
    ? pill(fmtBytes(sum.active_bytes_per_token) + " / tok",
           sum.active_bytes_per_token > 4.5e9 ? "err" : sum.active_bytes_per_token > 3.0e9 ? "busy" : "ok")
    : "—";
  if (activePill && activePill.nodeType === Node.ELEMENT_NODE) {
    activePill.classList.add("wt-has-tip");
    activePill.dataset.tip = t("wt.heaviness_note");
  }
  const ovRows = [
    [t("wt.model"), w.model_name || "—"],
    [t("wt.format"), (w.format || "—").toUpperCase()],
    [t("wt.arch"), archTip ? wtSpan(archShort, archTip) : archShort],
    [t("wt.total_vram"), wtSpan(fmtBytes(sum.total_bytes),
      sum.total_params ? (LANG === "zh" ? `常驻参数量：${fmtParams(sum.total_params)}` : `Resident params: ${fmtParams(sum.total_params)}`) : "")],
    [t("wt.avg_bpw"), sum.avg_bpw != null ? Number(sum.avg_bpw).toFixed(2) + " bpw" : "—"],
    [t("wt.active_read"), activePill],
  ];
  if (sum.off_vram_bytes > 0) {
    ovRows.push([t("wt.off_vram"), wtSpan(fmtBytes(sum.off_vram_bytes),
      LANG === "zh"
        ? `盘上 / 页缓存参数量：${fmtParams(sum.off_vram_params)}（不占显存）`
        : `Off-VRAM params: ${fmtParams(sum.off_vram_params)} (disk / page cache)`)]);
  }
  fillKv(document.getElementById("wt-overview"), ovRows);

  // 2. 加速开关（每行单行展示名称 + 激活状态，运行细节悬浮显示）
  const acBox = document.getElementById("wt-accels");
  acBox.textContent = "";
  for (const ac of (w.accelerations || [])) {
    const row = document.createElement("div");
    row.className = "wt-accel-row";
    const hasDet = Boolean(ac.detail && ac.detail !== "off");
    const nm = document.createElement("span");
    nm.className = "wt-accel-name" + (hasDet ? " wt-tip-mark" : "");
    nm.textContent = t("wt.ac_" + ac.id);
    if (hasDet) {
      row.classList.add("wt-has-tip");
      row.dataset.tip = `${t("wt.ac_" + ac.id)}\n${ac.detail}`;
    }
    row.append(nm, pill(ac.active ? t("wt.ac_on") : t("wt.ac_off"), ac.active ? "ok" : ""));
    acBox.appendChild(row);
  }

  // 3. 精度分布（只展示占比 >= 0.5% 的主精度，其余折叠为“其他”；悬浮看 bpw / 参数量 / 张量数）
  const mixEl = document.getElementById("wt-experts-mix");
  mixEl.textContent = "";
  if ((w.experts_mix || []).length) {
    for (const mx of w.experts_mix) {
      const tag = document.createElement("span");
      tag.className = "wt-tag";
      tag.textContent = t("wt.experts_mix_prefix") + mx.label + " × " + mx.layers;
      mixEl.appendChild(tag);
    }
  }
  const bars = document.getElementById("wt-dtype-bars");
  bars.textContent = "";
  const totalB = sum.total_bytes || 1;
  const major = [], minor = [];
  for (const dt of (w.dtypes || [])) {
    if ((dt.bytes / totalB) * 100 >= 0.5 && major.length < 5) major.push(dt);
    else minor.push(dt);
  }
  const addBar = (label, bytes, tip) => {
    const pct = Math.min(100, (bytes / totalB) * 100);
    const row = document.createElement("div");
    row.className = "bar-row" + (tip ? " wt-has-tip" : "");
    if (tip) row.dataset.tip = tip;
    const l = document.createElement("span");
    l.className = "bar-label" + (tip ? " wt-tip-mark" : "");
    l.textContent = label;
    const tr = document.createElement("div");
    tr.className = "bar-track";
    const fl = document.createElement("div");
    fl.className = "bar-fill";
    fl.style.width = pct.toFixed(1) + "%";
    tr.appendChild(fl);
    const v = document.createElement("span");
    v.className = "bar-value";
    v.textContent = fmtBytes(bytes) + " (" + pct.toFixed(1) + "%)";
    row.append(l, tr, v);
    bars.appendChild(row);
  };
  for (const dt of major) {
    const tip = LANG === "zh"
      ? `${dt.dtype}\n均位宽：${Number(dt.bpw).toFixed(2)} bpw\n参数量：${fmtParams(dt.params)} · 张量数：${fmtInt(dt.tensors)}\n${t("wt.dtype_note")}`
      : `${dt.dtype}\nAvg bpw: ${Number(dt.bpw).toFixed(2)}\nParams: ${fmtParams(dt.params)} · Tensors: ${fmtInt(dt.tensors)}\n${t("wt.dtype_note")}`;
    addBar(dt.dtype, dt.bytes, tip);
  }
  if (minor.length) {
    const mBytes = minor.reduce((s, x) => s + x.bytes, 0);
    const mLines = minor.map((x) => `${x.dtype}: ${fmtBytes(x.bytes)} (${Number(x.bpw).toFixed(2)} bpw, ${fmtInt(x.tensors)})`);
    addBar(`${t("wt.other_dtypes")} (${minor.length})`, mBytes, mLines.join("\n"));
  }

  // 4. 各模块张量精度明细表（精简为 4 列，主精度只列 >=5%，悬浮整行查看完整构成/参数量/张量数）
  const tbody = document.getElementById("wt-group-body");
  tbody.textContent = "";
  for (const g of (w.groups || [])) {
    const tr = document.createElement("tr");
    tr.className = "wt-has-tip";
    const dts = g.dtypes || [];
    const mainDts = dts.filter((d) => g.bytes > 0 && (d.bytes / g.bytes) * 100 >= 5);
    const shown = mainDts.length ? mainDts.slice(0, 2) : dts.slice(0, 1);
    const hiddenCount = dts.length - shown.length;

    const fullDtLines = dts.map((d) => {
      const p = g.bytes > 0 ? ((d.bytes / g.bytes) * 100).toFixed(1) : "0.0";
      return `· ${d.dtype}: ${fmtBytes(d.bytes)} (${p}%, ${fmtInt(d.tensors)})`;
    });
    const rowTip = LANG === "zh"
      ? `${t("wt.grp_" + g.key)}\n参数量：${fmtParams(g.params)} · 张量数：${fmtInt(g.tensors)}\n${fullDtLines.join("\n")}`
      : `${t("wt.grp_" + g.key)}\nParams: ${fmtParams(g.params)} · Tensors: ${fmtInt(g.tensors)}\n${fullDtLines.join("\n")}`;
    tr.dataset.tip = rowTip;

    const tdName = document.createElement("td");
    tdName.textContent = t("wt.grp_" + g.key);
    const tdDt = document.createElement("td");
    tdDt.className = "wt-dt-cell";
    const dtParts = shown.map((d) => {
      if (shown.length === 1 && hiddenCount === 0) return d.dtype;
      const p = g.bytes > 0 ? Math.round((d.bytes / g.bytes) * 100) : 0;
      return d.dtype + " " + p + "%";
    });
    tdDt.textContent = dtParts.join(", ") || "—";
    if (hiddenCount > 0) {
      const more = document.createElement("span");
      more.className = "wt-more";
      more.textContent = "+" + hiddenCount;
      tdDt.appendChild(more);
    }
    const tdSize = document.createElement("td");
    tdSize.className = "r";
    tdSize.textContent = fmtBytes(g.bytes);
    const tdBpw = document.createElement("td");
    tdBpw.className = "r";
    tdBpw.textContent = g.bpw != null ? Number(g.bpw).toFixed(2) : "—";
    tr.append(tdName, tdDt, tdSize, tdBpw);
    tbody.appendChild(tr);
  }
}

// 权重页即时悬浮提示
(function initWeightsTip() {
  const page = document.getElementById("page-weights");
  const tip = document.getElementById("wt-tip");
  if (!page || !tip) return;
  let activeEl = null;
  const place = (ev) => {
    const pad = 14;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + tw > window.innerWidth - 8) x = Math.max(8, ev.clientX - tw - pad);
    if (y + th > window.innerHeight - 8) y = Math.max(8, ev.clientY - th - pad);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  };
  page.addEventListener("mousemove", (ev) => {
    const target = ev.target.closest("[data-tip]");
    if (!target || !target.dataset.tip) {
      if (activeEl) { activeEl = null; tip.classList.add("hidden"); }
      return;
    }
    if (target !== activeEl) {
      activeEl = target;
      tip.textContent = target.dataset.tip;
      tip.classList.remove("hidden");
    }
    place(ev);
  });
  page.addEventListener("mouseleave", () => {
    activeEl = null;
    tip.classList.add("hidden");
  });
})();

document.getElementById("wt-refresh").addEventListener("click", refreshWeights);

// ENG 灯：引擎真实状态（不再只看有无在途请求——引擎没启动时 idle 绿灯是误导）。
// 绿 = 就绪空闲，橙闪 = 推理中/启动中，灭 = 未启动，红 = 异常退出；
// down = 页面与 API 断开（LINK 灭、WARN 亮，由 CSS :has() 联动）。
function updateEngLed(h) {
  const dot = document.getElementById("busy-dot");
  const engState = h.engine || "stopped";
  const dotCls = engState === "running" ? (h.busy ? "busy" : "idle")
    : engState === "starting" ? "starting"
    : engState === "exited" ? "exited" : "stopped";
  dot.className = "brand-dot " + dotCls;
  dot.title = t("led.eng_tip_" + dotCls) + (h.engine_external ? t("led.eng_external") : "");
  readerCountTick(dotCls);
  if (h && h.events) updateEventAlert(h.events);
}

function engLedDown() {
  const dot = document.getElementById("busy-dot");
  dot.className = "brand-dot down";
  dot.title = t("led.eng_tip_down");
}

// 全局轮询：指示灯在所有页面都要活（总览页自己的 refreshHealth 也会调 updateEngLed）
async function pollEngLed() {
  try { updateEngLed(await getJSON("/health")); }
  catch (e) { engLedDown(); }
}
setInterval(() => { if (!document.hidden) pollEngLed(); }, 3000);

function renderPerf(p) {
  const el = document.getElementById("ov-perf");
  const bars = document.getElementById("perf-bars");
  if (!el || !bars) return;
  if (!p || !p.connected) {
    bars.textContent = "";
    bars.classList.add("hidden");
    fillKv(el, [
      [t("perf.state"), pill(t("perf.offline"), "")],
      [t("perf.decode"), "—"],
      [t("perf.prefill"), "—"],
    ]);
    return;
  }
  const nPp = p.prefill_slots ?? (p.state === 1 ? 1 : 0);
  const nTg = p.decode_slots ?? (p.state === 2 ? 1 : 0);
  if (nPp === 0 && nTg === 0) {
    bars.textContent = "";
    bars.classList.add("hidden");
    fillKv(el, [
      [t("perf.state"), pill(t("perf.idle"), "ok")],
      [t("perf.decode"), "—"],
      [t("perf.prefill"), "—"],
    ]);
    return;
  }
  let stText;
  if (nPp > 0 && nTg > 0) {
    stText = t("perf.mixed", { pp: nPp, tg: nTg });
  } else if (nTg > 0) {
    stText = nTg > 1 ? t("perf.decoding_n", { n: nTg }) : t("perf.decoding");
  } else {
    stText = nPp > 1 ? t("perf.prefilling_n", { n: nPp }) : t("perf.prefilling");
  }
  let tgText = "—";
  if (nTg > 0) {
    const inst = (p.tg_inst ?? 0).toFixed(1);
    const sub = nTg > 1
      ? t("perf.avg_slot", { v: ((p.tg_inst ?? 0) / nTg).toFixed(1) })
      : t("perf.avg_single", { v: (p.tg_avg ?? 0).toFixed(1) });
    tgText = LANG === "zh"
      ? `${inst} tok/s（${sub}）`
      : `${inst} tok/s (${sub})`;
  }
  let ppText = "—";
  if (nPp > 0) {
    const pp = Math.round(p.pp_toks ?? 0);
    ppText = nPp > 1
      ? (LANG === "zh"
          ? `${pp} tok/s（${t("perf.pp_eff_n", { n: nPp })}）`
          : `${pp} tok/s (${t("perf.pp_eff_n", { n: nPp })})`)
      : `${pp} tok/s`;
    const total = p.prompt_total ?? 0;
    const done = p.prompt_done ?? 0;
    const pct = total > 0 ? Math.min(100, 100 * done / total) : 0;
    bars.textContent = "";
    const row = document.createElement("div");
    row.className = "bar-row";
    const l = document.createElement("span");
    l.className = "bar-label";
    l.textContent = t("perf.pp_prog");
    const tr = document.createElement("div");
    tr.className = "bar-track";
    const fl = document.createElement("div");
    fl.className = "bar-fill";
    fl.style.width = pct.toFixed(1) + "%";
    tr.appendChild(fl);
    const v = document.createElement("span");
    v.className = "bar-value";
    v.textContent = total > 0
      ? `${fmtInt(done)} / ${fmtInt(total)} (${pct.toFixed(0)}%)`
      : fmtInt(done);
    row.append(l, tr, v);
    bars.append(row);
    bars.classList.remove("hidden");
  } else {
    bars.textContent = "";
    bars.classList.add("hidden");
  }
  const rows = [
    [t("perf.state"), pill(stText, "busy")],
    [t("perf.decode"), tgText],
  ];
  if (nTg > 0 && p.accept_pct != null) {
    rows.push([t("perf.accept"), p.accept_pct.toFixed(1) + "%"]);
  }
  rows.push([t("perf.prefill"), ppText]);
  fillKv(el, rows);
}

async function refreshHealth() {
  try {
    const h = await getJSON("/health");
    updateEngLed(h);
    const engState = h.engine || "stopped";
    const engPillCls = engState === "running" ? "ok" : engState === "starting" ? "busy"
      : engState === "exited" ? "err" : "";
    const busy = h.busy
      ? pill(t("health.busy_yes"), "busy")
      : pill(t("health.busy_no"), "ok");
    fillKv(document.getElementById("ov-status"), [
      [t("health.status"), pill(h.status === "ok" ? "ok" : h.status, "ok")],
      [t("led.eng"), pill(t("eng.state_" + engState) +
        (h.engine_external ? t("led.eng_external") : ""), engPillCls)],
      [t("health.busy_field"), busy],
      [t("health.inflight"), fmtInt(h.in_flight ?? 0) +
        (h.queued ? (LANG === "zh" ? "（排队 " : " (queued ") + fmtInt(h.queued) + (LANG === "zh" ? "）" : ")") : "")],
    ]);
    const rows = [
      [LANG === "zh" ? "版本" : "Version", h.version ? "v" + h.version + (h.build ? " (" + h.build + ")" : "") : "—"],
      [t("health.model"), h.model || "—"],
      [t("health.context"), fmtInt(h.context)],
      [t("health.slots"), fmtInt(h.slots) + " × " + fmtInt(h.slot_ctx) +
        (h.kv_pool > 0 && h.kv_pool < h.slots * h.slot_ctx
          ? t("health.slots_shared") + fmtInt(h.kv_pool) + (LANG === "zh" ? "）" : ")")
          : "")],
    ];
    if (h.rope_scaling) {
      rows.push(["RoPE", h.rope_scaling.type + " × " + h.rope_scaling.factor]);
    } else rows.push(["RoPE", t("health.rope_off")]);
    if (h.tool_calls) rows.push([t("health.tool"), h.tool_calls.parsed ? t("health.tool_on") : t("health.tool_off")]);
    if (h.vision) rows.push([t("health.vision"), h.vision.accepted ? t("health.vision_on") : t("health.vision_off")]);
    if (h.chat_template && h.chat_template.source)
      rows.push([t("health.chat_template"), logSourceLabel(h.chat_template.source)]);
    fillKv(document.getElementById("ov-model"), rows);
    stampNow(document.getElementById("overview-stamp"));
  } catch (e) {
    engLedDown();
    stampErr(document.getElementById("overview-stamp"), e);
  }
}

async function refreshMemory() {
  const bars = document.getElementById("mem-bars");
  try {
    const m = await getJSON("/memory");
    const hipUsed = (m.hip_total_bytes ?? 0) - (m.hip_free_bytes ?? 0);
    const mkBar = (label, used, total) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      const l = document.createElement("span"); l.className = "bar-label"; l.textContent = label;
      const tr = document.createElement("div"); tr.className = "bar-track";
      const fl = document.createElement("div"); fl.className = "bar-fill";
      fl.style.width = (total > 0 ? Math.min(100, used / total * 100) : 0).toFixed(1) + "%";
      tr.appendChild(fl);
      const v = document.createElement("span"); v.className = "bar-value";
      v.textContent = fmtBytes(used) + " / " + fmtBytes(total);
      row.append(l, tr, v);
      return row;
    };
    bars.textContent = "";
    bars.append(
      mkBar(t("mem.vram"), hipUsed, m.hip_total_bytes),
      mkBar(t("mem.resident"), m.device_current_bytes, m.hip_total_bytes));
    fillKv(document.getElementById("ov-memory"), [
      [t("mem.vram_peak"), fmtBytes(m.device_peak_bytes)],
      [t("mem.rss"), fmtBytes(m.process_rss_bytes)],
      [t("mem.pinned"), fmtBytes(m.process_locked_bytes)],
      [t("mem.accessible"), fmtBytes(m.gpu_accessible_committed_bytes)],
    ]);
  } catch (e) {
    bars.textContent = t("mem.offline");
    bars.classList.add("muted");
  }
}

let lastKv = null;
let lastKvErr = null;

function fmtTokShort(n) {
  if (n == null || !isFinite(n)) return "—";
  if (n >= 1048576 && n % 1024 === 0) return (n / 1048576).toFixed(n % 1048576 === 0 ? 0 : 2) + "M";
  return fmtInt(n);
}

function renderKv(k) {
  const barBox = document.getElementById("kv-pool-bar");
  const legBox = document.getElementById("kv-pool-legend");
  const metaEl = document.getElementById("ov-kv-meta");
  const wrap = document.getElementById("kv-slots-wrap");
  const tbody = document.getElementById("kv-slots-body");
  if (!barBox || !metaEl) return;
  if (!k) {
    barBox.textContent = lastKvErr === 501 ? t("kv.unsupported") : t("kv.offline");
    barBox.classList.add("muted");
    legBox.classList.add("hidden");
    metaEl.textContent = "";
    wrap.classList.add("hidden");
    return;
  }
  barBox.classList.remove("muted");
  barBox.textContent = "";

  const totalTok = k.pool_tokens || 0;
  const usedTok = k.used_tokens || 0;
  const pct = totalTok > 0 ? (usedTok / totalTok * 100) : 0;

  const row = document.createElement("div");
  row.className = "bar-row";
  const lbl = document.createElement("span");
  lbl.className = "bar-label";
  lbl.textContent = t("kv.pool");
  const tr = document.createElement("div");
  tr.className = "bar-track kv-seg-track";
  if (k.paged && k.pool_pages > 0) {
    const segs = [
      ["kv-seg-active", k.active_pages || 0],
      ["kv-seg-idle", k.idle_slot_pages || 0],
      ["kv-seg-rckpt", k.rckpt_only_pages || 0],
    ];
    for (const [cls, pg] of segs) {
      if (pg <= 0) continue;
      const s = document.createElement("div");
      s.className = "kv-seg " + cls;
      s.style.width = (pg / k.pool_pages * 100).toFixed(2) + "%";
      tr.appendChild(s);
    }
  } else {
    const fl = document.createElement("div");
    fl.className = "bar-fill";
    fl.style.width = Math.min(100, pct).toFixed(1) + "%";
    tr.appendChild(fl);
  }
  const val = document.createElement("span");
  val.className = "bar-value";
  val.textContent = fmtInt(usedTok) + " / " + fmtInt(totalTok) + " tok (" + pct.toFixed(1) + "%)" +
    (k.paged ? " · " + fmtInt(k.used_pages) + "/" + fmtInt(k.pool_pages) + (LANG === "zh" ? " 页" : "p") : "");
  row.append(lbl, tr, val);
  barBox.appendChild(row);

  if (k.paged && k.pool_pages > 0) {
    legBox.classList.remove("hidden");
    legBox.textContent = "";
    const items = [
      ["kv-seg-active", t("kv.active"), k.active_tokens || 0, k.active_pages || 0],
      ["kv-seg-idle", t("kv.idle_cache"), k.idle_slot_tokens || 0, k.idle_slot_pages || 0],
      ["kv-seg-rckpt", t("kv.rckpt_only"), k.rckpt_only_tokens || 0, k.rckpt_only_pages || 0],
      ["kv-dot-free", t("kv.free"), k.free_tokens || 0, k.free_pages || 0],
    ];
    for (const [dotCls, name, toks, pgs] of items) {
      const it = document.createElement("span");
      it.className = "kv-legend-item";
      const d = document.createElement("span");
      d.className = "kv-dot " + dotCls;
      const tx = document.createElement("span");
      tx.textContent = name + ": " + fmtInt(toks) + " tok (" + fmtMsg("kv.pages", { n: fmtInt(pgs) }) + ")";
      it.append(d, tx);
      legBox.appendChild(it);
    }
  } else {
    legBox.classList.add("hidden");
  }

  const metaRows = [];
  const kvTypeText = (k.kv_type || "—") +
    (k.mtp_kv_type ? " · MTP " + k.mtp_kv_type : "") +
    (!k.paged ? " · " + t("kv.unpaged") : "");
  metaRows.push([t("kv.type"), kvTypeText]);
  if (k.paged) {
    metaRows.push([t("kv.shared"),
      fmtMsg("kv.pages", { n: fmtInt(k.shared_pages || 0) }) +
      " (" + fmtInt(k.shared_tokens || 0) + " tok) · " +
      fmtMsg("kv.cow", { n: fmtInt(k.cow_count || 0) })]);
    if ((k.reserved_pages || 0) > 0 || (k.nslots || 1) > 1) {
      metaRows.push([t("kv.reserved"),
        fmtInt(k.reserved_tokens || 0) + " tok (" +
        fmtMsg("kv.pages", { n: fmtInt(k.reserved_pages || 0) }) + ")"]);
    }
  }
  const rc = k.rckpt;
  if (rc) {
    metaRows.push([t("kv.rckpt"),
      rc.enabled
        ? fmtInt(rc.states || 0) + " / " + fmtInt(rc.cap || 0) +
          (rc.nodes ? " (" + fmtInt(rc.nodes) + (LANG === "zh" ? " 节点" : " nodes") + ")" : "") +
          (k.paged ? " · " + fmtMsg("kv.rckpt_pinned", { p: fmtInt(rc.pinned_pages || 0) }) : "")
        : t("kv.rckpt_off")]);
  }
  fillKv(metaEl, metaRows);

  const slots = Array.isArray(k.slots) ? k.slots : [];
  if (slots.length === 0) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  tbody.textContent = "";
  for (const s of slots) {
    const trEl = document.createElement("tr");
    const tdSlot = document.createElement("td");
    tdSlot.textContent = "#" + s.slot;

    const tdState = document.createElement("td");
    const stKey = "kv.st_" + (s.stage || (s.busy ? "busy" : "empty"));
    const pCls = s.busy ? "busy" : (s.stage === "cached" ? "ok" : "");
    tdState.appendChild(pill(t(stKey), pCls));

    const tdCtx = document.createElement("td");
    tdCtx.className = "r";
    const maxT = s.max_tokens || k.slot_ctx || 0;
    const ctxPct = maxT > 0 ? (s.tokens / maxT * 100) : 0;
    tdCtx.textContent = fmtInt(s.tokens || 0) + " / " + fmtTokShort(maxT) +
      (s.tokens > 0 ? " (" + ctxPct.toFixed(1) + "%)" : "");

    const tdMap = document.createElement("td");
    tdMap.className = "r";
    const mapTok = s.mapped_tokens || 0;
    const poolShare = totalTok > 0 ? (mapTok / totalTok * 100) : 0;
    tdMap.appendChild(document.createTextNode(
      k.paged
        ? fmtInt(mapTok) + " tok (" + fmtInt(s.mapped_pages || 0) + (LANG === "zh" ? " 页" : "p") + ")"
        : fmtInt(mapTok) + " tok"
    ));
    if (totalTok > 0 && mapTok > 0) {
      const mb = document.createElement("span");
      mb.className = "kv-mini-bar";
      mb.title = poolShare.toFixed(1) + "%";
      const mf = document.createElement("span");
      mf.className = "kv-mini-fill";
      mf.style.width = Math.min(100, poolShare).toFixed(1) + "%";
      mb.appendChild(mf);
      tdMap.appendChild(mb);
    }

    const tdSh = document.createElement("td");
    tdSh.className = "r";
    tdSh.textContent = k.paged
      ? fmtInt(s.shared_pages || 0) + " / " + fmtInt(s.exclusive_pages || 0) + (LANG === "zh" ? " 页" : "p")
      : "—";

    const tdReq = document.createElement("td");
    tdReq.className = "r";
    const parts = [];
    if (s.req > 0) parts.push("#" + s.req);
    if (s.busy && s.reserved_pages > 0) parts.push(fmtMsg("kv.resv_tag", { n: fmtInt(s.reserved_pages) }));
    if (s.mtp_live) parts.push("MTP");
    tdReq.textContent = parts.length ? parts.join(" · ") : "—";

    trEl.append(tdSlot, tdState, tdCtx, tdMap, tdSh, tdReq);
    tbody.appendChild(trEl);
  }
}

async function refreshKv() {
  try {
    const r = await fetch("/kv", { cache: "no-store" });
    if (!r.ok) {
      lastKv = null;
      lastKvErr = r.status;
      renderKv(null);
      return;
    }
    lastKv = await r.json();
    lastKvErr = null;
    renderKv(lastKv);
  } catch (e) {
    lastKv = null;
    lastKvErr = 0;
    renderKv(null);
  }
}

// 功耗卡和温度卡共用一次 /power 请求（同一次传感器快照）。
async function refreshPower() {
  const el = document.getElementById("ov-power");
  let p = null;
  try {
    p = await getJSON("/power");
    if (!p.available) {
      fillKv(el, [[t("ov.power"), t("power.na")]]);
    } else {
      const rows = [];
      if (p.socket_watts != null) rows.push([t("power.socket"), p.socket_watts + " W"]);
      if (p.gfx_watts != null) rows.push([t("power.gfx"), p.gfx_watts + " W"]);
      if (p.cpu_watts != null) rows.push([t("power.cpu"), p.cpu_watts + " W"]);
      fillKv(el, rows);
    }
  } catch (e) {
    fillKv(el, [[t("ov.power"), t("common.read_failed")]]);
  }
  renderTemps(p);
}

// 温度条：刻度 0–100 °C；≥TEMP_WARM 偏热（琥珀/橙章），≥TEMP_HOT 过热（红）。
// 旧版后端没有 temp_* 字段时 temp_available 为 undefined → 显示不可用。
const TEMP_WARM = 80, TEMP_HOT = 90;
function renderTemps(p) {
  const bars = document.getElementById("temp-bars");
  const note = document.getElementById("temp-note");
  bars.textContent = "";
  bars.classList.remove("muted");
  note.textContent = "";
  if (!p) {
    bars.textContent = t("common.read_failed");
    bars.classList.add("muted");
    return;
  }
  const items = [
    ["temp.cpu", p.cpu_temp_c],
    ["temp.gpu", p.gpu_temp_c],
    ["temp.hotspot", p.gpu_hotspot_c],
    ["temp.soc", p.soc_temp_c],
  ].filter(([, v]) => v != null);
  if (!p.temp_available || items.length === 0) {
    bars.textContent = t("temp.na");
    bars.classList.add("muted");
    return;
  }
  for (const [key, c] of items) {
    const lvl = c >= TEMP_HOT ? "hot" : c >= TEMP_WARM ? "warm" : "";
    const row = document.createElement("div");
    row.className = "bar-row temp-row" + (lvl ? " " + lvl : "");
    const l = document.createElement("span"); l.className = "bar-label"; l.textContent = t(key);
    const tr = document.createElement("div"); tr.className = "bar-track";
    const fl = document.createElement("div"); fl.className = "bar-fill";
    fl.style.width = Math.max(0, Math.min(100, c)).toFixed(0) + "%";
    tr.appendChild(fl);
    const v = document.createElement("span"); v.className = "bar-value";
    v.textContent = c + " °C" + (lvl ? " · " + t("temp." + lvl) : "");
    row.append(l, tr, v);
    bars.appendChild(row);
  }
  note.textContent = t("temp.note");
}

// ---------------- 采样（服务端覆盖编辑） ----------------
// 字段定义与后端 kOverrideFields（main.cpp）一致；提交后服务端 validate_overrides
// 仍是最终裁判，前端校验只为即时反馈。"跟随客户端"的字段不进提交表。

const OVR_FIELDS = [
  { k: "enable_thinking", type: "bool", def: true,
    label: "ovr.f_thinking", note: "ovr.n_thinking" },
  { k: "reasoning_effort", type: "effort", def: "xhigh",
    label: "ovr.f_effort", note: "ovr.n_effort" },
  { k: "preserve_thinking", type: "bool", def: true,
    label: "ovr.f_preserve", note: "ovr.n_preserve" },
  { k: "temperature", type: "num", min: 0, max: 2, step: 0.05, def: 1.0,
    note: "ovr.n_temperature" },
  { k: "top_p", type: "num", min: 0, max: 1, step: 0.01, def: 0.95, note: "ovr.n_top_p" },
  { k: "top_k", type: "int", min: 0, max: 2147483647, step: 1, def: 20, note: "ovr.n_top_k" },
  { k: "min_p", type: "num", min: 0, max: 1, step: 0.01, def: 0, note: "ovr.n_min_p" },
  { k: "seed", type: "int", min: -1, max: 2147483647, step: 1, def: -1, note: "ovr.n_seed" },
  { k: "presence_penalty", type: "num", min: -2, max: 2, step: 0.1, def: 0,
    note: "ovr.n_presence" },
  { k: "frequency_penalty", type: "num", min: -2, max: 2, step: 0.1, def: 0,
    note: "ovr.n_frequency" },
  { k: "repeat_last_n", type: "int", min: -1, max: 2147483647, step: 1, def: 64,
    note: "ovr.n_repeat_last_n" },
  { k: "repeat_penalty", type: "num", min: 0, max: Number.MAX_VALUE, positive: true,
    step: 0.05, def: 1.0, note: "ovr.n_repeat_penalty" },
  { k: "max_tokens", type: "int", min: 1, max: 2147483647, step: 1, def: 32768,
    note: "ovr.n_max_tokens" },
];

function fmtMsg(key, vars) {
  let s = t(key);
  if (vars) for (const [k, v] of Object.entries(vars)) s = s.split("{" + k + "}").join(String(v));
  return s;
}
const ovrEl = (id) => document.getElementById(id);
function ovrSetStatus(base) {
  ovrEl("ovr-status").textContent = base + " " +
    new Date().toLocaleTimeString(locale(), { hour12: false });
}
// ---------------- 日志与告警 ----------------

let logLastData = null;
let logLastSeenLatestId = 0;

function getSeenLogId() {
  try { return Number(localStorage.getItem("qwenox-logs-seen-id") || "0") || 0; }
  catch (e) { return 0; }
}
function setSeenLogId(id) {
  try { localStorage.setItem("qwenox-logs-seen-id", String(id || 0)); }
  catch (e) { /* 隐私模式 */ }
}

function logCategoryLabel(cat) {
  const k = "log.cat_" + cat;
  return I18N[LANG][k] || cat || "—";
}
function logSourceLabel(src) {
  const k = "log.src_" + src;
  return I18N[LANG][k] || src || "—";
}
function logLevelPill(lvl) {
  const cls = lvl === "error" ? "err" : lvl === "warn" ? "busy" : "ok";
  return pill(lvl || "info", cls);
}

function updateEventAlert(ev) {
  const badge = document.getElementById("nav-log-badge");
  const card = document.getElementById("ov-event-alert");
  const titleEl = document.getElementById("ov-alert-title");
  const msgEl = document.getElementById("ov-alert-msg");
  const errCount = Number(ev?.error_count || 0);
  const latestId = Number(ev?.latest_id || 0);

  if (currentPage === "logs" && latestId > 0) {
    setSeenLogId(latestId);
    if (latestId !== logLastSeenLatestId) {
      logLastSeenLatestId = latestId;
      refreshLogs();
    }
  }
  const seenId = getSeenLogId();
  const hasUnread = errCount > 0 && latestId > seenId;
  if (badge) {
    if (hasUnread) {
      badge.textContent = errCount > 99 ? "99+" : String(errCount);
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  }
  if (card && titleEl && msgEl) {
    if (errCount > 0) {
      const tplN = Number(ev.chat_template_errors || 0);
      titleEl.textContent = tplN > 0
        ? fmtMsg("log.alert_tpl", { n: fmtInt(tplN), src: logSourceLabel(ev.latest_source || "gguf") })
        : fmtMsg("log.alert_generic", { n: fmtInt(errCount) });
      msgEl.textContent = ev.latest_message || "";
      card.classList.remove("hidden");
    } else {
      card.classList.add("hidden");
    }
  }
}

document.getElementById("ov-alert-btn")?.addEventListener("click", () => {
  location.hash = "#/logs";
});

function syncLogCatOptions(categories) {
  const sel = document.getElementById("log-cat");
  if (!sel) return;
  const prev = sel.value;
  const known = new Set(["chat_template", ...(categories || [])]);
  sel.textContent = "";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = t("common.all");
  sel.appendChild(allOpt);
  for (const c of [...known].sort()) {
    const o = document.createElement("option");
    o.value = c;
    o.textContent = logCategoryLabel(c);
    sel.appendChild(o);
  }
  sel.value = known.has(prev) ? prev : "";
}

function renderLogs() {
  const tb = document.querySelector("#log-table tbody");
  const meta = document.getElementById("log-meta");
  const keyEl = document.getElementById("log-key");
  if (!tb || !logLastData) return;

  syncLogCatOptions(logLastData.categories);
  if (keyEl) keyEl.classList.toggle("hidden", !logLastData.admin_required);
  const sum = logLastData.summary || {};
  const totalN = Number(sum.total ?? logLastData.unfiltered_total ?? 0);
  if (meta) {
    meta.textContent = logLastData.path
      ? fmtMsg("log.meta_file", { p: logLastData.path, n: fmtInt(totalN) })
      : fmtMsg("log.meta_mem", { n: fmtInt(totalN) });
  }

  tb.textContent = "";
  const entries = logLastData.entries || [];
  if (!entries.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "muted";
    td.textContent = t("log.empty");
    tr.appendChild(td);
    tb.appendChild(tr);
    return;
  }
  for (const e of entries) {
    const tr = document.createElement("tr");
    const tdTime = document.createElement("td");
    tdTime.textContent = e.ts_ms ? fmtTime(e.ts_ms) : "—";
    const tdLvl = document.createElement("td");
    tdLvl.appendChild(logLevelPill(e.level));
    const tdCat = document.createElement("td");
    tdCat.textContent = logCategoryLabel(e.category);
    const tdSrc = document.createElement("td");
    tdSrc.textContent = logSourceLabel(e.source);
    const tdEp = document.createElement("td");
    tdEp.textContent = (e.endpoint || "—") + (e.status ? " (" + e.status + ")" : "");
    const tdDet = document.createElement("td");
    tdDet.className = "log-detail-cell";
    if (e.category === "chat_template") {
      const hint = document.createElement("div");
      hint.className = "log-hint";
      hint.textContent = t("log.hint_chat_template");
      tdDet.appendChild(hint);
    }
    const pre = document.createElement("pre");
    pre.className = "log-msg";
    pre.textContent = e.message || "";
    tdDet.appendChild(pre);
    if (e.detail) {
      const sub = document.createElement("pre");
      sub.className = "log-msg muted";
      sub.textContent = e.detail;
      tdDet.appendChild(sub);
    }
    tr.append(tdTime, tdLvl, tdCat, tdSrc, tdEp, tdDet);
    tb.appendChild(tr);
  }
}

async function refreshLogs() {
  const errEl = document.getElementById("log-err");
  const stampEl = document.getElementById("log-stamp");
  const cat = document.getElementById("log-cat")?.value || "";
  const level = document.getElementById("log-level")?.value || "";
  const qs = new URLSearchParams({ limit: "200" });
  if (cat) qs.set("category", cat);
  if (level) qs.set("level", level);
  try {
    const j = await getJSON("/logs?" + qs.toString());
    logLastData = j;
    if (errEl) errEl.classList.add("hidden");
    const latestId = Number(j.summary?.latest_id || 0);
    if (latestId > 0) {
      logLastSeenLatestId = latestId;
      setSeenLogId(latestId);
    }
    updateEventAlert(j.summary || {});
    renderLogs();
    if (stampEl) stampNow(stampEl);
  } catch (e) {
    if (errEl) {
      errEl.textContent = t("common.read_failed") + ": " + e.message;
      errEl.classList.remove("hidden");
    }
    if (stampEl) stampErr(stampEl, e);
  }
}

function enterLogs() {
  refreshLogs();
}

document.getElementById("log-refresh")?.addEventListener("click", refreshLogs);
document.getElementById("log-cat")?.addEventListener("change", refreshLogs);
document.getElementById("log-level")?.addEventListener("change", refreshLogs);
document.getElementById("log-filter-clear")?.addEventListener("click", () => {
  const c = document.getElementById("log-cat");
  const l = document.getElementById("log-level");
  if (c) c.value = "";
  if (l) l.value = "";
  refreshLogs();
});
document.getElementById("log-clear")?.addEventListener("click", async () => {
  if (!confirm(t("log.confirm_clear"))) return;
  const errEl = document.getElementById("log-err");
  const stampEl = document.getElementById("log-stamp");
  const headers = {};
  const key = document.getElementById("log-key")?.value?.trim();
  if (key) headers["X-Admin-Key"] = key;
  try {
    const r = await fetch("/admin/logs/clear", { method: "POST", headers });
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { const j = await r.json(); if (j?.error?.message) msg = j.error.message; } catch (e) {}
      throw new Error(msg);
    }
    setSeenLogId(0);
    logLastSeenLatestId = 0;
    if (errEl) errEl.classList.add("hidden");
    await refreshLogs();
    if (stampEl) stampEl.textContent = t("log.cleared");
  } catch (e) {
    if (errEl) {
      errEl.textContent = fmtMsg("log.clear_failed", { m: e.message });
      errEl.classList.remove("hidden");
    }
  }
});

function ovrShowErr(msg) {
  const e = ovrEl("ovr-err");
  e.textContent = msg;
  e.classList.remove("hidden");
}
function ovrHideErr() { ovrEl("ovr-err").classList.add("hidden"); }

let ovrBuilt = false, ovrDirty = false;
let ovrEffortProfile = "flash_next";
let ovrEffortOpts = ["low", "medium", "xhigh"];
let ovrEffortDef = "xhigh";

function ovrEffortOptionLabel(v) {
  if (v === "off") return t("ovr.effort_off");
  if (v === "high" && ovrEffortProfile === "qwen4_35b") return t("ovr.effort_high_def");
  return v;
}

function ovrFieldNoteKey(f) {
  if (ovrEffortProfile === "qwen4_35b") {
    if (f.k === "enable_thinking") return "ovr.n_thinking_35b";
    if (f.k === "reasoning_effort") return "ovr.n_effort_35b";
    if (f.k === "preserve_thinking") return "ovr.n_preserve_35b";
  } else if (ovrEffortProfile === "gguf" && f.k === "reasoning_effort") {
    return "ovr.n_effort_gguf";
  }
  return f.note;
}

function rebuildEffortSelect(f, extraVal) {
  const sel = f.valEl;
  const keep = extraVal !== undefined ? extraVal : sel.value;
  sel.textContent = "";
  for (const v of ovrEffortOpts) {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = ovrEffortOptionLabel(v);
    sel.appendChild(o);
  }
  if (keep && !ovrEffortOpts.includes(keep)) {
    const o = document.createElement("option");
    o.value = keep;
    o.textContent = fmtMsg("ovr.effort_unsupported_opt", { v: keep });
    o.dataset.unsupported = "1";
    sel.appendChild(o);
  }
  sel.value = keep && [...sel.options].some((o) => o.value === keep) ? keep : ovrEffortDef;
}

function applyEffortProfile(state) {
  const prof = state && state.reasoning_effort_profile;
  const opts = state && Array.isArray(state.reasoning_effort_options) && state.reasoning_effort_options.length
    ? state.reasoning_effort_options : ["low", "medium", "xhigh"];
  ovrEffortProfile = prof || "flash_next";
  ovrEffortOpts = opts;
  ovrEffortDef = (state && state.reasoning_effort_default && opts.includes(state.reasoning_effort_default))
    ? state.reasoning_effort_default
    : (opts.includes("xhigh") ? "xhigh" : opts[0]);
  const ef = OVR_FIELDS.find((x) => x.k === "reasoning_effort");
  if (ef) {
    ef.def = ovrEffortDef;
    if (ef.valEl) rebuildEffortSelect(ef);
  }
  for (const f of OVR_FIELDS) {
    if (f.noteTd) f.noteTd.textContent = t(ovrFieldNoteKey(f));
  }
}

function buildSampleTable() {
  const tb = ovrEl("ovr-body");
  tb.textContent = "";
  for (const f of OVR_FIELDS) {
    const tr = document.createElement("tr");
    const param = document.createElement("td");
    param.className = "ovr-param";
    const mode = document.createElement("select");
    for (const [m, key] of [["client", "ovr.mode_client"], ["default", "ovr.mode_default"],
        ["force", "ovr.mode_force"]]) {
      const o = document.createElement("option");
      o.value = m;
      o.textContent = t(key);
      mode.appendChild(o);
    }
    const modeTd = document.createElement("td");
    modeTd.appendChild(mode);
    let val;
    if (f.type === "bool" || f.type === "effort") {
      val = document.createElement("select");
      if (f.type === "bool") {
        for (const [v, key] of [["true", "ovr.bool_on"], ["false", "ovr.bool_off"]]) {
          const o = document.createElement("option");
          o.value = v;
          o.textContent = t(key);
          val.appendChild(o);
        }
      }
    } else {
      val = document.createElement("input");
      val.type = "number";
      val.min = f.min;
      val.max = f.max;
      val.step = f.step;
    }
    const valTd = document.createElement("td");
    valTd.appendChild(val);
    const note = document.createElement("td");
    note.className = "ovr-note";
    tr.append(param, modeTd, valTd, note);
    tb.appendChild(tr);
    f.row = tr; f.paramTd = param; f.noteTd = note; f.modeEl = mode; f.valEl = val;
    if (f.type === "effort") rebuildEffortSelect(f, f.def);
    mode.addEventListener("change", () => { syncSampleRow(f); markSampleDirty(); });
    val.addEventListener("input", markSampleDirty);
    val.addEventListener("change", markSampleDirty);
  }
  ovrBuilt = true;
}

// 语言切换后刷新表格里 JS 生成的文案（data-i18n 静态文本由 applyLang 负责）
let ovrLastState = null;
function syncSampleLang() {
  if (!ovrBuilt) return;
  if (ovrLastState)
    ovrEl("ovr-meta").textContent = ovrLastState.persist_path
      ? fmtMsg("ovr.meta_persist", { p: ovrLastState.persist_path })
      : t("ovr.meta_memory");
  for (const f of OVR_FIELDS) {
    f.paramTd.textContent = f.label ? t(f.label) : f.k;
    f.noteTd.textContent = t(ovrFieldNoteKey(f));
    const mo = [...f.modeEl.options];
    ["ovr.mode_client", "ovr.mode_default", "ovr.mode_force"]
      .forEach((k, i) => { mo[i].textContent = t(k); });
    if (f.type === "bool") {
      f.valEl.options[0].textContent = t("ovr.bool_on");
      f.valEl.options[1].textContent = t("ovr.bool_off");
    } else if (f.type === "effort") {
      rebuildEffortSelect(f, f.valEl.value);
    }
  }
  renderPresetBar();
}

function syncSampleRow(f) {
  const m = f.modeEl.value;
  f.valEl.disabled = m === "client";
  f.row.classList.toggle("mode-force", m === "force");
  f.row.classList.toggle("mode-default", m === "default");
}

function markSampleDirty() {
  ovrDirty = true;
  ovrEl("ovr-status").textContent = t("ovr.s_dirty");
}

// 只把覆盖表内容填进表单行（不碰密钥框/元信息/脏标记），
// 服务端状态填充与方案预览共用。
function fillSampleTable(table) {
  for (const f of OVR_FIELDS) {
    const e = table[f.k];
    f.modeEl.value = e ? e.mode : "client";
    const v = String(e ? e.value : f.def);
    if (f.type === "effort") rebuildEffortSelect(f, v);
    else f.valEl.value = v;
    syncSampleRow(f);
  }
}

function fillSample(state) {
  ovrLastState = state;
  applyEffortProfile(state);
  fillSampleTable(state.overrides || {});
  ovrEl("ovr-key").classList.toggle("hidden", !state.admin_key_required);
  ovrEl("ovr-meta").textContent = state.persist_path
    ? fmtMsg("ovr.meta_persist", { p: state.persist_path })
    : t("ovr.meta_memory");
  ovrDirty = false;
}

let ovrUserPick = 0;  // 用户改选方案的次数，判断加载期间用户是否换过选中项
async function loadSample() {
  const pick0 = ovrUserPick;
  try {
    fillSample(await getJSON("/admin/overrides"));
    // 表单此刻是生效表。与方案列表并行加载，谁先回来都要和选中项一致：
    // 加载期间用户没改选过 → 选中项同步回生效项；改选过 → 保留其选择，表单恢复成该方案的预览
    const sel = ovrEl("ovr-preset");
    if (sel.options.length) {
      if (ovrUserPick === pick0) renderPresetBar(ovrLiveSel());
      else if (sel.value) fillSampleTable(ovrPresets.presets[sel.value] || {});
    }
    ovrHideErr();
    ovrSetStatus(t("ovr.s_loaded"));
  } catch (e) {
    ovrShowErr(fmtMsg("ovr.e_read", { m: e.message }));
  }
}

function getSample() {
  const table = {};
  for (const f of OVR_FIELDS) {
    const m = f.modeEl.value;
    if (m === "client") continue;
    let v;
    if (f.type === "bool") {
      v = f.valEl.value === "true";
    } else if (f.type === "effort") {
      v = f.valEl.value;
      if (!ovrEffortOpts.includes(v))
        throw new Error(fmtMsg("ovr.e_effort_unsupported", { v, opts: ovrEffortOpts.join(" / ") }));
    } else {
      const raw = f.valEl.value.trim();
      if (raw === "") throw new Error(fmtMsg("ovr.e_need", { k: f.k }));
      const n = Number(raw);
      if (!isFinite(n)) throw new Error(fmtMsg("ovr.e_num", { k: f.k }));
      if (f.type === "int" && !Number.isInteger(n)) throw new Error(fmtMsg("ovr.e_int", { k: f.k }));
      if (f.positive && n <= 0) throw new Error(fmtMsg("ovr.e_positive", { k: f.k }));
      if (n < f.min || n > f.max)
        throw new Error(fmtMsg("ovr.e_range", { k: f.k, lo: f.min, hi: f.max }));
      v = n;
    }
    table[f.k] = { mode: m, value: v };
  }
  if (ovrEffortProfile === "qwen4_35b" && table.enable_thinking && table.reasoning_effort) {
    const th = table.enable_thinking.value;
    const eff = table.reasoning_effort.value;
    if ((!th && eff !== "off") || (th && eff === "off"))
      throw new Error(t("ovr.e_effort_conflict"));
  }
  return table;
}

async function postSample(table) {
  const headers = { "Content-Type": "application/json" };
  const key = ovrEl("ovr-key").value.trim();
  if (key) headers["X-Admin-Key"] = key;
  let r, j = null;
  try {
    r = await fetch("/admin/overrides", { method: "POST", headers, body: JSON.stringify(table) });
    try { j = await r.json(); } catch (e) { /* 非 JSON 按状态码报错 */ }
  } catch (e) {
    ovrShowErr(fmtMsg("ovr.e_save", { m: e.message }));
    return;
  }
  if (!r.ok) {
    if (r.status === 401) ovrEl("ovr-key").classList.remove("hidden");
    const m = (j && j.error && (j.error.message || j.error.type)) || fmtMsg("ovr.e_http", { s: r.status });
    ovrShowErr(fmtMsg("ovr.e_save", { m }));
    return;
  }
  fillSample(j);
  ovrHideErr();
  loadPresets(true, true);  // 手动保存可能使后端清掉 active 标记；表单即生效表，选中项跟到生效项
  if (j.saved) {
    ovrSetStatus(t("ovr.s_saved"));
  } else {
    ovrSetStatus(t("ovr.s_applied"));
    ovrShowErr(fmtMsg("ovr.e_persist", { m: j.save_error || "?" }));
  }
}

ovrEl("ovr-save").addEventListener("click", () => {
  let table;
  try { table = getSample(); } catch (e) { ovrShowErr(e.message); return; }
  // 选中了方案时，表单就是该方案的编辑视图：保存并生效 = 写回方案存储 +
  // 生效 + 挂 active（否则切走再切回会预览到方案里的旧内容）。
  const name = ovrEl("ovr-preset").value;
  if (name) { applyPreset(name, table); return; }
  postSample(table);
});
ovrEl("ovr-reload").addEventListener("click", () => {
  if (ovrDirty && !confirm(t("ovr.confirm_reload"))) return;
  loadSample();
  loadPresets(true, true);
});
ovrEl("ovr-clear").addEventListener("click", () => {
  if (!confirm(t("ovr.confirm_clear"))) return;
  postSample({});
});

// ---------------- 采样方案（命名预设） ----------------
// 方案是命名持久化的覆盖表。选中方案只是预览：内容填进表单但不生效；
// 「应用方案」提交当前表单内容生效（预览后微调再应用也成立），后端校验
// 通过且内容与方案一致时才挂 active 标记。「另存为方案」存当前编辑框内容。
// 手动改表保存后与 active 方案不一致时后端会清掉它（见 handle_overrides_post）。

let ovrPresets = { presets: {}, active: null };
let ovrPresetPrevSel = "";  // 上次成功预览/渲染时的选中项，取消预览时回退

// 内置默认方案（对应 main.cpp kDefaultPreset）：普通存储方案，唯一特权是
// 不可删除；文件里没有时后端以空表（全部跟随客户端）补建。
const OVR_DEFAULT_PRESET = "默认";

function presetDisplayName(n) {
  return n === OVR_DEFAULT_PRESET ? t("ovr.preset_default_name") : n;
}

// 选中项（方案下拉选单的值）："" = 手动设置（生效表不属于任何方案时才出现），其余 = 方案名。
// 生效中的那一项 = active 方案；没有 active 时是"手动设置"。
const ovrLiveSel = () => ovrPresets.active || "";

// 下拉项文案 + 状态徽标 + 主按钮文案，全部按当前选中项重画。
// 生效项在选单里带 ● 前缀（与状态徽标的 ● 对应），选中态由 select 原生表达。
function syncPresetButtons() {
  const sel = ovrEl("ovr-preset");
  const v = sel.value, live = v === ovrLiveSel();
  ovrEl("ovr-preset-del").disabled = !v || v === OVR_DEFAULT_PRESET;
  // 选中项就是生效项 → 保存并生效（写回该方案）；预览别的方案 → 应用它
  ovrEl("ovr-save").textContent = live ? t("ovr.save") : fmtMsg("ovr.save_apply", { n: presetDisplayName(v) });
  const st = ovrEl("ovr-preset-meta");
  st.textContent = live ? t("ovr.st_live") : t("ovr.st_preview");
  st.className = "ovr-state " + (live ? "live" : "preview");
  for (const o of sel.options) {
    const base = o.value ? presetDisplayName(o.value) : t("ovr.preset_manual");
    o.textContent = (o.value === ovrLiveSel() ? "● " : "") + base;
  }
}

function renderPresetBar(forceSel) {
  const sel = ovrEl("ovr-preset");
  const cur = forceSel !== undefined ? forceSel : sel.value;  // 刷新后尽量保持选中
  sel.textContent = "";
  const names = Object.keys(ovrPresets.presets).sort((a, b) => a.localeCompare(b));
  const di = names.indexOf(OVR_DEFAULT_PRESET);
  if (di > 0) { names.splice(di, 1); names.unshift(OVR_DEFAULT_PRESET); }  // 默认置顶
  // 生效表不属于任何方案：放一个"手动设置"项在最前，代表当前生效的手动内容
  if (!ovrPresets.active) names.unshift("");
  for (const n of names) {
    const o = document.createElement("option");
    o.value = n;
    o.textContent = n ? presetDisplayName(n) : t("ovr.preset_manual");
    sel.appendChild(o);
  }
  sel.value = names.includes(cur) ? cur : ovrLiveSel();
  ovrPresetPrevSel = sel.value;
  syncPresetButtons();
}

// selLive：刷新后把选中项切到生效项（表单刚载入的是生效表时用，保证选单与表单内容一致）
async function loadPresets(quiet, selLive) {
  try {
    const j = await getJSON("/admin/presets");
    ovrPresets = { presets: j.presets || {}, active: j.active || null };
    renderPresetBar(selLive ? ovrLiveSel() : undefined);
    if (!quiet) ovrHideErr();
  } catch (e) {
    if (!quiet) ovrShowErr(fmtMsg("ovr.e_read", { m: e.message }));
  }
}

// 方案写操作共用的 POST：鉴权与报错处理和 postSample 一致。失败返回 null。
async function postPreset(url, body) {
  const headers = { "Content-Type": "application/json" };
  const key = ovrEl("ovr-key").value.trim();
  if (key) headers["X-Admin-Key"] = key;
  let r, j = null;
  try {
    r = await fetch(url, { method: "POST", headers, body: JSON.stringify(body) });
    try { j = await r.json(); } catch (e) { /* 非 JSON 按状态码报错 */ }
  } catch (e) {
    ovrShowErr(fmtMsg("ovr.e_save", { m: e.message }));
    return null;
  }
  if (!r.ok) {
    if (r.status === 401) ovrEl("ovr-key").classList.remove("hidden");
    const m = (j && j.error && (j.error.message || j.error.type)) || fmtMsg("ovr.e_http", { s: r.status });
    ovrShowErr(fmtMsg("ovr.e_save", { m }));
    return null;
  }
  return j;
}

// 写操作成功后的统一收尾：刷新方案条，报状态；持久化失败追加提示。
// 另存为：选中新方案（表单即其内容）；删除：选中项没了，表单回到生效表。
function presetDone(j, statusKey, name) {
  ovrPresets = { presets: j.presets || {}, active: j.active || null };
  const keep = ovrPresets.presets[name] ? name : undefined;
  renderPresetBar(keep !== undefined ? keep : ovrLiveSel());
  if (keep === undefined) fillSampleTable((ovrLastState && ovrLastState.overrides) || {});
  ovrDirty = false;
  ovrHideErr();
  ovrSetStatus(fmtMsg(statusKey, { n: name }));
  if (!j.saved) ovrShowErr(fmtMsg("ovr.e_persist", { m: j.save_error || "?" }));
}

// 选中方案 = 预览：只把方案内容填进表单，不发请求、不生效；
// 用户看过内容后点「应用方案」才生效。纯预览不算未保存修改，
// 连续切换方案不弹确认；预览后再手动改过，切走时才确认丢弃。
ovrEl("ovr-preset").addEventListener("change", () => {
  const sel = ovrEl("ovr-preset");
  const name = sel.value;
  ovrUserPick++;
  if (name === ovrPresetPrevSel) { syncPresetButtons(); return; }
  if (ovrDirty && !confirm(t("ovr.confirm_reload"))) {
    sel.value = ovrPresetPrevSel;
    syncPresetButtons();
    return;
  }
  // "手动设置" = 回到当前生效表；方案 = 预览其内容
  fillSampleTable(name ? (ovrPresets.presets[name] || {}) : ((ovrLastState && ovrLastState.overrides) || {}));
  ovrDirty = false;
  ovrPresetPrevSel = name;
  syncPresetButtons();
  ovrHideErr();
  if (name && name !== ovrLiveSel()) ovrSetStatus(fmtMsg("ovr.preset_preview", { n: presetDisplayName(name) }));
  else ovrSetStatus(t("ovr.s_loaded"));
});

// 应用/保存共用：把表单内容写入选中方案（save:true）并使其生效。
// 表单是选中方案的编辑视图，保存后方案存储与生效表内容一致，
// 之后切走再切回，预览到的就是这次保存的内容。
async function applyPreset(name, table) {
  const j = await postPreset("/admin/presets/apply", { name, table, save: true });
  if (!j) return;
  ovrPresets = { presets: j.presets || {}, active: j.active || null };
  if (j.applied) fillSample(j.applied);  // 表单回到刚生效的内容
  renderPresetBar(ovrPresets.presets[name] ? name : ovrLiveSel());
  ovrHideErr();
  ovrSetStatus(fmtMsg("ovr.preset_applied", { n: presetDisplayName(name) }));
  if (!j.saved) ovrShowErr(fmtMsg("ovr.e_persist", { m: j.save_error || "?" }));
}

ovrEl("ovr-preset-save").addEventListener("click", async () => {
  let table;
  try { table = getSample(); } catch (e) { ovrShowErr(e.message); return; }
  const name = (prompt(t("ovr.preset_name_ph"), ovrEl("ovr-preset").value || "") || "").trim();
  if (!name) return;
  if (ovrPresets.presets[name] &&
      !confirm(fmtMsg("ovr.preset_confirm_overwrite", { n: presetDisplayName(name) }))) return;
  const j = await postPreset("/admin/presets", { name, table });
  if (!j) return;
  presetDone(j, "ovr.preset_saved", name);
});

ovrEl("ovr-preset-del").addEventListener("click", async () => {
  const name = ovrEl("ovr-preset").value;
  if (!name) return;
  if (!confirm(fmtMsg("ovr.preset_confirm_del", { n: name }))) return;
  const j = await postPreset("/admin/presets/delete", { name });
  if (!j) return;
  presetDone(j, "ovr.preset_deleted", name);
});

function enterSample() {
  if (!ovrBuilt) buildSampleTable();
  syncSampleLang();
  loadSample();
  loadPresets();
}

// ---------------- 用量 ----------------

let usageAgg = [];  // [{day, requests, prompt, cached, gen}]，图表重绘用
let usageGeom = null;  // 最近一次绘制的绘图区几何，鼠标悬浮命中用
let usageTipDay = null;  // 当前提示框对应的日期对象，避免每次 mousemove 重建 DOM
const usageCache = { days: 0, buckets: [], fetchedAt: 0 };

async function loadUsage(force) {
  const days = Number(document.getElementById("usage-range").value);
  if (!force && usageCache.days === days && usageCache.buckets.length &&
      Date.now() - usageCache.fetchedAt < 30000) return;
  const to = Date.now();
  const from = to - days * 86400000;
  const j = await getJSON("/reqstat/usage?from_ms=" + from + "&to_ms=" + to);
  usageCache.days = days;
  usageCache.buckets = j.buckets || [];
  usageCache.fetchedAt = Date.now();
}

async function enterUsage() {
  try {
    await loadUsage(false);
    renderUsage();
  } catch (e) { stampErr(document.getElementById("usage-stamp"), e); }
}
document.getElementById("usage-refresh").addEventListener("click", async () => {
  try { await loadUsage(true); renderUsage(); } catch (e) { stampErr(document.getElementById("usage-stamp"), e); }
});
document.getElementById("usage-range").addEventListener("change", async () => {
  try { await loadUsage(false); renderUsage(); } catch (e) { stampErr(document.getElementById("usage-stamp"), e); }
});

function renderUsage() {
  const byDay = new Map();
  const tot = { requests: 0, prompt: 0, cached: 0, gen: 0 };
  for (const b of usageCache.buckets) {
    const d = fmtDay(b.ts_ms);
    if (!byDay.has(d)) byDay.set(d, { day: d, requests: 0, prompt: 0, cached: 0, gen: 0 });
    const g = byDay.get(d);
    g.requests += b.requests; g.prompt += b.input_tokens;
    g.cached += b.cached_tokens; g.gen += b.output_tokens;
    tot.requests += b.requests; tot.prompt += b.input_tokens;
    tot.cached += b.cached_tokens; tot.gen += b.output_tokens;
  }
  usageAgg = [...byDay.values()].sort((a, b) => a.day < b.day ? -1 : 1);

  const totals = document.getElementById("usage-totals");
  totals.textContent = "";
  for (const [label, v] of [[t("common.requests"), tot.requests],
      [t("usage.prompt_tokens"), tot.prompt],
      [t("usage.cached"), tot.cached], [t("usage.output_tokens"), tot.gen]]) {
    const it = document.createElement("div");
    it.className = "total-item";
    const b = document.createElement("b"); b.textContent = fmtInt(v);
    const s = document.createElement("span"); s.textContent = label;
    it.append(b, s);
    totals.appendChild(it);
  }

  drawUsageChart();
  stampNow(document.getElementById("usage-stamp"));
  const note = document.getElementById("usage-note");
  note.textContent = note.title = t("usage.note");
}

function drawUsageChart() {
  usageGeom = null;
  hideUsageTip();
  const cv = document.getElementById("usage-chart");
  if (document.getElementById("page-usage").classList.contains("hidden")) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;  // 画布尺寸跟随 .chart-box（撑满屏幕剩余高度）
  if (!W || !H) return;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const css = getComputedStyle(document.documentElement);
  const cPrompt = css.getPropertyValue("--chart-prompt").trim();
  const cGen = css.getPropertyValue("--chart-gen").trim();
  const cGrid = css.getPropertyValue("--border").trim();
  const cText = css.getPropertyValue("--text-muted").trim();
  const cTrack = css.getPropertyValue("--bg-raised").trim();
  // 皮肤可选：--chart-font-family（默认 system-ui）、--chart-grid-dash（如 "3 3"，默认实线）
  const fam = css.getPropertyValue("--chart-font-family").trim() || "system-ui";
  const dash = css.getPropertyValue("--chart-grid-dash").trim().split(/\s+/).filter(Boolean).map(Number);
  g.clearRect(0, 0, W, H);
  if (!usageAgg.length) {
    g.fillStyle = cText; g.font = "13px " + fam;
    g.fillText(t("usage.empty"), 20, 30);
    return;
  }
  const ML = 56, MR = 12, MT = 10, MB = 24;
  const pw = W - ML - MR, ph = H - MT - MB;
  const maxV = Math.max(...usageAgg.map((d) => d.prompt + d.gen)) || 1;
  const nice = niceCeil(maxV);
  g.strokeStyle = cGrid; g.fillStyle = cText; g.font = "11px " + fam;
  g.lineWidth = 1;
  g.setLineDash(dash);
  for (let i = 0; i <= 4; i++) {
    const v = nice * i / 4;
    const y = MT + ph - ph * i / 4;
    g.beginPath(); g.moveTo(ML, y); g.lineTo(W - MR, y); g.stroke();
    g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText(compactNum(v), ML - 6, y);
  }
  g.setLineDash([]);
  const n = usageAgg.length;
  const slot = pw / n;
  const bw = Math.min(46, slot * 0.62);
  const labelEvery = n > 15 ? Math.ceil(n / 10) : 1;
  usageAgg.forEach((d, i) => {
    const x = ML + slot * i + (slot - bw) / 2;
    const hp = (d.prompt / nice) * ph;
    const hg = (d.gen / nice) * ph;
    g.fillStyle = cPrompt; g.fillRect(x, MT + ph - hp, bw, hp);
    g.fillStyle = cGen; g.fillRect(x, MT + ph - hp - hg, bw, hg);
    if (i % labelEvery === 0) {
      g.fillStyle = cText; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText(d.day.slice(5), x + bw / 2, MT + ph + 6);
    }
  });
  usageGeom = { ML, MT, pw, ph, slot, bw, n };
}
function niceCeil(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

function hideUsageTip() {
  usageTipDay = null;
  const tip = document.getElementById("usage-tip");
  if (tip) tip.classList.add("hidden");
}

// 悬浮命中按整天列（slot）计算：小柱子也容易指到；绘图区之外隐藏提示。
function usageTipAt(ev) {
  const cv = document.getElementById("usage-chart");
  const box = cv.parentElement;
  const br = box.getBoundingClientRect();
  const x = ev.clientX - br.left, y = ev.clientY - br.top;
  if (!usageGeom || x < usageGeom.ML || x >= usageGeom.ML + usageGeom.pw ||
      y < usageGeom.MT || y > usageGeom.MT + usageGeom.ph) {
    hideUsageTip();
    return;
  }
  const i = Math.min(usageGeom.n - 1,
    Math.max(0, Math.floor((x - usageGeom.ML) / usageGeom.slot)));
  const d = usageAgg[i];
  if (!d) { hideUsageTip(); return; }

  const tip = document.getElementById("usage-tip");
  if (usageTipDay !== d) {
    usageTipDay = d;
    tip.textContent = "";
    const day = document.createElement("div");
    day.className = "tip-day";
    day.textContent = d.day;
    tip.appendChild(day);
    const hit = d.prompt ? Math.round((d.cached * 100) / d.prompt) + "%" : "—";
    for (const [label, value] of [
      [t("common.requests"), fmtInt(d.requests)],
      [t("usage.prompt_tokens"), fmtInt(d.prompt)],
      [t("usage.cached"), fmtInt(d.cached) + " (" + hit + ")"],
      [t("usage.output_tokens"), fmtInt(d.gen)],
      [t("usage.total_tokens"), fmtInt(d.prompt + d.gen)],
    ]) {
      const row = document.createElement("div");
      row.className = "tip-row";
      const l = document.createElement("span");
      l.textContent = label;
      const v = document.createElement("b");
      v.textContent = value;
      row.append(l, v);
      tip.appendChild(row);
    }
  }
  tip.classList.remove("hidden");
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let left = x + 16, top = y + 16;
  if (left + tw > br.width - 6) left = x - tw - 16;
  if (left < 6) left = 6;
  if (top + th > br.height - 6) top = y - th - 16;
  if (top < 6) top = 6;
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}
document.getElementById("usage-chart").addEventListener("mousemove", usageTipAt);
document.getElementById("usage-chart").addEventListener("mouseleave", hideUsageTip);
// 图表盒子随窗口/布局伸缩（含切页时从隐藏变可见），观察盒子本身而不是 window
let resizeT = null;
new ResizeObserver(() => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => { if (currentPage === "usage") drawUsageChart(); }, 100);
}).observe(document.querySelector("#page-usage .chart-box"));

// ---------------- 请求 ----------------
// 无筛选条件时：/reqstat/page 服务端分页，按服务端 total 翻阅全部历史。
// 设了日期/finish/drafter 筛选时：后端不支持按条件检索，回退到
// /reqstat/tail 最近 1000 条做内存过滤分页（note 里说明口径）。

const reqState = { offset: 0, seq: 0 };
const pageSize = () => Number(document.getElementById("req-size").value);
const filtersActive = () =>
  ["req-from", "req-to", "req-finish", "req-drafter"].some(
    (id) => document.getElementById(id).value);

async function enterRequests() {
  reqState.offset = 0;
  await renderRequests();
}

document.getElementById("req-refresh").addEventListener("click", () => renderRequests(true));
for (const id of ["req-from", "req-to", "req-finish", "req-drafter", "req-size"])
  document.getElementById(id).addEventListener("change", () => { reqState.offset = 0; renderRequests(); });
document.getElementById("req-clear").addEventListener("click", () => {
  for (const id of ["req-from", "req-to", "req-finish", "req-drafter"])
    document.getElementById(id).value = "";
  reqState.offset = 0; renderRequests();
});
document.getElementById("req-prev").addEventListener("click", () => {
  reqState.offset = Math.max(0, reqState.offset - pageSize());
  renderRequests();
});
document.getElementById("req-next").addEventListener("click", () => {
  reqState.offset += pageSize();
  renderRequests();
});

function filteredRequests() {
  const from = document.getElementById("req-from").value;
  const to = document.getElementById("req-to").value;
  const fin = document.getElementById("req-finish").value;
  const dr = document.getElementById("req-drafter").value;
  const t0 = from ? new Date(from + "T00:00:00").getTime() : 0;
  const t1 = to ? new Date(to + "T23:59:59.999").getTime() : Infinity;
  return reqCache.records.filter((r) =>
    r.ts_ms >= t0 && r.ts_ms <= t1 &&
    (!fin || r.finish === fin) && (!dr || r.drafter === dr));
}

// 接受率：草稿头（MTP）与 ngram（prompt lookup）分开算，"MTP / ngram"。
// 旧记录（11-10 前写入）不区分时退回合计值，标 "合计"。
const pct1 = (v) => (v * 100).toFixed(1) + "%";
function acceptCell(r) {
  if (r.acceptance == null) return "—";
  if (r.mtp_acceptance === undefined || (r.mtp_proposed == null && r.ngram_proposed == null))
    return pct1(r.acceptance) + " " + t("req.accept_all");
  const m = r.mtp_proposed > 0 ? pct1(r.mtp_acceptance) : "—";
  const n = r.ngram_proposed > 0 ? pct1(r.ngram_acceptance) : "—";
  return m + " / " + n;
}
function acceptTitle(r) {
  if (r.acceptance == null) return "";
  const parts = [];
  if (r.mtp_proposed != null)
    parts.push("MTP " + fmtInt(r.mtp_accepted) + "/" + fmtInt(r.mtp_proposed));
  if (r.ngram_proposed != null)
    parts.push("ngram " + fmtInt(r.ngram_accepted) + "/" + fmtInt(r.ngram_proposed) +
               " (" + fmtInt(r.ngram_rounds) + " " + t("req.accept_rounds") + ")");
  parts.push(t("req.accept_all") + " " + pct1(r.acceptance) + " (" +
             fmtInt(Math.max(0, r.commit - r.rounds)) + "/" + fmtInt(r.proposed) + ")");
  return parts.join(" · ");
}

// 并发：生成开始→峰值→结束时的在途请求数（含自身），三者相同只显示一个数。
function concCell(r) {
  if (r.conc_peak == null) return "—";
  if (r.conc_start === r.conc_peak && r.conc_peak === r.conc_end) return String(r.conc_peak);
  return r.conc_start + "→" + r.conc_peak + "→" + r.conc_end;
}

function fillRequestRows(rows) {
  const tbody = document.querySelector("#req-table tbody");
  tbody.textContent = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    const prefillCache = fmtInt(r.uncached_tokens) + " / " + fmtInt(r.cached_tokens);
    const cells = [
      fmtTime(r.ts_ms), fmtInt(r.prompt_tokens), prefillCache,
      fmtInt(r.output_tokens), fmtMs(r.ttft_ms),
      tokPerS(r.uncached_tokens, r.prefill_ms),
      tokPerS(r.output_tokens, r.decode_ms),
      r.drafter, r.finish,
      acceptCell(r), concCell(r),
    ];
    cells.forEach((v, i) => {
      const td = document.createElement("td");
      if (i > 0 && i !== 8 && i !== 9) td.className = "r";
      td.textContent = String(v);
      if (i === 2) td.title = t("req.uncached") + " " + fmtInt(r.uncached_tokens) +
                              "\n" + t("req.cache") + " " + fmtInt(r.cached_tokens);
      if (i === 9) td.title = acceptTitle(r);
      if (i === 10 && r.conc_peak != null) td.title = t("req.conc_title");
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  // 表头 decode tok/s 均值：当前页显示行，口径与 /reqstat/summary 一致（Σoutput ÷ Σdecode 时间）
  let outTok = 0, decMs = 0;
  for (const r of rows) {
    if (r.decode_ms > 0 && r.output_tokens > 0) { outTok += r.output_tokens; decMs += r.decode_ms; }
  }
  document.getElementById("req-avg-decode").textContent = decMs > 0
    ? "(" + t("req.avg") + " " + fmtInt(Math.round((outTok * 1000) / decMs)) + ")"
    : "";
}

async function renderRequests(force) {
  const size = pageSize();
  const stamp = document.getElementById("req-stamp");
  const note = document.getElementById("req-note");
  try {
    let rows = [], total = 0, pages = 1;
    if (filtersActive()) {
      await loadReqstat(force);
      const all = filteredRequests();  // reqCache 已按新→旧排序
      total = all.length;
      pages = Math.max(1, Math.ceil(total / size));
      if (reqState.offset >= total) reqState.offset = (pages - 1) * size;
      rows = all.slice(reqState.offset, reqState.offset + size);
      note.textContent = note.title = t("req.note_filtered");
    } else {
      for (let attempt = 0; attempt < 2; attempt++) {
        const seq = ++reqState.seq;
        const j = await getJSON("/reqstat/page?offset=" + reqState.offset + "&limit=" + size);
        if (seq !== reqState.seq) return;  // 已发出更新的请求，丢弃过期响应
        total = j.total || 0;
        pages = Math.max(1, Math.ceil(total / size));
        const maxOff = (pages - 1) * size;
        if (reqState.offset > maxOff) { reqState.offset = maxOff; continue; }
        rows = (j.records || []).slice().reverse();  // 服务端页内 oldest-first，表格新→旧
        break;
      }
      note.textContent = note.title = t("req.note_server");
    }
    fillRequestRows(rows);
    const page = Math.floor(reqState.offset / size) + 1;
    document.getElementById("req-pageinfo").textContent = LANG === "zh"
      ? "第 " + page + " / " + pages + " 页 · 共 " + fmtInt(total) + " 条"
      : "Page " + page + " / " + pages + " · " + fmtInt(total) + " records";
    document.getElementById("req-prev").disabled = reqState.offset <= 0;
    document.getElementById("req-next").disabled = reqState.offset >= (pages - 1) * size;
    stampNow(stamp);
  } catch (e) { stampErr(stamp, e); }
}

// ---------------- 引擎 / 设置（service.conf + 启停） ----------------
// 数据源：GET/POST /admin/config（受管键与托盘面板相同）、
// GET /admin/files（工作空间内的受限目录浏览，权重路径键的"浏览"弹窗数据）、
// GET /admin/engine/status、POST /admin/engine/start|stop（仅 Windows）。
// Linux 上隐藏启停按钮、显示提示，只保留配置编辑（保存后下次启动生效）。

const CFG_GROUPS = [
  { title: "cfg.grp_weights", keys: ["MODEL_FILE", "NGRAM_FILE", "OVERLAY_FILE",
      "MTP_FILE", "VISION_FILE", "GGUF_FILE", "GGUF_MTP_FILE", "GGUF_VISION_FILE",
      "CVEC", "CVEC_MODE", "CVEC_SCALE", "CVEC_LAYERS", "TOKENIZER_DIR"] },
  { title: "cfg.grp_ctx", keys: ["MAX_CONTEXT", "PARALLEL", "KV_POOL_TOKENS", "KV_PAGED",
      "PREFILL_CHUNK", "QSA_INDEXER_BUDGET", "ROPE_FACTOR", "KVSNAP_MAX_GB", "AFFINITY"] },
  { title: "cfg.grp_net", keys: ["ENGINE_HOST", "ENGINE_PORT", "API_HOST", "API_PORT"] },
];
// 权重组键带"浏览"弹窗（数据来自 /admin/files，仍可手输）：
// TOKENIZER_DIR 选目录，其余选文件。
// 权重组里真正带"浏览"弹窗的键（CVEC_MODE/SCALE/LAYERS 不是路径）。
const CFG_FILE_KEYS = new Set(CFG_GROUPS[0].keys.filter(
  (k) => !["CVEC_MODE", "CVEC_SCALE", "CVEC_LAYERS"].includes(k)));
// 权重版本 → 该版本相关的权重键（与旧托盘面板语义一致；TOKENIZER_DIR 各版本通用）。
// V1：n-gram 内嵌主权重（保存时 NGRAM_FILE 由服务端固定为 $MODEL_FILE）；
// V2：独立 n-gram 文件（OVERLAY_FILE 由服务端置空）；GGUF：只有 GGUF_* 三键。
const CFG_VER_KEYS = {
  v1: ["MODEL_FILE", "OVERLAY_FILE", "MTP_FILE", "VISION_FILE"],
  v2: ["MODEL_FILE", "NGRAM_FILE", "MTP_FILE", "VISION_FILE"],
  gguf: ["GGUF_FILE", "GGUF_MTP_FILE", "GGUF_VISION_FILE"],
};
const CFG_VER_IDS = ["v1", "v2", "gguf"];

const engEl = (id) => document.getElementById(id);
let cfgBuilt = false, cfgDirty = false, engTimer = null, engLastStatus = null;
let cfgVer = "v1";     // 当前选中的权重版本（GET /admin/config 的 weights_ver）
const cfgInputs = {};  // key -> input/select
// 控制向量与权重版本无关（三种格式通用），始终显示在权重组、始终参与保存。
const CFG_CVEC_KEYS = ["CVEC", "CVEC_MODE", "CVEC_SCALE", "CVEC_LAYERS"];
const cfgRangeSync = {};  // key -> () => void：双端滑条从 cfgInputs[key].value 重绘
const cfgBadges = {};  // key -> env 覆盖徽章
const cfgRows = {};    // key -> 行元素（权重版本切换时隐藏无关行）

function engSetCfgStatus(base) {
  engEl("cfg-status").textContent = base + " " +
    new Date().toLocaleTimeString(locale(), { hour12: false });
}
function engShowErr(id, msg) { const e = engEl(id); e.textContent = msg; e.classList.remove("hidden"); }
function engHideErr(id) { engEl(id).classList.add("hidden"); }

function buildCfgForm() {
  const form = engEl("cfg-form");
  form.textContent = "";
  for (const g of CFG_GROUPS) {
    const h = document.createElement("h3");
    h.className = "cfg-group-title";
    h.dataset.i18n = g.title;
    h.textContent = t(g.title);
    if (g.title === "cfg.grp_weights") {
      // 版本选择行：切换后只显示该版本相关的权重键（见 applyWeightsVer）
      const vrow = document.createElement("div");
      vrow.className = "cfg-row cfg-ver-row";
      const vlab = document.createElement("label");
      vlab.htmlFor = "cfg-weights-ver";
      vlab.textContent = t("cfg.weights_ver");
      const sel = document.createElement("select");
      sel.id = "cfg-weights-ver";
      for (const v of CFG_VER_IDS) {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = t("cfg.ver_" + v);
        sel.appendChild(o);
      }
      sel.value = cfgVer;
      sel.addEventListener("change", () => {
        cfgVer = sel.value;
        applyWeightsVer();
        markCfgDirty();
      });
      vrow.append(vlab, sel);
      form.append(h, vrow);
    } else {
      form.appendChild(h);
    }
    const rows = document.createElement("div");
    rows.className = "cfg-rows";
    for (const key of g.keys) {
      const row = document.createElement("div");
      row.className = "cfg-row";
      const lab = document.createElement("label");
      const badge = document.createElement("span");
      badge.className = "cfg-env-badge hidden";
      badge.textContent = t("cfg.env_badge");
      let inp;
      if (key === "KV_PAGED") {
        inp = document.createElement("select");
        for (const [v, k] of [["1", "ovr.bool_on"], ["0", "ovr.bool_off"]]) {
          const o = document.createElement("option");
          o.value = v;
          o.textContent = t(k);
          inp.appendChild(o);
        }
      } else if (key === "CVEC_MODE") {
        // 控制向量模式（docs/CVEC.md）：project 投影消融 / add 加法引导
        inp = document.createElement("select");
        for (const [v, k] of [["project", "cfg.cvec_project"], ["add", "cfg.cvec_add"]]) {
          const o = document.createElement("option");
          o.value = v;
          o.textContent = t(k);
          inp.appendChild(o);
        }
      } else if (key === "CVEC_LAYERS") {
        // 双端区间滑条：值仍以 "lo hi" 字符串保存（cfgInputs 里是隐藏 input）。
        const MN = 1, MX = 47;
        const hid = document.createElement("input");
        hid.type = "hidden";
        inp = hid;
        const pct = (x) => ((x - MN) / (MX - MN)) * 100;
        const wrap = document.createElement("div");
        wrap.style.cssText = "position:relative;height:26px;width:100%;min-width:160px";
        const rail = document.createElement("div");
        rail.style.cssText = "position:absolute;left:8px;right:8px;top:11px;height:4px;" +
          "border-radius:2px;background:var(--line2, #6b7793)";
        const fill = document.createElement("div");
        fill.style.cssText = "position:absolute;top:0;bottom:0;border-radius:2px;" +
          "background:var(--accent, #7aa2f0)";
        const mk = (v) => {
          const r = document.createElement("input");
          r.type = "range"; r.min = MN; r.max = MX; r.step = 1; r.value = v;
          r.style.cssText = "position:absolute;left:0;right:0;top:0;width:100%;height:26px;" +
            "margin:0;background:transparent;pointer-events:none;-webkit-appearance:none;" +
            "appearance:none";
          return r;
        };
        const inLo = mk(4), inHi = mk(44);
        const val = document.createElement("span");
        val.style.cssText = "font-size:12px;color:var(--ink-mid, #9aa6c0);margin-left:6px";
        // 拇指可拖、轨道不拦截：Webkit 需要给 ::-webkit-slider-thumb 开 pointer-events，
        // 这里用容器注入一段样式（id 去重）。
        if (!document.getElementById("cfg-range-style")) {
          const st = document.createElement("style");
          st.id = "cfg-range-style";
          st.textContent =
            ".cfg-range input[type=range]::-webkit-slider-runnable-track{background:transparent;height:26px}" +
            ".cfg-range input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;pointer-events:auto;" +
            "width:16px;height:16px;margin-top:5px;border-radius:50%;background:var(--accent,#7aa2f0);" +
            "border:2px solid #0b1020;cursor:pointer}" +
            ".cfg-range input[type=range]::-moz-range-track{background:transparent;height:26px}" +
            ".cfg-range input[type=range]::-moz-range-thumb{pointer-events:auto;width:14px;height:14px;" +
            "border-radius:50%;background:var(--accent,#7aa2f0);border:2px solid #0b1020;cursor:pointer}" +
            ".cfg-range input[type=range]:disabled::-webkit-slider-thumb{background:#6b7793;cursor:default}";
          document.head.appendChild(st);
        }
        wrap.classList.add("cfg-range");
        const parse = (v) => {
          const q = String(v || "").trim().split(/[\s,]+/).map(Number);
          let lo = q[0], hi = q[1];
          if (!(lo >= MN && lo <= MX)) lo = 4;
          if (!(hi >= MN && hi <= MX)) hi = 44;
          if (lo > hi) { const x = lo; lo = hi; hi = x; }
          return [lo, hi];
        };
        const paint = (lo, hi) => {
          fill.style.left = pct(lo) + "%";
          fill.style.width = (pct(hi) - pct(lo)) + "%";
          val.textContent = lo + " – " + hi;
          // 低端过中线后置顶，保证两端在重叠区间内都还能抓到
          const loFront = pct(lo) > 50;
          inLo.style.zIndex = loFront ? 3 : 2;
          inHi.style.zIndex = loFront ? 2 : 3;
        };
        const commit = (lo, hi) => {
          paint(lo, hi);
          hid.value = lo + " " + hi;
          markCfgDirty();
        };
        inLo.addEventListener("input", () => {
          const lo = Math.min(+inLo.value, +inHi.value);
          inLo.value = lo; paint(lo, +inHi.value);
        });
        inHi.addEventListener("input", () => {
          const hi = Math.max(+inHi.value, +inLo.value);
          inHi.value = hi; paint(+inLo.value, hi);
        });
        inLo.addEventListener("change", () => commit(+inLo.value, +inHi.value));
        inHi.addEventListener("change", () => commit(+inLo.value, +inHi.value));
        cfgRangeSync[key] = () => {
          const [lo, hi] = parse(hid.value);
          inLo.value = lo; inHi.value = hi; paint(lo, hi);
          inLo.disabled = inHi.disabled = hid.disabled;
        };
        rail.append(fill);
        wrap.append(rail, inLo, inHi);
        row.classList.add("cfg-row-range");
        inp.dataset.rangeWrap = "1";
        row._rangeNodes = { wrap, val };
      } else if (key === "AFFINITY") {
        // 三态：不限制 / CCD 0 / CCD 1（落盘值 "" / "lower-half" / "upper-half"）
        inp = document.createElement("select");
        for (const [v, k] of [["", "cfg.aff_off"], ["lower-half", "cfg.aff_ccd0"],
                              ["upper-half", "cfg.aff_ccd1"]]) {
          const o = document.createElement("option");
          o.value = v;
          o.textContent = t(k);
          inp.appendChild(o);
        }
      } else {
        inp = document.createElement("input");
        inp.type = "text";
        inp.spellcheck = false;
      }
      if (CFG_FILE_KEYS.has(key)) inp.placeholder = t("cfg.pick_ph");
      inp.id = "cfg-" + key;
      lab.htmlFor = inp.id;
      lab.append(key, badge);
      inp.addEventListener("input", markCfgDirty);
      inp.addEventListener("change", markCfgDirty);
      if (CFG_FILE_KEYS.has(key)) {
        // 权重路径键：输入框 + "浏览"按钮（弹窗列项目根目录条目，点选填入）
        const wrap = document.createElement("div");
        wrap.className = "cfg-file-row";
        const browse = document.createElement("button");
        browse.type = "button";
        browse.className = "btn cfg-browse";
        browse.textContent = t("cfg.browse");
        browse.addEventListener("click", () => openFilePicker(key));
        wrap.append(inp, browse);
        row.append(lab, wrap);
      } else if (row._rangeNodes) {
        row.append(lab, row._rangeNodes.wrap, row._rangeNodes.val);
        delete row._rangeNodes;
      } else {
        row.append(lab, inp);
      }
      rows.appendChild(row);
      cfgInputs[key] = inp;
      cfgBadges[key] = badge;
      cfgRows[key] = row;
    }
    form.appendChild(rows);
    if (g.title === "cfg.grp_weights") applyWeightsVer();
  }
  cfgBuilt = true;
}

function markCfgDirty() {
  cfgDirty = true;
  engEl("cfg-status").textContent = t("cfg.s_dirty");
}

// 按权重版本显示/隐藏权重键行（TOKENIZER_DIR 各版本通用）。
function applyWeightsVer() {
  // 控制向量与权重版本无关（三种格式通用），始终显示在权重组。
  const vis = new Set([...(CFG_VER_KEYS[cfgVer] || []), "TOKENIZER_DIR", ...CFG_CVEC_KEYS]);
  for (const key of CFG_FILE_KEYS)
    if (cfgRows[key]) cfgRows[key].classList.toggle("hidden", !vis.has(key));
}

// ---------------- 文件选择弹窗 ----------------
// 数据来自 GET /admin/files?path=...：服务端把 path 限制在 conf 根目录（项目根）
// 之内（拒绝绝对路径与 ".."，符号链接解析后越界同样 400）。目录可逐层进入；
// TOKENIZER_DIR 用"选择此目录"按钮选定当前目录，其余权重键点文件即选定。

let fpickKey = null;   // 正在为哪个配置键选文件（null = 弹窗关闭）
let fpickPath = "";    // 当前浏览的相对路径（"" = 项目根）
let fpickData = null;  // 当前目录的 /admin/files 响应

const fpickJoin = (base, name) => (base ? base + "/" + name : name);

async function fpickFetch() {
  fpickData = null;
  renderFilePicker();
  try {
    fpickData = await getJSON("/admin/files" +
      (fpickPath ? "?path=" + encodeURIComponent(fpickPath) : ""));
  } catch (e) {
    if (fpickPath) {
      // 起始目录不存在（如配置指向 ./models 而服务器上没有）：回根目录重来
      fpickPath = "";
      return fpickFetch();
    }
    const list = engEl("fpick-list");
    list.textContent = "";
    const p = document.createElement("p");
    p.className = "note form-err fpick-empty";
    p.textContent = fmtMsg("cfg.e_files", { m: e.message });
    list.appendChild(p);
    return;
  }
  renderFilePicker();
}

function renderFilePicker() {
  const list = engEl("fpick-list");
  list.textContent = "";
  const dirMode = fpickKey === "TOKENIZER_DIR";
  engEl("fpick-here").classList.toggle("hidden", !dirMode);
  engEl("fpick-here").disabled = !fpickPath;
  engEl("fpick-foot").textContent =
    ((fpickData && fpickData.root) || "") + (fpickPath ? "/" + fpickPath : "");
  const addRow = (label, meta, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "fpick-item";
    const name = document.createElement("span");
    name.className = "fpick-name";
    name.textContent = label;
    const m = document.createElement("span");
    m.className = "fpick-meta";
    m.textContent = meta;
    b.append(name, m);
    b.addEventListener("click", onClick);
    list.appendChild(b);
  };
  if (!fpickData) {
    const p = document.createElement("p");
    p.className = "muted small fpick-empty";
    p.textContent = t("common.loading");
    list.appendChild(p);
    return;
  }
  if (fpickPath) {
    addRow("../", t("cfg.up"), () => {
      fpickPath = fpickPath.slice(0, fpickPath.lastIndexOf("/"));
      fpickFetch();
    });
  }
  const dirs = fpickData.dirs || [];
  const files = fpickData.files || [];
  if (!dirs.length && (dirMode || !files.length)) {
    const p = document.createElement("p");
    p.className = "muted small fpick-empty";
    p.textContent = t("cfg.pick_empty");
    list.appendChild(p);
  }
  for (const e of dirs) {
    addRow(e.name + "/", t("cfg.dir_tag"), () => {
      fpickPath = fpickJoin(fpickPath, e.name);
      fpickFetch();
    });
  }
  if (!dirMode) {
    for (const e of files) {
      addRow(e.name, fmtBytes(e.size) + (e.mtime ? " · " + fmtTime(e.mtime * 1000) : ""),
        () => {
          cfgInputs[fpickKey].value = fpickJoin(fpickPath, e.name);
          markCfgDirty();
          closeFilePicker();
        });
    }
  }
}

function openFilePicker(key) {
  fpickKey = key;
  // 从输入框现有值推断起始目录：规范掉 ./ 与前导/尾随斜杠；
  // 含 ".." 的值不信任，回根目录；目录不存在时由 fpickFetch 回退根目录。
  const v = (cfgInputs[key].value || "").trim().replace(/\\/g, "/");
  let dir = v.includes("/") ? v.slice(0, v.lastIndexOf("/")) : "";
  dir = dir.replace(/^(\.\/+)+/, "").replace(/^\/+/, "").replace(/\/+$/, "");
  fpickPath = dir.includes("..") ? "" : dir;
  engEl("fpick-title").textContent = key;
  engEl("fpick").classList.remove("hidden");
  fpickFetch();
}

function closeFilePicker() {
  fpickKey = null;
  engEl("fpick").classList.add("hidden");
}

engEl("fpick-close").addEventListener("click", closeFilePicker);
engEl("fpick-refresh").addEventListener("click", fpickFetch);
engEl("fpick-here").addEventListener("click", () => {
  if (fpickKey && fpickPath) {
    cfgInputs[fpickKey].value = fpickPath;
    markCfgDirty();
  }
  closeFilePicker();
});
engEl("fpick").addEventListener("click", (e) => {
  if (e.target.id === "fpick") closeFilePicker();  // 点遮罩空白处关闭
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && fpickKey) closeFilePicker();
});

async function loadConfig() {
  try {
    const j = await getJSON("/admin/config");
    for (const key of Object.keys(cfgInputs)) {
      const inp = cfgInputs[key];
      let val = (j.values && j.values[key]) || "";
      // 手写 mask 延续 PR 的兼容行为，归为 CCD 1；UI 写入的 lower-half 保留为 CCD 0
      if (key === "AFFINITY") val = val === "lower-half" ? "lower-half" : val ? "upper-half" : "";
      inp.value = val;
      const envOvr = (j.env_overridden || []).includes(key);
      inp.disabled = envOvr;
      cfgBadges[key].classList.toggle("hidden", !envOvr);
    }
    for (const k of Object.keys(cfgRangeSync)) cfgRangeSync[k]();
    cfgVer = CFG_VER_KEYS[j.weights_ver] ? j.weights_ver : "v1";
    engEl("cfg-weights-ver").value = cfgVer;
    applyWeightsVer();
    engEl("cfg-key").classList.toggle("hidden", !j.admin_key_required);
    cfgDirty = false;
    engHideErr("cfg-err");
    engSetCfgStatus(t("cfg.s_loaded"));
  } catch (e) {
    engShowErr("cfg-err", fmtMsg("cfg.e_read", { m: e.message }));
  }
}

async function postConfig() {
  const values = {};
  const vis = new Set([...(CFG_VER_KEYS[cfgVer] || []), "TOKENIZER_DIR", ...CFG_CVEC_KEYS]);
  for (const key of Object.keys(cfgInputs)) {
    if (cfgInputs[key].disabled) continue;
    if (CFG_FILE_KEYS.has(key) && !vis.has(key)) continue;  // 非当前版本的权重键不发送
    values[key] = cfgInputs[key].value.trim();
  }
  const headers = { "Content-Type": "application/json" };
  const key = engEl("cfg-key").value.trim();
  if (key) headers["X-Admin-Key"] = key;
  let r, j = null;
  try {
    r = await fetch("/admin/config", { method: "POST", headers,
      body: JSON.stringify({ values, weights_ver: cfgVer }) });
    try { j = await r.json(); } catch (e) { /* 非 JSON 按状态码报错 */ }
  } catch (e) {
    engShowErr("cfg-err", fmtMsg("cfg.e_save", { m: e.message }));
    return;
  }
  if (!r.ok) {
    if (r.status === 401) engEl("cfg-key").classList.remove("hidden");
    const m = (j && j.error && (j.error.message || j.error.type)) ||
      fmtMsg("ovr.e_http", { s: r.status });
    engShowErr("cfg-err", fmtMsg("cfg.e_save", { m }));
    return;
  }
  cfgDirty = false;
  engHideErr("cfg-err");
  if (j.env_overridden && j.env_overridden.length)
    engSetCfgStatus(fmtMsg("cfg.s_saved_env", { k: j.env_overridden.join(", ") }));
  else
    engSetCfgStatus(t("cfg.s_saved"));
}

async function engineAction(action) {
  const headers = {};
  const key = engEl("cfg-key").value.trim();
  if (key) headers["X-Admin-Key"] = key;
  let r, j = null;
  try {
    r = await fetch("/admin/engine/" + action, { method: "POST", headers });
    try { j = await r.json(); } catch (e) { /* 同上 */ }
  } catch (e) {
    engShowErr("eng-err", fmtMsg("eng.e_" + action, { m: e.message }));
    return;
  }
  if (!r.ok) {
    if (r.status === 401) engEl("cfg-key").classList.remove("hidden");
    const m = (j && j.error && (j.error.message || j.error.type)) ||
      fmtMsg("ovr.e_http", { s: r.status });
    engShowErr("eng-err", fmtMsg("eng.e_" + action, { m }));
    return;
  }
  engHideErr("eng-err");
  if (j && j.state) renderEngStatus(j);
  refreshEngineStatus();
}

function renderEngStatus(st) {
  engLastStatus = st;
  const cls = st.state === "running" ? "ok" : st.state === "exited" ? "err"
    : st.state === "starting" ? "busy" : "";
  const stateSpan = document.createElement("span");
  stateSpan.appendChild(pill(t("eng.state_" + st.state), cls));
  if (st.external) {
    const m = document.createElement("span");
    m.className = "muted small";
    m.textContent = " · " + t("eng.external_tag");
    stateSpan.appendChild(m);
  }
  const rows = [[t("eng.status"), stateSpan]];
  if (st.pid) rows.push([t("eng.pid"), String(st.pid)]);
  if (st.state === "exited") rows.push(["exit code", String(st.exit_code)]);
  if (st.log) rows.push([t("eng.log"), st.log]);
  if (st.detail) rows.push(["detail", st.detail]);
  fillKv(engEl("eng-status"), rows);
  const can = !!st.can_control;
  engEl("eng-actions").classList.toggle("hidden", !can);
  engEl("eng-nocontrol").classList.toggle("hidden", can);
  const active = st.state === "running" || st.state === "starting";
  engEl("eng-start").disabled = !can || active;
  engEl("eng-stop").disabled = !can || !active || !!st.external;
}

// 语言切换后重渲染本页的动态文案（徽章/状态 pill/文件下拉标签）
function renderEngineAll() {
  if (!cfgBuilt) return;
  for (const key of Object.keys(cfgBadges)) cfgBadges[key].textContent = t("cfg.env_badge");
  const kv = cfgInputs["KV_PAGED"];
  if (kv) {
    kv.options[0].textContent = t("ovr.bool_on");
    kv.options[1].textContent = t("ovr.bool_off");
  }
  const aff = cfgInputs["AFFINITY"];
  if (aff) {
    aff.options[0].textContent = t("cfg.aff_off");
    aff.options[1].textContent = t("cfg.aff_ccd0");
    aff.options[2].textContent = t("cfg.aff_ccd1");
  }
  for (const key of CFG_FILE_KEYS)
    if (cfgInputs[key]) cfgInputs[key].placeholder = t("cfg.pick_ph");
  for (const b of document.querySelectorAll(".cfg-browse")) b.textContent = t("cfg.browse");
  const wv = engEl("cfg-weights-ver");
  if (wv) for (const o of wv.options) o.textContent = t("cfg.ver_" + o.value);
  if (fpickKey) renderFilePicker();
  if (engLastStatus) renderEngStatus(engLastStatus);
}

async function refreshEngineStatus() {
  try {
    renderEngStatus(await getJSON("/admin/engine/status"));
    stampNow(engEl("eng-stamp"));
  } catch (e) { stampErr(engEl("eng-stamp"), e); }
}

engEl("eng-start").addEventListener("click", () => engineAction("start"));
engEl("eng-stop").addEventListener("click", () => {
  if (confirm(t("eng.confirm_stop"))) engineAction("stop");
});
engEl("cfg-save").addEventListener("click", postConfig);
engEl("cfg-reload").addEventListener("click", () => {
  if (cfgDirty && !confirm(t("cfg.confirm_reload"))) return;
  loadConfig();
});

function enterEngine() {
  if (!cfgBuilt) buildCfgForm();
  loadConfig();
  refreshEngineStatus();
  if (engTimer) clearInterval(engTimer);
  engTimer = setInterval(() => {
    if (currentPage !== "engine" || document.hidden) return;
    refreshEngineStatus();
  }, 2000);
  // 离开页面时停掉轮询
  const stop = () => { if (engTimer) { clearInterval(engTimer); engTimer = null; } };
  const obs = new MutationObserver(() => {
    if (currentPage !== "engine") { stop(); obs.disconnect(); }
  });
  obs.observe(document.getElementById("page-engine"),
    { attributes: true, attributeFilter: ["class"] });
}

// ---------------- 启动 ----------------

buildPunchDeco();
buildFadedDeco();
initStyle();
initTheme();
applyLang();
showPage(location.hash.replace(/^#\/?/, "") || "overview");
