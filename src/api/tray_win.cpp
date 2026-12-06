// tray_win.cpp — 见 tray_win.h。托盘/菜单/气泡/图标逻辑移植自已归档的
// attic/launcher/launch_win.cpp（面板、tee 控制台透传、--check 不移植：
// 配置改在网页 #/engine 完成，日志直接落盘）。
#include "../engine_net.h"  // 须在 windows.h 之前（带来 winsock2）
#include <windows.h>
#include <shellapi.h>
#include <shobjidl.h>  // SetCurrentProcessExplicitAppUserModelID

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "../launch_win_icon.inc"  // kIconIco：托盘图标（tools/pipeline/win_icon.py 生成）
#include "../service_conf.h"
#include "../version.h"
#include "../win_dpi.h"  // PerMonitorV2 / GetDpiForWindow 动态封装
#include "engine_sup.h"
#include "http.h"
#include "tray_win.h"

namespace {

TrayHooks g_hooks;
std::string g_root;       // 项目根（main 已把 CWD 切到 conf 所在目录）
std::string g_base_url;   // 本机控制台地址
bool g_lang_en = false;
bool g_notify = true;     // 系统提示（气泡/toast）总开关，service.conf 可关

#define TR(zh, en) (g_lang_en ? (en) : (zh))

std::wstring to_w(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()),
                                      nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

int msgbox(const std::string& text, UINT flags) {
    return MessageBoxW(nullptr, to_w(text).c_str(), L"Qwenox",
                       flags | MB_SETFOREGROUND | MB_TOPMOST);
}

// 用系统默认程序打开：网址 → 浏览器，文件夹 → 资源管理器，.log → 记事本
void shell_open(const std::string& target) {
    const INT_PTR r = reinterpret_cast<INT_PTR>(
        ShellExecuteA(nullptr, "open", target.c_str(), nullptr, g_root.c_str(), SW_SHOWNORMAL));
    if (r <= 32 && target.size() > 4 && target.compare(target.size() - 4, 4, ".log") == 0)
        ShellExecuteA(nullptr, "open", "notepad.exe", ("\"" + target + "\"").c_str(),
                      g_root.c_str(), SW_SHOWNORMAL);
}

// service.conf 注释标记（"# start_win: xxx="）取值，行内前后空白剔除，缺失空串。
std::string conf_marker(const std::string& text, const char* marker) {
    const size_t p = text.find(marker);
    if (p == std::string::npos) return {};
    size_t b = p + strlen(marker);
    size_t e = text.find_first_of("\r\n", b);
    std::string v = text.substr(b, e == std::string::npos ? e : e - b);
    const size_t a = v.find_first_not_of(" \t");
    const size_t z = v.find_last_not_of(" \t");
    return a == std::string::npos ? "" : v.substr(a, z - a + 1);
}

// 托盘界面偏好（启动时读一次，改配置须重启托盘生效）：
// 语言："# start_win: lang=" 标记 > UI_LANG > 系统 UI 语言；
// 系统提示："# start_win: notify=" off/0 = 全部气泡静默，缺失或其余值 = 开启。
void prefs_resolve() {
    std::string text;
    bool lang_set = false;
    if (svcconf::read_text_file(g_root + "\\service.conf", &text)) {
        const std::string lang = conf_marker(text, "# start_win: lang=");
        if (lang == "en") g_lang_en = true, lang_set = true;
        else if (lang == "zh") g_lang_en = false, lang_set = true;
        const std::string notify = conf_marker(text, "# start_win: notify=");
        g_notify = notify != "off" && notify != "0";
    }
    if (lang_set) return;
    if (const char* e = getenv("UI_LANG")) {
        if (_stricmp(e, "en") == 0) return void(g_lang_en = true);
        if (_stricmp(e, "zh") == 0) return void(g_lang_en = false);
    }
    g_lang_en = PRIMARYLANGID(GetUserDefaultUILanguage()) != LANG_CHINESE;
}

// ---- 图标（移植自 launch_win.cpp） ------------------------------------------
HICON app_icon(int px) {
    const unsigned char* d = kIconIco;
    const size_t total = sizeof(kIconIco);
    auto u16 = [&](size_t o) { return static_cast<unsigned>(d[o] | d[o + 1] << 8); };
    auto u32 = [&](size_t o) { return static_cast<DWORD>(u16(o) | u16(o + 2) << 16); };
    const unsigned n = u16(4);
    int best = -1, best_size = 0;
    for (unsigned i = 0; i < n && 6 + 16 * (i + 1) <= total; ++i) {
        const int s = d[6 + 16 * i] ? d[6 + 16 * i] : 256;
        const bool better = best < 0 || (s >= px ? (best_size < px || s < best_size)
                                                 : (best_size < px && s > best_size));
        if (better) best = static_cast<int>(i), best_size = s;
    }
    if (best < 0) return nullptr;
    const size_t e = 6 + 16 * static_cast<size_t>(best);
    const DWORD bytes = u32(e + 8), off = u32(e + 12);
    if (off > total || bytes > total - off) return nullptr;
    return CreateIconFromResourceEx(const_cast<PBYTE>(d + off), bytes, TRUE, 0x00030000, px, px,
                                    LR_DEFAULTCOLOR);
}

// ---- 托盘 --------------------------------------------------------------------
NOTIFYICONDATAW g_nid{};
volatile LONG g_tray_added = 0;
UINT g_wm_taskbar_created = 0;
HWND g_hwnd = nullptr;
const UINT WM_TRAY = WM_APP + 1;

enginesup::Status g_eng;  // 最近一次轮询的引擎状态（仅 UI 线程读写）
std::wstring g_perf;      // 最近一次 running 时的 SNAP 文本（仅 UI 线程）

const UINT WM_PROBE_DONE = WM_APP + 2;
const UINT WM_DIAG_DONE = WM_APP + 3;  // 诊断包 worker 完成

// 诊断包：点气泡时在资源管理器里选中的文件（空 = 普通气泡，点了不做事）
std::string g_balloon_select;
std::mutex g_diag_mtx;
bool g_diag_busy = false;
std::string g_diag_path, g_diag_err;

constexpr UINT_PTR kTimerStatus = 1;
constexpr uint64_t kPerfTtlMs = 6000;  // 三个 2s 轮询周期：数据必须会过期

enum MenuId : UINT {
    kIdConsole = 1, kIdCopyUrl, kIdAutoStart, kIdNotify, kIdEngStart, kIdEngStop,
    kIdEngineLog, kIdApiLog, kIdLogDir, kIdQuit, kIdDiag
};

std::wstring state_text() {
    if (g_eng.state == "running")
        return g_eng.external ? TR(L"运行中（外部）", L"running (external)")
                              : TR(L"运行中", L"running");
    if (g_eng.state == "starting")
        return TR(L"启动中…", L"starting…");
    const std::wstring busy =
        g_eng.port_foreign ? TR(L"（引擎端口被占用）", L" (engine port in use)") : L"";
    if (g_eng.state == "exited")
        return TR(L"已退出", L"exited") + busy;
    return TR(L"已停止", L"stopped") + busy;
}

// ---- PerfSnap：引擎行协议 SNAP 动词的 tooltip 文本（移植自 launch_win.cpp）----
// SNAP 行由 enginesup::status() 的心跳探测顺带取回（同一条连接，2s 一次）。
std::wstring perf_count(uint64_t v) {  // 12K 风格缩写
    wchar_t b[24];
    if (v >= 10000) swprintf(b, ARRAYSIZE(b), L"%lluK", (unsigned long long)((v + 500) / 1000));
    else swprintf(b, ARRAYSIZE(b), L"%llu", (unsigned long long)v);
    return b;
}

// 空串 = 没取到 / 已过期 / idle：tooltip 回归纯状态。
std::wstring perf_text(const std::string& line) {
    if (line.empty()) return {};
    // P ts_ms state req pp_toks done total tg_inst tg_avg accept_pct
    unsigned long long ts = 0, req = 0, done = 0, total = 0;
    unsigned st = 0;
    double pp = 0, tg_inst = 0, tg_avg = 0, accept = -1;
    if (sscanf(line.c_str(), "P %llu %u %llu %lf %llu %llu %lf %lf %lf", &ts, &st, &req, &pp,
               &done, &total, &tg_inst, &tg_avg, &accept) != 9)
        return {};
    if (st == 0) return {};
    const uint64_t now = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
    if (now - ts > kPerfTtlMs) return {};  // 引擎被杀也兜底：ts 不再更新
    wchar_t b[96];
    if (st == 1) {
        const std::wstring d = perf_count(done), t = perf_count(total);
        swprintf(b, ARRAYSIZE(b), L"pp %.0f tok/s · %ls/%ls", pp, d.c_str(), t.c_str());
    } else if (accept >= 0) {
        swprintf(b, ARRAYSIZE(b), TR(L"tg %.1f tok/s · 接受率 %.1f%%", L"tg %.1f tok/s · accept %.1f%%"),
                 tg_inst, accept);
    } else {
        swprintf(b, ARRAYSIZE(b), L"tg %.1f tok/s", tg_inst);
    }
    return b;
}

void tray_update_tip() {
    std::wstring tip = L"Qwenox · " + state_text();
    if (g_eng.state == "running" && !g_perf.empty()) tip += L"\n" + g_perf;
    g_nid.uFlags = NIF_TIP;
    lstrcpynW(g_nid.szTip, tip.c_str(), ARRAYSIZE(g_nid.szTip));
    if (g_tray_added) Shell_NotifyIconW(NIM_MODIFY, &g_nid);
}

void tray_balloon(const std::wstring& title, const std::wstring& text);  // 定义在下方

// ---- 状态探测 worker ---------------------------------------------------------
// UI 线程不做任何 socket 操作：status() 的心跳探测（connect + SNAP 往返，各
// 500ms 上限）在引擎卡死或环回 RST 被过滤驱动延迟时会卡满超时。探测放 worker
// 线程，结果经 WM_PROBE_DONE 回 UI 线程应用（气泡/菜单/定时器只许在 UI 线程动）。
// g_eng/g_perf 仅 UI 线程访问；互斥锁只保护
// worker → UI 的交接字段。

std::mutex g_probe_mtx;
std::condition_variable g_probe_cv;
bool g_probe_kicked = false;         // 有在跑/待跑的探测
bool g_probe_quit = false;
bool g_probe_result_ready = false;
enginesup::Status g_probe_eng;
std::wstring g_probe_perf;

void probe_kick() {
    {
        std::lock_guard<std::mutex> lk(g_probe_mtx);
        if (g_probe_kicked || g_probe_quit) return;  // 上一次还没跑完：跳过本次
        g_probe_kicked = true;
    }
    g_probe_cv.notify_one();
}

void probe_worker() {
    std::unique_lock<std::mutex> lk(g_probe_mtx);
    for (;;) {
        g_probe_cv.wait(lk, [] { return g_probe_kicked || g_probe_quit; });
        if (g_probe_quit) return;
        lk.unlock();
        const auto ep = g_hooks.engine_endpoint();
        std::string snap = g_hooks.perf_snapshot ? g_hooks.perf_snapshot() : std::string();
        enginesup::Status eng =
            enginesup::status(ep.first, ep.second, snap.empty() ? &snap : nullptr);
        std::wstring perf;
        if (eng.state == "running") perf = perf_text(snap);
        lk.lock();
        g_probe_eng = std::move(eng);
        g_probe_perf = std::move(perf);
        g_probe_kicked = false;
        g_probe_result_ready = true;
        PostMessageW(g_hwnd, WM_PROBE_DONE, 0, 0);
    }
}

// UI 线程（WM_PROBE_DONE）：应用 worker 的探测结果，并就绪/意外退出时弹气泡。
void apply_probe() {
    const std::string prev = g_eng.state;
    {
        std::lock_guard<std::mutex> lk(g_probe_mtx);
        if (!g_probe_result_ready) return;
        g_eng = g_probe_eng;
        g_perf = g_probe_perf;
        g_probe_result_ready = false;
    }
    if (g_eng.state == "running" && prev != "running") {
        if (prev == "starting")
            tray_balloon(TR(L"引擎已就绪", L"Engine ready"),
                         to_w(g_base_url + "/v1") + L"\n" +
                             TR(L"双击图标打开控制台，右键查看更多",
                                L"Double-click the icon to open the console; "
                                L"right-click for more"));
    }
    if (g_eng.state == "exited" && (prev == "running" || prev == "starting")) {
        char hex[16];
        snprintf(hex, sizeof hex, "0x%08lX", g_eng.exit_code);
        if (!g_eng.diag.empty()) {
            // 意外退出且已自动打好诊断包：点气泡在资源管理器里选中它
            tray_balloon(TR(L"引擎意外退出，已生成诊断包", L"Engine crashed - diagnostics saved"),
                         to_w(TR("退出码 ", "exit code ") + std::string(hex) +
                              TR("\n点这里打开所在文件夹，把 zip 发给开发者",
                                 "\nClick to open its folder and send the zip to the developers")));
            g_balloon_select = g_eng.diag;
        } else {
            const std::string code = std::to_string(g_eng.exit_code);
            tray_balloon(TR(L"引擎已退出", L"Engine exited"),
                         to_w(TR("退出码 " , "exit code ") + code +
                              (g_eng.detail.empty() ? "" : " · " + g_eng.detail) +
                              TR("\n右键图标查看引擎日志",
                                 "\nRight-click the icon to view the engine log")));
        }
    }
    tray_update_tip();
}

void tray_add() {
    g_nid.cbSize = sizeof(g_nid);
    g_nid.hWnd = g_hwnd;
    g_nid.uID = 1;
    g_nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    g_nid.uCallbackMessage = WM_TRAY;
    // 托盘/气泡图标按任务栏所在屏的 DPI 取尺寸：PMv2 下 GetSystemMetrics
    // 不保证给出当前屏的值，直接按 g_hwnd 的 DPI 换算（16/32 是 96-DPI 基准）。
    const UINT dpi = windpi::dpi_for_window(g_hwnd);
    static HICON small_icon = app_icon(windpi::scale(16, dpi));
    static HICON big_icon = app_icon(windpi::scale(32, dpi));  // 通知气泡用
    g_nid.hIcon = small_icon ? small_icon : LoadIconA(nullptr, IDI_APPLICATION);
    g_nid.hBalloonIcon = big_icon;
    const std::wstring tip = L"Qwenox · " + state_text();
    lstrcpynW(g_nid.szTip, tip.c_str(), ARRAYSIZE(g_nid.szTip));
    if (Shell_NotifyIconW(NIM_ADD, &g_nid)) {
        InterlockedExchange(&g_tray_added, 1);
        // 128 字符多行 tooltip（uVersion 0 只有 64 字符）
        g_nid.uVersion = NOTIFYICON_VERSION;
        Shell_NotifyIconW(NIM_SETVERSION, &g_nid);
    }
}

void tray_remove() {
    if (InterlockedExchange(&g_tray_added, 0)) Shell_NotifyIconW(NIM_DELETE, &g_nid);
}

// 通知应用名注册：HKCU\SOFTWARE\Classes\AppUserModelIDs\Qwenox 提供
// DisplayName/IconUri（toast 标题与通知设置页用），再给本进程设同名
// AUMID。须在第一次 Shell_NotifyIcon 之前调用。每次启动幂等重写。
void register_app_id() {
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER,
                        L"SOFTWARE\\Classes\\AppUserModelIDs\\Qwenox", 0, nullptr,
                        0, KEY_WRITE, nullptr, &key, nullptr) == ERROR_SUCCESS) {
        const wchar_t* name = L"Qwenox";
        RegSetValueExW(key, L"DisplayName", 0, REG_SZ,
                       reinterpret_cast<const BYTE*>(name),
                       static_cast<DWORD>((wcslen(name) + 1) * sizeof(wchar_t)));
        const std::wstring ico = to_w(g_root + "\\src\\launch_win.ico");
        if (GetFileAttributesW(ico.c_str()) != INVALID_FILE_ATTRIBUTES)
            RegSetValueExW(key, L"IconUri", 0, REG_SZ,
                           reinterpret_cast<const BYTE*>(ico.c_str()),
                           static_cast<DWORD>((ico.size() + 1) * sizeof(wchar_t)));
        RegCloseKey(key);
    }
    SetCurrentProcessExplicitAppUserModelID(L"Qwenox");
}

// ---- 开机自启（HKCU Run 项，写当前 exe 路径；只拉起托盘，引擎仍手动启动）----
// HKCU 无需管理员权限；值缺失 = 关，存在 = 开（不比对路径，改名重指向即覆盖）。
bool autostart_get() {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run", 0,
                      KEY_READ, &key) != ERROR_SUCCESS)
        return false;
    const DWORD n = RegQueryValueExW(key, L"Qwenox", nullptr, nullptr, nullptr, nullptr);
    RegCloseKey(key);
    return n == ERROR_SUCCESS;
}

std::string autostart_set(bool on) {  // 空串 = 成功，否则为错误描述
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER,
                        L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run", 0,
                        nullptr, 0, KEY_WRITE, nullptr, &key, nullptr) != ERROR_SUCCESS)
        return "RegCreateKeyEx: " + std::to_string(GetLastError());
    LONG r = ERROR_SUCCESS;
    if (on) {
        wchar_t path[MAX_PATH]{};
        const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
        if (n == 0 || n >= MAX_PATH)
            r = ERROR_BAD_PATHNAME;
        else {
            const std::wstring cmd = L"\"" + std::wstring(path, n) + L"\"";
            r = RegSetValueExW(key, L"Qwenox", 0, REG_SZ,
                               reinterpret_cast<const BYTE*>(cmd.data()),
                               static_cast<DWORD>((cmd.size() + 1) * sizeof(wchar_t)));
        }
    } else {
        r = RegDeleteValueW(key, L"Qwenox");
        if (r == ERROR_FILE_NOT_FOUND) r = ERROR_SUCCESS;  // 本来就没开
    }
    RegCloseKey(key);
    return r == ERROR_SUCCESS ? std::string() : "RegSet/DeleteValue: " + std::to_string(r);
}

void tray_balloon(const std::wstring& title, const std::wstring& text) {
    g_balloon_select.clear();  // 普通气泡；需要"点了选中文件"的调用方在之后设置
    if (!g_notify || !g_tray_added) return;  // 单点闸门：关闭时所有气泡静默
    g_nid.uFlags = NIF_INFO;
    lstrcpynW(g_nid.szInfoTitle, title.c_str(), ARRAYSIZE(g_nid.szInfoTitle));
    lstrcpynW(g_nid.szInfo, text.c_str(), ARRAYSIZE(g_nid.szInfo));
    g_nid.dwInfoFlags = g_nid.hBalloonIcon ? (NIIF_USER | NIIF_LARGE_ICON) : NIIF_INFO;
    Shell_NotifyIconW(NIM_MODIFY, &g_nid);
}

void copy_text(const std::wstring& s) {
    if (!OpenClipboard(g_hwnd)) return;
    EmptyClipboard();
    const size_t bytes = (s.size() + 1) * sizeof(wchar_t);
    HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (g) {
        void* dst = GlobalLock(g);
        if (dst) {
            memcpy(dst, s.c_str(), bytes);
            GlobalUnlock(g);
            if (!SetClipboardData(CF_UNICODETEXT, g)) GlobalFree(g);
        } else {
            GlobalFree(g);
        }
    }
    CloseClipboard();
}

// 资源管理器里选中文件（诊断包）
void select_in_explorer(std::string path) {
    for (char& ch : path)
        if (ch == '/') ch = '\\';
    ShellExecuteA(nullptr, "open", "explorer.exe", ("/select,\"" + path + "\"").c_str(), nullptr,
                  SW_SHOWNORMAL);
}

// 菜单"导出诊断包"：worker 线程打包（事件日志查询 + 压缩要几秒），完成后回 UI 线程
void diag_start() {
    if (!g_hooks.make_diag) return;
    {
        std::lock_guard<std::mutex> lk(g_diag_mtx);
        if (g_diag_busy) return;
        g_diag_busy = true;
    }
    tray_balloon(TR(L"正在生成诊断包…", L"Collecting diagnostics…"),
                 TR(L"几秒后完成，会自动打开所在文件夹。",
                    L"This takes a few seconds; the folder opens when done."));
    std::thread([] {
        std::string err;
        const std::string p = g_hooks.make_diag(&err);
        {
            std::lock_guard<std::mutex> lk(g_diag_mtx);
            g_diag_path = p;
            g_diag_err = err;
        }
        PostMessageW(g_hwnd, WM_DIAG_DONE, 0, 0);
    }).detach();
}

void diag_done() {
    std::string p, err;
    {
        std::lock_guard<std::mutex> lk(g_diag_mtx);
        p = g_diag_path;
        err = g_diag_err;
        g_diag_busy = false;
    }
    if (p.empty()) {
        msgbox(TR("生成诊断包失败：", "Failed to collect diagnostics: ") + err,
               MB_OK | MB_ICONERROR);
        return;
    }
    select_in_explorer(p);
    tray_balloon(TR(L"诊断包已生成", L"Diagnostics saved"),
                 TR(L"已在资源管理器中选中，把这个 zip 发给开发者即可。",
                    L"Selected in Explorer - send this zip to the developers."));
    g_balloon_select = p;
}

// ---- 引擎启停（菜单动作） -----------------------------------------------------
void engine_start() {
    std::string err;
    if (!enginesup::start(g_root, g_hooks.conf_snapshot(), &err)) {
        msgbox(TR("启动引擎失败：", "Failed to start the engine: ") + err,
               MB_OK | MB_ICONERROR);
        return;
    }
    tray_balloon(TR(L"引擎启动中", L"Engine starting"),
                 TR(L"冷启动可能要几分钟，就绪后会再提示。",
                    L"A cold start can take a few minutes; you'll be notified when ready."));
    // 立刻刷一次状态（不等 2s 轮询），让菜单/tooltip 马上变成"启动中"；
    // start() 已把状态置为 starting，status() 此刻不做端口探测（瞬时返回）
    const auto ep = g_hooks.engine_endpoint();
    g_eng = enginesup::status(ep.first, ep.second);
    tray_update_tip();
    probe_kick();  // 让 worker 尽快接上后续迁移（starting → running）
}

void engine_stop() {
    std::string err;
    if (!enginesup::stop(&err))
        msgbox(TR("停止引擎失败：", "Failed to stop the engine: ") + err,
               MB_OK | MB_ICONERROR);
}

[[noreturn]] void quit_all(UINT code) {
    {
        std::lock_guard<std::mutex> lk(g_probe_mtx);
        g_probe_quit = true;
    }
    g_probe_cv.notify_one();  // 唤醒探测 worker 退出（不 join：ExitProcess 兜底）
    tray_remove();
    ExitProcess(code);  // 引擎在 KILL_ON_JOB_CLOSE Job 里，随本进程结束
}

void on_menu(UINT id) {
    switch (id) {
        case kIdConsole: shell_open(g_base_url + "/"); break;
        case kIdCopyUrl:
            copy_text(to_w(g_base_url + "/v1"));
            tray_balloon(TR(L"已复制", L"Copied"), to_w(g_base_url + "/v1"));
            break;
        case kIdAutoStart: {
            const bool want = !autostart_get();
            const std::string err = autostart_set(want);
            if (!err.empty())
                msgbox(TR("设置开机自启失败：", "Failed to set autostart: ") + err,
                       MB_OK | MB_ICONERROR);
            else
                tray_balloon(want ? TR(L"已开启开机自启", L"Autostart enabled")
                                  : TR(L"已关闭开机自启", L"Autostart disabled"),
                             TR(L"下次登录 Windows 时自动拉起托盘。",
                                L"The tray will start automatically at next login."));
            break;
        }
        case kIdNotify: {
            // 勾选态 ↔ service.conf "# start_win: notify="，即时生效并写回
            // （save_conf 自带 .bak 备份）；关闭时的"静默"本身就是反馈。
            const bool want = !g_notify;
            std::string err;
            if (!svcconf::save_conf(g_root + "\\service.conf", {}, &err,
                                    "# start_win: notify=", want ? "on" : "off"))
                msgbox(TR("写入 service.conf 失败：", "Failed to write service.conf: ") +
                           err,
                       MB_OK | MB_ICONERROR);
            else {
                g_notify = want;
                if (want)
                    tray_balloon(TR(L"系统提示已开启", L"Notifications enabled"),
                                 TR(L"已写回 service.conf。", L"Saved to service.conf."));
            }
            break;
        }
        case kIdEngStart: engine_start(); break;
        case kIdEngStop: engine_stop(); break;
        case kIdEngineLog:
            if (!g_eng.log.empty()) shell_open(g_eng.log);
            break;
        case kIdApiLog:
            if (!g_hooks.api_log.empty()) shell_open(g_hooks.api_log);
            break;
        case kIdLogDir: shell_open(g_root + "\\logs"); break;
        case kIdDiag: diag_start(); break;
        case kIdQuit: {
            const bool ours_running =
                g_eng.state == "running" && !g_eng.external || g_eng.state == "starting";
            if (!ours_running ||
                msgbox(TR("退出会同时停止引擎，正在进行的生成会中断。\n确定退出？",
                          "Quitting stops the engine; any ongoing generation will be "
                          "interrupted.\nQuit now?"),
                       MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2) == IDYES)
                quit_all(0);
            break;
        }
        default: break;
    }
}

void show_menu() {
    HMENU m = CreatePopupMenu();
    if (!m) return;
    const std::wstring title = L"Qwenox v" QWENOX_VERSION L" · " + state_text();
    AppendMenuW(m, MF_STRING | MF_GRAYED, 0, title.c_str());
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING, kIdConsole, TR(L"打开控制台", L"Open console"));
    AppendMenuW(m, MF_STRING, kIdCopyUrl, TR(L"复制 API 地址", L"Copy API URL"));
    AppendMenuW(m, MF_STRING | (autostart_get() ? MF_CHECKED : 0), kIdAutoStart,
                TR(L"开机自启", L"Launch on startup"));
    AppendMenuW(m, MF_STRING | (g_notify ? MF_CHECKED : 0), kIdNotify,
                TR(L"系统提示", L"Notifications"));
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    const bool can_start = g_eng.state == "stopped" || g_eng.state == "exited";
    const bool can_stop = (g_eng.state == "running" && !g_eng.external) ||
                          g_eng.state == "starting";
    AppendMenuW(m, MF_STRING | (can_start ? 0 : MF_GRAYED), kIdEngStart,
                TR(L"启动引擎", L"Start engine"));
    AppendMenuW(m, MF_STRING | (can_stop ? 0 : MF_GRAYED), kIdEngStop,
                TR(L"停止引擎", L"Stop engine"));
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING | (g_eng.log.empty() ? MF_GRAYED : 0), kIdEngineLog,
                TR(L"查看引擎日志", L"View engine log"));
    AppendMenuW(m, MF_STRING | (g_hooks.api_log.empty() ? MF_GRAYED : 0), kIdApiLog,
                TR(L"查看 API 日志", L"View API log"));
    AppendMenuW(m, MF_STRING, kIdLogDir, TR(L"打开日志文件夹", L"Open logs folder"));
    AppendMenuW(m, MF_STRING, kIdDiag, TR(L"导出诊断包…", L"Export diagnostics…"));
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING, kIdQuit, TR(L"退出", L"Quit"));
    POINT pt;
    GetCursorPos(&pt);
    // PMv2 下弹出菜单按 owner 窗口所在显示器取 DPI。消息窗平时藏在 0,0，
    // 挪到光标处再弹，副屏（不同缩放）上右键也不会按主屏 DPI 画小。
    SetWindowPos(g_hwnd, nullptr, pt.x, pt.y, 0, 0,
                 SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    SetForegroundWindow(g_hwnd);  // 否则点菜单外面菜单不消失
    const UINT id = static_cast<UINT>(TrackPopupMenu(
        m, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, pt.x, pt.y, 0, g_hwnd, nullptr));
    PostMessageW(g_hwnd, WM_NULL, 0, 0);
    DestroyMenu(m);
    on_menu(id);
}

// 2s 轮询引擎状态（kTimerStatus → probe_kick）：驱动菜单/tooltip，并就绪/
// 意外退出时弹气泡（迁移逻辑在 apply_probe，由 WM_PROBE_DONE 触发）。

LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_TRAY) {
        switch (LOWORD(lp)) {
            case WM_RBUTTONUP:
            case WM_CONTEXTMENU: show_menu(); break;
            case WM_LBUTTONDBLCLK: on_menu(kIdConsole); break;
            case NIN_BALLOONUSERCLICK:
                if (!g_balloon_select.empty()) select_in_explorer(g_balloon_select);
                break;
            default: break;
        }
        return 0;
    }
    if (msg == WM_TIMER) {
        probe_kick();  // kTimerStatus(2s)：只踢探测 worker
        return 0;
    }
    if (msg == WM_PROBE_DONE) {
        apply_probe();
        return 0;
    }
    if (msg == WM_DIAG_DONE) {
        diag_done();
        return 0;
    }
    if (g_wm_taskbar_created && msg == g_wm_taskbar_created) {
        InterlockedExchange(&g_tray_added, 0);
        tray_add();
        return 0;
    }
    if (msg == WM_ENDSESSION && wp) quit_all(0);  // 注销 / 关机
    return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

int tray_run(http::Server& srv, const TrayHooks& hooks) {
    g_hooks = hooks;
    char cwd[MAX_PATH];
    GetCurrentDirectoryA(MAX_PATH, cwd);
    g_root = cwd;
    prefs_resolve();
    // Win10+ 气泡被转成 toast，通知标题/设置页里的"应用名"取自进程
    // AppUserModelID，不注册就显示 exe 文件名（qwenox-win.exe）。
    // 注册 HKCU\...\AppUserModelIDs\Qwenox + 进程 AUMID 后显示"Qwenox"。
    register_app_id();
    const std::string& h = g_hooks.api_host;
    const std::string local = h.empty() || h == "0.0.0.0" || h == "::" ? "127.0.0.1" : h;
    g_base_url = "http://" + local + ":" + std::to_string(g_hooks.api_port);

    // 托盘菜单/气泡按所在显示器 DPI 由系统缩放（manifest 已声明时这里是兜底）
    windpi::enable_per_monitor_v2();
    HINSTANCE hi = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = hi;
    wc.lpszClassName = L"Qwenox_api";
    RegisterClassW(&wc);
    // 普通的隐藏顶层窗口（不 ShowWindow）：消息窗口收不到 TaskbarCreated 广播
    g_hwnd = CreateWindowExW(0, wc.lpszClassName, L"Qwenox", WS_OVERLAPPED, 0, 0, 0, 0,
                             nullptr, nullptr, hi, nullptr);
    if (!g_hwnd) {
        msgbox(TR("无法创建托盘窗口，错误码 ", "Cannot create tray window, error ") +
                   std::to_string(GetLastError()),
               MB_OK | MB_ICONERROR);
        return 1;
    }
    g_wm_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

    // HTTP 服务在 worker 线程跑，主线程跑消息循环
    std::thread worker([&srv] { srv.run(); });
    worker.detach();
    std::thread(probe_worker).detach();  // 引擎心跳探测（状态 + SNAP，socket 操作）

    tray_add();
    probe_kick();  // 初始状态（可能有外部引擎已在听）
    SetTimer(g_hwnd, kTimerStatus, 2000, nullptr);
    tray_balloon(TR(L"Qwenox 已启动", L"Qwenox started"),
                 to_w(g_base_url + "/") + L"\n" +
                     TR(L"双击图标打开控制台；引擎需在控制台或右键菜单中手动启动。",
                        L"Double-click the icon to open the console; start the engine "
                        L"from the console or the right-click menu."));

    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    quit_all(0);
}
