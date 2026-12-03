# bench — 任务级评测

## conc_bench.py：API 并发吞吐

对 OpenAI 兼容端点发 1/2/4/8 路并发请求（MTP 友好的代码题，greedy 长输出），
客户端口径 tok/s + 服务端 `/reqstat/tail` 口径 decode_tps 与投机接受率：

```bash
python tools/bench/conc_bench.py --base-url http://127.0.0.1:8731 --levels 1,4,8
```

8 路需要引擎以 `PARALLEL=8` 启动；并发测试后续计划并入引擎内置 `--bench`。
