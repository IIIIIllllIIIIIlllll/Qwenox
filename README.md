# Qwenox

## 致谢（Acknowledgements）

本项目的开发与演进深受以下开源项目及社区工作的启发与帮助，特此致谢：

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — 感谢其在 GGUF 格式规范、量化方案、Jinja 模板引擎、采样逻辑及评测方法上的开创性工作与开源贡献。
- **[ROCm/hrx-system (Loom)](https://github.com/ROCm/hrx-system)** — 感谢 AMD 开源的 HRX 与 Loom 项目，为本项目在 AMD GPU 解码与底层算子布局设计上提供了重要启发。
- **[radiance / libhalo](https://codeberg.org/StillDeadcode/radiance/src/branch/main/libhalo)** — 感谢开源社区针对 AMD `gfx1151` 架构构建的底层算子库，为本项目的硬件算子探索提供了宝贵参考。
- **[halogen-flash-server (halogen)](https://github.com/peonist-ai/halogen-flash-server)** — 感谢其在 Strix Halo 平台推理工程与模型适配方面的开源实践与启发。
- **[hipfire](https://github.com/warpfront/hipfire)** — 感谢其在 HIP 平台上 4-bit WMMA 加速路径方面的开源实现与启发。
- **[gufo](https://github.com/gufo-org/gufo)** — 感谢其在早期实现 Qwen3.8 MoE 融合内核时提供的宝贵参考与启发。

以及所有为开源大模型推理生态和 AMD ROCm / HIP 生态做出贡献的开发者与社区成员。

> 本项目为独立开发，与上述项目及组织无官方隶属或背书关系；直接复用的第三方代码均按各自开源许可证保留相应声明。
