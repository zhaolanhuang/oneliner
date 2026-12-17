# Oneliner

**一行代码完成 TinyML 模型推理，专注 `no_std` 嵌入式目标。**

已实机验证的宿主与嵌入式目标详见[目标支持](https://github.com/SimpleTinyML/oneliner/blob/main/docs/target_support.md)。

[![Current Crates.io Version](https://img.shields.io/crates/v/oneliner.svg)](https://crates.io/crates/oneliner)
[![Minimum Supported Rust Version](https://img.shields.io/crates/msrv/oneliner)](https://crates.io/crates/oneliner)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](#许可证)

## 为什么选择 Oneliner？

- **一行部署模型：** 用 `#[model(...)]` 取代模型转换脚本、原生链接配置、张量声明和调度胶水代码。
- **为嵌入式准备：** 运行时支持 `no_std`，并已在 ARM Cortex-M 目标的 Ariel OS 和 Embassy 中验证，也已支持基于 Xtensa 的 ESP32-S3（Ariel OS）。

Oneliner 只需要一行代码就能把一个模型文件变成一个可直接调用的 Rust 类型：

```rust
#[model("models/model.tflite")]
struct MyModel;
```

## 快速开始

1. [安装宿主端模型编译工具链](https://github.com/SimpleTinyML/oneliner/blob/main/docs/installation.md)。
2. 在 `Cargo.toml` 中添加依赖：

   ```toml
   [dependencies]
   oneliner = "0.2"
   ```

3. 绑定并运行模型：

   ```rust
   use oneliner::model;
   use oneliner::runtime::ModelInference;

   #[model("models/model.tflite")]
   struct MyModel;

   let mut model = MyModel::new();
   let mut input = MyModel::create_input_tensor();
   input.as_slice_mut().copy_from_slice(&input_data);

   let output = model.run(&input);
   let values = output.as_slice();
   ```

Oneliner 会直接从模型生成输入和输出张量类型，应用无需重复声明它们的数据类型和维度。

## 支持的模型

Oneliner 支持：

- TFLite
- ONNX
- PyTorch `ExportedProgram`（`.pt2`）
- TensorFlow SavedModel v2 目录
- IREE 接受的 MLIR

各格式的使用指南详见[模型格式说明](https://github.com/SimpleTinyML/oneliner/blob/main/docs/model_formats.md)，工作区的存储方式详见[内存模型](https://github.com/SimpleTinyML/oneliner/blob/main/docs/memory_model.md)。

## `#[model]` 属性参数

属性第一个位置参数是模型路径，其后跟可选命名参数：

```rust
#[model("models/model.tflite", backend = "iree", format = "tflite")]
struct MyModel;
```

| 参数 | 取值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `"<路径>"`（位置参数，必填） | 字符串 | — | 模型文件或目录路径，相对于应用的 `Cargo.toml` 解析。 |
| `backend` | `"iree"` | `"iree"` | 执行后端，目前仅支持 IREE。 |
| `format` | `"mlir"`、`"onnx"`、`"pytorch"`/`"pt2"`、`"tensorflow"`/`"tf"`、`"tflite"` | 按文件扩展名自动推断 | 显式指定模型格式。TensorFlow SavedModel v2 目录（无扩展名）必须显式指定。 |

格式通常按扩展名（`.mlir`、`.onnx`、`.pt2`、`.tflite`）自动推断；需要覆盖时用 `format` 显式指定，TensorFlow SavedModel 目录必须指定。重复或未知选项会在编译期报错。

## 性能剖析

使用可选的 `oneliner-profiler` crate 测量推理延迟，每次模型构建还会自动输出 flash/RAM 占用报告。详见[性能剖析与占用报告](https://github.com/SimpleTinyML/oneliner/blob/main/docs/profiling.md)及[基准测试数据](https://github.com/SimpleTinyML/oneliner/blob/main/docs/benchmark.md)。

## 示例

每个示例都是独立的 Cargo 工程。请在示例目录下、并激活 Python 虚拟环境后运行相应命令。

| 示例 | 演示内容 | 使用的模型 |
| --- | --- | --- |
| [Desktop Std](https://github.com/SimpleTinyML/oneliner/tree/main/examples/std-minimal/) | 在标准宿主上的最短端到端验证路径 | 量化 MCUNet 视觉唤醒词 |
| [Ariel OS](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-minimal/) | `no_std`，以 Ariel OS 为运行环境 | 量化 LeNet5 和 MCUNet |
| [Ariel OS on XIAO ESP32-S3](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-xiao-esp32s3/) | Xtensa ESP32-S3，使用实验性的 IREE Xtensa 后端 | 量化 MCUNet 视觉唤醒词 |
| [Embassy on Raspberry Pi Pico](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-pico-minimal/) | 裸机 RP2040，静态输入存储 | 量化 LeNet5 |
| [Ariel OS + Profiler](https://github.com/SimpleTinyML/oneliner/tree/main/examples/ariel-os-profiler/) | `no_std` 延迟剖析（`Profiler`） | 量化 LeNet5 和 MCUNet |
| [Embassy on Raspberry Pi Pico + Profiler](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-pico-profiler/) | 裸机 RP2040 延迟剖析 | 量化 LeNet5 |
| [Embassy on nRF54LM20B + Axon NPU](https://github.com/SimpleTinyML/oneliner/tree/main/examples/embassy-nrf54lm20b-axon/) | nRF54LM20DK 上的实验性 Axon NPU 后端 | int8 MCUNet（`mcunet-10fps_vww.tflite`） |

建议先运行[桌面示例](https://github.com/SimpleTinyML/oneliner/tree/main/examples/std-minimal/)确认模型工具链，再选择与目标环境匹配的操作系统或开发板示例。

## 项目状态

Oneliner 当前版本为 `0.2.0`。项目专注于在桌面 Rust 和内存受限的 `no_std` 目标上，让固定形状、单输入单输出的推理变得简单直接。

实验性的 Nordic Axon NPU 后端可通过 `axon` feature 使用：它调用 Nordic Edge AI Add-on 编译 int8 TFLite 模型，并在 nRF54LM20B 上运行。详见 [Axon 后端](docs/axon.md)。

示例刻意保持小而直观，目的是帮助你验证工具链、理解内存取舍，并把内置模型替换成你自己的模型。

### 致谢

Oneliner 由 [ariel-ml](https://github.com/ariel-os/ariel-ml) 演变而来：保留了成熟的 IREE compiler 用于模型编译与优化，同时去掉了臃肿、难以与 Rust 兼容编译的 IREE runtime。接口设计借鉴了 [microflow-rs](https://github.com/matteocarnelos/microflow-rs)。在此对上述项目表示感谢。

## 许可证

本仓库基于 [Apache License, Version 2.0](LICENSE-APACHE) 或 [MIT license](LICENSE-MIT) 二选一授权。

除非你明确声明，任何有意提交的贡献都将按上述双重许可授权，不附加任何额外条款或条件。

**其他语言：** [English](https://github.com/SimpleTinyML/oneliner/blob/main/README.md)
