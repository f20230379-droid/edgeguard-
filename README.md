# Edge AI Model Quantization: Flower Classifier

Fine-tuned a MobileNetV2 image classifier and benchmarked INT8 post-training quantization for edge deployment — measuring the real trade-offs in model size, latency, and accuracy rather than just claiming the pipeline "works."

## Results

| Model | Size (MB) | Test Accuracy | Mean Latency (ms) |
|---|---|---|---|
| Keras FP32 | 9.25 | 89.64% | 26.20 |
| TFLite FP32 | 8.48 | 89.64% | 8.28 |
| **TFLite INT8** | **2.59** | **88.36%** | **8.85** |

- **72% smaller** model (9.25 MB → 2.59 MB)
- **1.28-point** accuracy drop from quantization (well within the typical 1–3 point range for post-training INT8)
- Full write-up, including a bottleneck analysis of *why* INT8 didn't speed up inference on general-purpose CPU (no native INT8 acceleration), is in [`Edge_AI_Quantization_Validation_Report.pdf`](./Edge_AI_Quantization_Validation_Report.pdf)

## Pipeline

```
Keras (MobileNetV2, transfer learning)
   │
   ├──► ONNX export (tf2onnx, opset 13)          — interoperability
   │
   └──► TFLite FP32 → TFLite INT8 (post-training quantization,
        calibrated on representative training images)
             │
             └──► CPU-only benchmarking harness
                  (accuracy, latency p50/p95, size, memory)
```

## Dataset

[`tf_flowers`](https://www.tensorflow.org/datasets/catalog/tf_flowers) (TensorFlow Datasets) — 3,670 images, 5 classes (daisy, dandelion, roses, sunflowers, tulips). Split 70/15/15 train/val/test.

## Repo contents

- `edge_ai_quantization_project.ipynb` — full, runnable Colab notebook (training → ONNX → TFLite → INT8 quantization → benchmarking)
- `model_int8.tflite` — final quantized model
- `model.onnx` — ONNX export
- `benchmark_summary.csv` — raw benchmark numbers
- `benchmark_charts.png` — results visualization
- `Edge_AI_Quantization_Validation_Report.pdf` — full validation report with methodology and bottleneck analysis

## Key finding

Quantization delivered a strong **size** win (72% reduction) but a negligible **latency** win on general-purpose CPU, since standard CPUs lack dedicated INT8 execution units. This is expected — the latency benefit of INT8 quantization is realized on hardware with native low-precision acceleration (NPUs, DSPs, edge accelerators like Coral Edge TPU or ARM Ethos-U), not on generic CPUs. This distinction — separating a size-bound optimization from a compute-bound one — is central to making correct target-hardware decisions in real edge AI deployments.

## Run it yourself

Open `edge_ai_quantization_project.ipynb` in [Google Colab](https://colab.research.google.com) (free tier, T4 GPU for training, CPU runtime for the benchmarking section) — no paid resources or hardware required.
