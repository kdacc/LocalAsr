"""Динамічна квантизація ваг моделі Whisper до INT8 (зменшує пам'ять приблизно вчетверо).
Запуск: python tools/quantize.py models/whisper-medium models/whisper-medium-int8"""
import shutil, sys
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for name in ("encoder_model.onnx", "decoder_model_merged.onnx"):
    print("Квантизація", name)
    quantize_dynamic(src / name, dst / name,
                     weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul"],
                     # в об'єднаному декодері MatMul лежать усередині гілок If — їх теж треба квантизувати
                     extra_options={"EnableSubgraph": True})
for name in ("tokenizer.json", "generation_config.json", "config.json"):
    shutil.copy(src / name, dst / name)
print("Готово:", dst)
