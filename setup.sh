mkdir -p benchmarks/LRS3/language_models/lm_en_subword/
curl -fL https://huggingface.co/Amanvir/lm_en_subword/resolve/main/model.json -o benchmarks/LRS3/language_models/lm_en_subword/model.json
curl -fL https://huggingface.co/Amanvir/lm_en_subword/resolve/main/model.pth -o benchmarks/LRS3/language_models/lm_en_subword/model.pth

mkdir -p benchmarks/LRS3/models/LRS3_V_WER19.1/
curl -fL https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.json -o benchmarks/LRS3/models/LRS3_V_WER19.1/model.json
curl -fL https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.pth -o benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth