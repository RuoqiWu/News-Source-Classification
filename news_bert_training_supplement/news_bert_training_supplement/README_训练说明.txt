这是 news_bert_full（排行榜84.70%）的训练补充包，不是BERT+NB-LR组合版。

文件：
train_bert.py：可移植的完整训练脚本，整理自当时实际执行的 train_full.py。
data_utils.py：清洗、按标题去重、排除冲突标签。
model.py / preprocess.py：与84.70%提交版一致。
data/url_train.csv：当时使用的老师原始CSV。
data/extra_used.csv：当时使用的642条新增爬取数据。
download_pretrained.py：下载并校验公开的BERT-small预训练权重和词表。
train_original_reference.py：保留当时的原始脚本供审核；包含旧工作目录路径，不要直接运行。

在VS Code终端进入解压目录，使用已有news519环境：
conda activate news519
python download_pretrained.py
python train_bert.py --check-only
python train_bert.py

默认输出到 results_retrained/model.pt 和 training.json，不覆盖原有84.70%权重。
重新运行时请换输出目录，例如 python train_bert.py --output-dir results_retrained_2。
已有预训练文件时，可用 --assets /你的预训练文件夹路径，跳过下载。
预训练下载约116MB；本补充包未重复包含这些公开权重和最终model.pt。

默认方法与原实验一致：CPU，3线程，seed42，BERT-small，AdamW，学习率3e-5，weight_decay=0.01，batch_size=32，梯度裁剪1.0，3轮。
去重后4670条原始数据+642条新增数据，共5312条；原始数据先清洗，再合并新增数据统一清洗，与原脚本顺序一致。
这是全量重训，没有独立验证集。打印的train_accuracy只是训练准确率，不能作为验证/排行榜成绩。
84.70%是先前已上传权重的排行榜结果；跨系统、PyTorch版本或重新训练后，结果可能不同，不保证逐字节相同或同分。
实际原环境：Python3.11.13、PyTorch2.2.2、NumPy1.26.4。脚本默认不用GPU，保持与原实验一致。

来源与引用：预训练权重 https://huggingface.co/prajjwal1/bert-small （模型卡标注MIT）。项目训练、清洗、模型加载实现来自本项目实验；报告请声明使用预训练BERT。
GitHub可以放代码、记录及许可允许分享的数据；assets/*.bin和model.pt等大文件不要直接普通Git上传，可另用Git LFS。
