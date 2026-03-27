# 文本分类项目 Makefile

.PHONY: help build download train predict test

help:
	@echo "可用命令:"
	@echo "  build      - 构建 Docker 镜像"
	@echo "  download   - 下载训练数据"
	@echo "  train      - 训练模型"
	@echo "  predict    - 交互式预测"
	@echo "  test       - 运行冒烟测试"

build:
	docker build -t text-classifier .

download:
	mkdir -p data
	touch model.pkl
	docker run -v $(PWD)/data:/app/data text-classifier python lib/data.py --out data --samples 100 --file iso-639-1.csv

train:
	docker run -v $(PWD)/data:/app/data -v $(PWD)/model.pkl:/app/model.pkl text-classifier python lib/train.py --data data

predict:
	docker run -it -v $(PWD)/model.pkl:/app/model.pkl text-classifier

test:
	docker run text-classifier python -c "
	from sklearn.feature_extraction.text import TfidfVectorizer
	from sklearn.naive_bayes import MultinomialNB
	from lib.data import get_languages_from_file
	from lib.train import no_number_preprocessor
	print('All imports OK')
	print('Languages:', get_languages_from_file('iso-639-1.csv'))
	print('Preprocessing:', no_number_preprocessor('Hello 123 World'))
	print('=== Test PASSED ===')
	"
