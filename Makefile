.PHONY: install fetch-data run-backtest dashboard

install:
	pip3 install -r requirements.txt

fetch-data:
	python -m src.data.fetcher

run-backtest:
	python -m src.models.backtest

dashboard:
	streamlit run src/dashboard/app.py