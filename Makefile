.PHONY: install synthetic pipeline postgis dashboard notebooks test db-up db-down clean

install:
	pip install -r requirements.txt

synthetic:
	python scripts/generate_synthetic_data.py

pipeline:
	python scripts/run_pipeline.py --synthetic

postgis: db-up
	python scripts/run_pipeline.py --synthetic --postgis

dashboard:
	streamlit run 04_vessel_tracking/dashboard/app.py

notebooks:
	cd notebooks && for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.store_widget_state=True $$nb || exit 1; done

test:
	pytest -q

db-up:
	docker compose up -d db

db-down:
	docker compose down

clean:
	rm -rf outputs/0* outputs/pipeline_summary.json datasets/synthetic/*
