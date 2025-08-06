run-version:
	@python3 --version

run-venv:
	@python3 -m venv venv
	@. venv/bin/activate;

run-install:
	@pip install -r requirements.txt

save-dependencies:
	@pip freeze > requirements.txt