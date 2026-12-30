.PHONY: all clean test

clean:
	rm -rf docs/build
	rm -rf dist
	rm -f .coverage

tag-release:
	commit-and-tag-version

tag-prerelease:
	commit-and-tag-version --prerelease alpha

upload: clean test
	python -m build
	twine upload dist/*

docs: clean
	cd docs && make html

test: clean
	pytest
	mkdir -p _images
	coverage-badge -f -o badges/coverage.svg

test-integration: clean
	pytest -c ./pytest-integration.ini
