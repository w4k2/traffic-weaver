Development
============

Install uv, then install the Python version used for development.

.. code-block:: shell

    brew install uv
    # or curl -LsSf https://astral.sh/uv/install.sh | sh
    uv --version
    uv python install 3.12

Create a virtual environment and install the package with development dependencies.

.. code-block:: shell

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install -e ".[dev]"

Run tests..

.. code-block:: shell

    pytest

Build documentation.

.. code-block:: shell

    make docs

Run integration tests.

.. code-block:: shell

    make test-integration

Enable commit hooks.

.. code-block:: shell

    npm install -g @commitlint/cli @commitlint/config-conventional @commitlint/cz-commitlint
    npm install -g commitizen
    pre-commit install --hook-type pre-commit
    pre-commit install --hook-type commit-msg



