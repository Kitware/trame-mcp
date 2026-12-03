trame-mcp: agent access to trame applications
===========================================================================

.. image:: https://github.com/Kitware/trame-mcp/actions/workflows/test_and_release.yml/badge.svg
    :target: https://github.com/Kitware/trame-mcp/actions/workflows/test_and_release.yml
    :alt: Test and Release


License
-----------------------------------------------------------

trame-mcp is made available under the Apache License, Version 2.0. For more
details, see `LICENSE <https://github.com/Kitware/trame-mcp/blob/main/LICENSE>`_.


Community
-----------------------------------------------------------

`Trame <https://kitware.github.io/trame/>`_ | `Discussions <https://github.com/Kitware/trame/discussions>`_ | `Issues <https://github.com/Kitware/trame/issues>`_ | `Contact Us <https://www.kitware.com/contact-us/>`_


Development
-----------------------------------------------------------

.. code-block:: bash

    # Create a venv and install the package with its development dependencies
    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"

    # Run the tests
    pytest

    # Install the commit checks, and run them
    pre-commit install
    pre-commit run --all-files
