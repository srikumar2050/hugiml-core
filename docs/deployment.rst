Deployment
==========

FastAPI inference server
------------------------

The inference server scores models saved with ``save_model()``. Sign the model
with ``HUGIML_MODEL_HMAC_KEY`` set in the training environment. Use a separate
token for API requests. A model calibrated with ``PatternEditor.calibrate()``
can be used in memory. The artifact format does not store its calibrator,
so ``save_model()`` rejects it.

Copy ``docker/.env.example`` to ``docker/.env`` and set
``HUGIML_MODEL_HMAC_KEY`` to the signing key, ``HUGIML_API_KEYS`` to the API
token, and ``HUGIML_MODEL_DIR`` to the directory containing ``model.hugiml``.
A relative model directory is resolved from ``docker/docker-compose.yml``.

.. code-block:: bash

   docker compose --env-file docker/.env -f docker/docker-compose.yml up --build -d

Set ``HUGIML_API_TOKEN`` in your shell to one token from ``HUGIML_API_KEYS``
and send it as a bearer token.

.. code-block:: bash

   curl -fsS http://127.0.0.1:8080/ready
   curl -fsS http://127.0.0.1:8080/predict \
     -H "Authorization: Bearer ${HUGIML_API_TOKEN}" \
     -H "Content-Type: application/json" \
     -d '{"instances": [{"age": 35, "savings": "moderate"}]}'

Use the feature names from the fitted model. Both prediction endpoints return
HTTP 504 without a partial result if the configured ``max_predict_ms`` budget
expires. A scoring operation that is already running can finish before the
server returns the timeout response.

Prometheus
----------

The ``/metrics`` endpoint uses bearer authentication. To enable Compose
monitoring, store one API token in a file containing only the token. Set
``HUGIML_PROMETHEUS_TOKEN_FILE`` in ``docker/.env`` to that file and ensure
the Prometheus container can read it. The default location is
``docker/prometheus.token``.

.. code-block:: bash

   docker compose --env-file docker/.env -f docker/docker-compose.yml \
     --profile monitoring up --build -d

Kubernetes
----------

The starter manifest in ``kubernetes/deployment.yaml`` reads API tokens from
``hugiml-auth`` and the signing key from ``hugiml-hmac``. Configure the
Prometheus scrape job for ``/metrics`` with one bearer token from
``hugiml-auth``. The readiness and liveness probes do not use a bearer token.
Review the model volume path, resource limits, and network policy before
deploying.

Production checklist
--------------------

* Pin ``hugiml-core`` and dependency versions.
* Save the trained model with ``save_model`` and record the model schema version.
* Export a model card and audit artifact.
* Capture calibration metrics and drift thresholds.
* Exercise prediction-time schema validation against representative production payloads.
* Configure monitoring, latency budgets, and rollback procedures.
* Validate any pattern-pruning actions and retain the pruning audit trail.
