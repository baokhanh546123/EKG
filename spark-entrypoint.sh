#!/usr/bin/env bash
set -Eeuo pipefail

# Ensure the virtual environment is used by all Spark Python processes.
export PATH="/opt/venv/bin:${PATH}"
export PYSPARK_PYTHON="/opt/venv/bin/python"
export PYSPARK_DRIVER_PYTHON="/opt/venv/bin/python"

# Avoid running Spark containers as root.
if [[ "$(id -u)" -eq 0 ]]; then
    echo "[ERROR] Spark container should not run as root." >&2
    exit 1
fi

# Bat xac thuc RPC cho moi tien trinh Spark (master, worker, driver) bang secret trong .env.
if [[ -n "${SPARK_AUTH_SECRET:-}" ]]; then
    conf_file="${SPARK_CONF_DIR:-/opt/spark/conf}/spark-defaults.conf"
    (
        umask 077
        printf 'spark.authenticate true\nspark.authenticate.secret %s\n' "${SPARK_AUTH_SECRET}" > "${conf_file}"
    )
else
    echo "[ERROR] SPARK_AUTH_SECRET is empty. Set it in .env." >&2
    exit 1
fi

echo "[INFO] Spark container starting..."
echo "[INFO] User: $(id)"
echo "[INFO] Python: $(command -v python)"
echo "[INFO] Python version: $(python --version 2>&1)"

exec "$@"