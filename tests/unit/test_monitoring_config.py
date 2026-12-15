"""Sanity checks for the monitoring config files, so a typo fails CI instead of the demo."""

import json
from pathlib import Path
from typing import Any

import yaml

MONITORING = Path(__file__).parents[2] / "monitoring"


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def test_alert_rules_include_high_error_rate() -> None:
    rules = load_yaml(MONITORING / "prometheus" / "alerts.yml")["groups"][0]["rules"]
    names = {rule["alert"] for rule in rules}

    assert "HighErrorRate" in names
    assert all("triagent_" in rule["expr"] or "up{" in rule["expr"] for rule in rules)


def test_prometheus_scrapes_the_api_service() -> None:
    config = load_yaml(MONITORING / "prometheus" / "prometheus.yml")
    targets = config["scrape_configs"][0]["static_configs"][0]["targets"]

    assert targets == ["api:8000"]
    assert config["rule_files"] == ["alerts.yml"]


def test_dashboard_panels_use_the_provisioned_datasource() -> None:
    datasource = load_yaml(MONITORING / "grafana/provisioning/datasources/prometheus.yml")
    uid = datasource["datasources"][0]["uid"]
    dashboard = json.loads((MONITORING / "grafana/dashboards/triagent.json").read_text())

    assert dashboard["panels"]
    for panel in dashboard["panels"]:
        if panel["type"] == "row":  # section headers have no queries
            continue
        assert panel["targets"], panel["title"]
        assert all(target["datasource"]["uid"] == uid for target in panel["targets"])
