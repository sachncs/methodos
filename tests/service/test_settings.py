"""Tests for `methodos.service.settings` and `methodos.service.budgets`."""

from __future__ import annotations

from pathlib import Path

import pytest

from methodos.llm import PostgresTokenBudget, ScopedTokenBudget, SQLiteTokenBudget
from methodos.service.budgets import (
    PostgresScopedBudgetFactory,
    ScopedBudgetFactory,
    SqliteScopedBudgetFactory,
)
from methodos.service.settings import EnvironmentReader, ServiceSettings, TokenBudgetSettings
from methodos.storage import FilesystemRepository, PostgresRepository, SQLiteRepository


class TestEnvironmentReader:
    @pytest.mark.parametrize("value", ["not-a-number", "-1", "inf", "nan"])
    def test_rejects_invalid_optional_nonnegative_float(self, value: str) -> None:
        reader = EnvironmentReader({"METHODOS_TEST_FLOAT": value})
        with pytest.raises(ValueError, match="METHODOS_TEST_FLOAT must be a non-negative number"):
            reader.optional_nonnegative_float("METHODOS_TEST_FLOAT")

    @pytest.mark.parametrize("value", ["not-a-number", "0", "-1", "inf", "nan"])
    def test_rejects_invalid_positive_float(self, value: str) -> None:
        reader = EnvironmentReader({"METHODOS_TEST_FLOAT": value})
        with pytest.raises(ValueError, match="METHODOS_TEST_FLOAT must be a positive number"):
            reader.positive_float("METHODOS_TEST_FLOAT", 1.0)

    @pytest.mark.parametrize("value", ["not-an-int", "0", "-1"])
    def test_rejects_invalid_positive_int(self, value: str) -> None:
        reader = EnvironmentReader({"METHODOS_TEST_INT": value})
        with pytest.raises(ValueError, match="METHODOS_TEST_INT must be a positive integer"):
            reader.optional_positive_int("METHODOS_TEST_INT")

    @pytest.mark.parametrize("value", ["ten", "1.5", "-1"])
    def test_rejects_invalid_nonnegative_int(self, value: str) -> None:
        reader = EnvironmentReader({"METHODOS_TEST_INT": value})
        with pytest.raises(ValueError, match="METHODOS_TEST_INT must be a non-negative integer"):
            reader.nonnegative_int("METHODOS_TEST_INT", 0)

    @pytest.mark.parametrize("value", ["ten", "0", "-1"])
    def test_rejects_invalid_required_positive_int(self, value: str) -> None:
        reader = EnvironmentReader({"METHODOS_TEST_INT": value})
        with pytest.raises(ValueError, match="METHODOS_TEST_INT must be a positive integer"):
            reader.positive_int("METHODOS_TEST_INT", 1)

    def test_integers_strip_whitespace_and_default_when_blank(self) -> None:
        reader = EnvironmentReader({"A": "  ", "B": " 12 "})
        assert reader.nonnegative_int("A", 3) == 3
        assert reader.positive_int("A", 4) == 4
        assert reader.nonnegative_int("B", 0) == 12
        assert reader.positive_int("UNSET", 5) == 5

    def test_blank_values_use_defaults(self) -> None:
        reader = EnvironmentReader({"A": "  ", "B": ""})
        assert reader.optional_positive_int("A") is None
        assert reader.optional_nonnegative_float("B") is None
        assert reader.positive_float("A", 2.5) == 2.5
        assert reader.positive_float("UNSET", 3.0) == 3.0

    def test_parses_values_and_items(self) -> None:
        reader = EnvironmentReader({"N": " 7 ", "F": "0", "P": "1.5", "L": " a, ,b ,"})
        assert reader.optional_positive_int("N") == 7
        assert reader.optional_nonnegative_float("F") == 0.0
        assert reader.positive_float("P", 9.0) == 1.5
        assert reader.items("L") == ("a", "b")

    def test_defaults_to_process_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("METHODOS_TEST_TEXT", " value ")
        assert EnvironmentReader.of(None).text("METHODOS_TEST_TEXT") == "value"


class TestServiceSettings:
    def test_defaults_for_an_empty_environment(self) -> None:
        settings = ServiceSettings.from_env({})
        assert settings == ServiceSettings()
        assert not settings.authenticated

    def test_reads_every_variable(self) -> None:
        key = "k" * 16
        settings = ServiceSettings.from_env(
            {
                "METHODOS_API_KEYS": f" {key} ,",
                "METHODOS_API_KEY_ROLES": f"{key}=operator",
                "METHODOS_TENANT_ID": "acme",
                "METHODOS_ENV": " Production ",
                "METHODOS_RATE_LIMIT_PER_MINUTE": "5",
                "METHODOS_MAX_BODY_BYTES": "64",
                "METHODOS_BODY_READ_TIMEOUT_SECONDS": "2.5",
                "METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS": "7.5",
                "METHODOS_CORS_ORIGINS": "https://console.example",
            }
        )
        assert settings.api_keys == (key,)
        assert settings.tenant_id == "acme"
        assert settings.environment == "production"
        assert settings.rate_limit_per_minute == 5
        assert settings.max_body_bytes == 64
        assert settings.body_read_timeout_seconds == 2.5
        assert settings.body_read_total_timeout_seconds == 7.5
        assert settings.cors_origins == ("https://console.example",)
        assert settings.api_key_roles.for_key(key) == frozenset({"operator"})
        assert settings.authenticated

    @pytest.mark.parametrize(
        "environ",
        [{"METHODOS_API_KEY": "removed"}, {"METHODOS_API_KEY": "a", "METHODOS_API_KEYS": "b"}],
    )
    def test_removed_single_api_key_variable_is_rejected(self, environ: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="METHODOS_API_KEY is not read; set METHODOS_API_KEYS"):
            ServiceSettings.from_env(environ)

    def test_blank_integer_variables_use_defaults(self) -> None:
        settings = ServiceSettings.from_env(
            {"METHODOS_RATE_LIMIT_PER_MINUTE": "", "METHODOS_MAX_BODY_BYTES": " 2048 "}
        )
        assert settings.rate_limit_per_minute == 0
        assert settings.max_body_bytes == 2048

    def test_tenant_keys_replace_api_keys_as_credentials(self) -> None:
        settings = ServiceSettings.from_env(
            {"METHODOS_API_KEYS": "single", "METHODOS_TENANT_KEYS": "alpha:key-a, beta:key-b"}
        )
        assert dict(settings.tenant_keys) == {"alpha": "key-a", "beta": "key-b"}
        assert settings.api_keys == ("single",)

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ("alpha", "comma-separated tenant:key pairs"),
            ("alpha:key,", "comma-separated tenant:key pairs"),
            ("alpha: ", "cannot contain empty keys"),
            ("alpha:a,alpha:b", "duplicate tenant id: alpha"),
            ("alpha:same,beta:same", "key of tenant beta is already assigned to tenant alpha"),
            ("bad tenant:key", "tenant identifier pattern"),
        ],
    )
    def test_rejects_invalid_tenant_keys(self, raw: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            ServiceSettings.from_env({"METHODOS_TENANT_KEYS": raw})

    @pytest.mark.parametrize(
        ("environ", "message"),
        [
            (
                {"METHODOS_RATE_LIMIT_PER_MINUTE": "-1"},
                "METHODOS_RATE_LIMIT_PER_MINUTE must be a non-negative integer",
            ),
            (
                {"METHODOS_RATE_LIMIT_PER_MINUTE": "ten"},
                "METHODOS_RATE_LIMIT_PER_MINUTE must be a non-negative integer",
            ),
            (
                {"METHODOS_MAX_BODY_BYTES": "0"},
                "METHODOS_MAX_BODY_BYTES must be a positive integer",
            ),
            (
                {"METHODOS_MAX_BODY_BYTES": "1mb"},
                "METHODOS_MAX_BODY_BYTES must be a positive integer",
            ),
            ({"METHODOS_BODY_READ_TIMEOUT_SECONDS": "0"}, "must be a positive number"),
            (
                {"METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS": "nan"},
                "METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS must be a positive number",
            ),
            ({"METHODOS_CORS_ORIGINS": "https://console.example/path"}, "invalid CORS origin"),
            ({"METHODOS_TENANT_ID": "bad tenant"}, "tenant identifier pattern"),
            ({"METHODOS_API_KEY_ROLES": "ghost=reader"}, "not configured"),
            ({"METHODOS_ENV": "production"}, "requires METHODOS_API_KEYS"),
        ],
    )
    def test_rejects_invalid_values(self, environ: dict[str, str], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            ServiceSettings.from_env(environ)


class TestTokenBudgetSettings:
    def test_disabled_without_variables(self) -> None:
        settings = TokenBudgetSettings.from_env({})
        assert settings.limits() is None
        assert settings.pricing() is None

    def test_pricing_requires_a_token_budget(self) -> None:
        settings = TokenBudgetSettings.from_env({"METHODOS_TOKEN_BUDGET_COST_USD": "1"})
        with pytest.raises(ValueError, match="must be set when pricing is configured"):
            settings.limits()

    def test_limits_must_be_set_together(self) -> None:
        settings = TokenBudgetSettings.from_env({"METHODOS_TOKEN_BUDGET_TOTAL": "100"})
        with pytest.raises(ValueError, match="must be set together"):
            settings.limits()

    def test_pricing_requires_all_price_fields(self) -> None:
        settings = TokenBudgetSettings.from_env(
            {
                "METHODOS_TOKEN_BUDGET_TOTAL": "100",
                "METHODOS_TOKEN_BUDGET_INPUT": "40",
                "METHODOS_TOKEN_BUDGET_COST_USD": "1",
                "METHODOS_TOKEN_PRICE_INPUT_PER_1K_USD": "0.01",
            }
        )
        assert settings.limits() == (100, 40)
        with pytest.raises(ValueError, match="must be set together"):
            settings.pricing()

    def test_builds_pricing(self) -> None:
        settings = TokenBudgetSettings(
            max_total_tokens=100,
            max_input_tokens=40,
            max_total_cost_usd=0.5,
            input_cost_per_1k_usd=0.5,
            output_cost_per_1k_usd=1.0,
        )
        pricing = settings.pricing()
        assert pricing is not None
        assert pricing.max_total_cost_usd == 0.5


class TestScopedBudgetFactory:
    LIMITS = TokenBudgetSettings(max_total_tokens=100, max_input_tokens=40)

    def test_returns_none_when_disabled(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "budget.db")
        assert ScopedBudgetFactory.scoped_budget(TokenBudgetSettings(), repo) is None

    def test_sqlite_repository_uses_sqlite_budgets(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "budget.db")
        scoped = ScopedBudgetFactory.scoped_budget(self.LIMITS, repo)
        assert isinstance(scoped, ScopedTokenBudget)
        assert isinstance(scoped.budget_factory, SqliteScopedBudgetFactory)
        budget = scoped.budget_for("acme:g1")
        assert isinstance(budget, SQLiteTokenBudget)
        assert budget.key == "llm:acme:g1"

    def test_postgres_repository_uses_postgres_budgets(self) -> None:
        repo = PostgresRepository(dsn="postgresql://methodos@localhost:1/unused")
        scoped = ScopedBudgetFactory.scoped_budget(self.LIMITS, repo)
        assert isinstance(scoped, ScopedTokenBudget)
        assert isinstance(scoped.budget_factory, PostgresScopedBudgetFactory)
        budget = scoped.budget_for("acme:g1")
        assert isinstance(budget, PostgresTokenBudget)
        assert budget.key == "llm:acme:g1"

    def test_rejects_filesystem_repository(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path / "files")
        with pytest.raises(ValueError, match="require PGRAPH_BACKEND=sqlite or postgres"):
            ScopedBudgetFactory.scoped_budget(self.LIMITS, repo)

    def test_base_factory_has_no_backend(self) -> None:
        factory = ScopedBudgetFactory(max_total_tokens=1, max_input_tokens=1)
        with pytest.raises(NotImplementedError):
            factory("scope")
