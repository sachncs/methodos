"""Tests for `methodos.service.security` and API-key authentication over HTTP."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from methodos.service import ApiApplication, ApiKeyAuthenticator, ApiKeyRoles, RequestValidator
from methodos.storage import FilesystemRepository, SQLiteRepository
from tests.conftest import ScriptedLLM
from tests.service.support import ServiceTestCase


class TestRequestValidator:
    def test_production_mode_requires_authentication(self) -> None:
        with pytest.raises(ValueError, match="requires METHODOS_API_KEYS"):
            RequestValidator.runtime_mode(
                "production",
                authenticated=False,
            )

    def test_production_mode_rejects_filesystem_persistence(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="requires SQLite or Postgres"):
            RequestValidator.shared_persistence(
                "production", FilesystemRepository(root=tmp_path / "files")
            )

    def test_production_mode_rejects_weak_credentials(self) -> None:
        with pytest.raises(ValueError, match="at least 16 characters"):
            RequestValidator.runtime_mode(
                "production",
                authenticated=True,
                credentials=("short",),
            )

    def test_production_mode_requires_explicit_roles(self) -> None:
        with pytest.raises(ValueError, match="explicit roles"):
            RequestValidator.runtime_mode(
                "production",
                authenticated=True,
                credentials=("x" * 16,),
            )

    @pytest.mark.parametrize("mode", ["development", "test", "staging", "production"])
    def test_runtime_mode_accepts_known_modes(self, mode: str) -> None:
        authenticated = mode in {"staging", "production"}
        credentials = ("x" * 16,) if authenticated else ()
        role_keys = frozenset(credentials)
        assert (
            RequestValidator.runtime_mode(
                mode,
                authenticated=authenticated,
                credentials=credentials,
                role_keys=role_keys,
            )
            == mode
        )

    def test_runtime_mode_rejects_unknown_mode(self) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            RequestValidator.runtime_mode("preview", authenticated=False)

    @pytest.mark.parametrize("value", ["", "bad/id", "a" * 129])
    def test_rejects_invalid_graph_ids(self, value: str) -> None:
        with pytest.raises(HTTPException, match="invalid graph_id"):
            RequestValidator.graph_id(value)

    @pytest.mark.parametrize("value", ["", "bad tenant", "a" * 65])
    def test_rejects_invalid_tenant_ids(self, value: str) -> None:
        with pytest.raises(ValueError, match="tenant identifier"):
            RequestValidator.tenant_id(value)

    @pytest.mark.parametrize("value", ["", "contains spaces", "a" * 129])
    def test_rejects_invalid_idempotency_keys(self, value: str) -> None:
        with pytest.raises(HTTPException, match="invalid Idempotency-Key"):
            RequestValidator.idempotency_key(value)
        assert RequestValidator.idempotency_key(None) is None

    def test_invalid_cors_origin_fails_fast(self) -> None:
        with pytest.raises(ValueError, match="invalid CORS origin"):
            RequestValidator.cors_origins(["https://console.example/path"], authenticated=False)

    @pytest.mark.parametrize("authenticated", [True, False])
    def test_wildcard_cors_origin_fails_fast(self, authenticated: bool) -> None:
        with pytest.raises(ValueError, match=r"wildcard|explicit origin"):
            RequestValidator.cors_origins(["*"], authenticated=authenticated)

    def test_shared_persistence_accepts_durable_or_local_modes(self, tmp_path: Path) -> None:
        RequestValidator.shared_persistence(
            "production", SQLiteRepository(db_path=tmp_path / "x.db")
        )
        RequestValidator.shared_persistence(
            "development", FilesystemRepository(root=tmp_path / "files")
        )

    def test_request_id_keeps_safe_values(self) -> None:
        assert RequestValidator.request_id("request-1") == "request-1"
        assert len(RequestValidator.request_id(None)) == 36

    @pytest.mark.parametrize(("if_match", "status_code"), [(None, 428), ("old", 400), ("-1", 400)])
    def test_if_match_revision_rejects_bad_headers(
        self, if_match: str | None, status_code: int
    ) -> None:
        with pytest.raises(HTTPException) as raised:
            RequestValidator.if_match_revision(if_match)
        assert raised.value.status_code == status_code

    def test_if_match_revision_accepts_quoted_revision(self) -> None:
        assert RequestValidator.if_match_revision('"3"') == 3

    def test_cors_origins_returns_valid_origins(self) -> None:
        origins = ["https://a.example", "http://b.example:8080"]
        assert RequestValidator.cors_origins(origins, authenticated=True) == tuple(origins)


class TestApiKeyRoles:
    def test_parse_api_key_roles(self) -> None:
        assert ApiKeyRoles.parse("read=reader,ops=operator|writer").roles_by_key == {
            "read": frozenset({"reader"}),
            "ops": frozenset({"operator", "writer"}),
        }
        with pytest.raises(ValueError, match="invalid key or role"):
            ApiKeyRoles.parse("read=unknown")
        with pytest.raises(ValueError, match="key=role"):
            ApiKeyRoles.parse("malformed")
        with pytest.raises(ValueError, match="duplicate"):
            ApiKeyRoles.parse("read=reader,read=writer")

    def test_rejects_roles_for_unconfigured_keys(self) -> None:
        with pytest.raises(ValueError, match="not configured"):
            ApiKeyRoles({"missing": frozenset({"reader"})}).validate_keys(("active",))

    def test_accepts_roles_for_configured_keys(self) -> None:
        ApiKeyRoles(
            {"reader-key": frozenset({"reader"}), "writer-key": frozenset({"writer"})}
        ).validate_keys(("reader-key", "writer-key"))


class TestApiKeyAuthentication(ServiceTestCase):
    def test_create_app_enforces_production_role_configuration(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        key = "production-key-1234"
        monkeypatch.setenv("METHODOS_ENV", "production")
        monkeypatch.setenv("METHODOS_API_KEYS", key)
        monkeypatch.setenv("METHODOS_API_KEY_ROLES", f"{key}=reader")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()

        with TestClient(app) as production_client:
            assert production_client.get("/v1/graphs/g1").status_code == 401
            assert (
                production_client.get("/v1/graphs/g1", headers={"x-api-key": key}).status_code
                == 200
            )

    def test_create_app_rejects_production_implicit_roles(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_ENV", "production")
        monkeypatch.setenv("METHODOS_API_KEYS", "production-key-1234")
        with pytest.raises(ValueError, match="explicit roles"):
            ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()

    def test_api_key_protects_non_public_routes(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_API_KEY", "test-secret")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as protected_client:
            assert protected_client.get("/v1/graphs/g1").status_code == 401
            assert (
                protected_client.get(
                    "/v1/graphs/g1", headers={"x-api-key": "test-secret"}
                ).status_code
                == 200
            )
            assert protected_client.get("/health").status_code == 200

    def test_overlapping_api_keys_support_rotation(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_API_KEYS", "old-secret,new-secret")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as protected_client:
            assert (
                protected_client.get(
                    "/v1/graphs/g1", headers={"x-api-key": "old-secret"}
                ).status_code
                == 200
            )
            assert (
                protected_client.get(
                    "/v1/graphs/g1", headers={"x-api-key": "new-secret"}
                ).status_code
                == 200
            )

    def test_explicit_roles_gate_mutations(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_API_KEYS", "read-secret,write-secret")
        monkeypatch.setenv(
            "METHODOS_API_KEY_ROLES",
            "read-secret=reader,write-secret=writer",
        )
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as protected_client:
            assert (
                protected_client.get(
                    "/v1/graphs/g1", headers={"x-api-key": "read-secret"}
                ).status_code
                == 200
            )
            denied = protected_client.post(
                "/v1/graphs", headers={"x-api-key": "read-secret"}, json={"id": "denied"}
            )
            assert denied.status_code == 403
            metrics = protected_client.get("/metrics")
            assert 'methodos_auth_failures_total{reason="forbidden"}' in metrics.text
            created = protected_client.post(
                "/v1/graphs",
                headers={"x-api-key": "write-secret"},
                json={"id": "created"},
            )
            assert created.status_code == 201

    def test_tenant_keys_isolate_graph_namespaces(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("METHODOS_API_KEY", raising=False)
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-a,beta:key-b")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as tenant_client:
            alpha_headers = {"x-api-key": "key-a", "x-tenant-id": "alpha"}
            beta_headers = {"x-api-key": "key-b", "x-tenant-id": "beta"}
            assert (
                tenant_client.post(
                    "/v1/graphs", headers=alpha_headers, json={"id": "shared"}
                ).status_code
                == 201
            )
            assert tenant_client.get("/v1/graphs/shared", headers=alpha_headers).status_code == 200
            assert tenant_client.get("/v1/graphs/shared", headers=beta_headers).status_code == 404
            assert (
                tenant_client.post(
                    "/v1/graphs", headers=beta_headers, json={"id": "shared"}
                ).status_code
                == 201
            )

    def test_tenant_key_cannot_claim_another_tenant(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("METHODOS_API_KEY", raising=False)
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-a,beta:key-b")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM()).build()
        with TestClient(app) as tenant_client:
            response = tenant_client.get(
                "/v1/graphs/g1",
                headers={"x-api-key": "key-a", "x-tenant-id": "beta"},
            )
        assert response.status_code == 403
        assert response.json()["code"] == "forbidden"


class TestApiKeyAuthenticator:
    @staticmethod
    def request(headers: dict[str, str]) -> Request:
        raw_headers = [(name.encode(), value.encode()) for name, value in headers.items()]
        return Request({"type": "http", "method": "GET", "path": "/", "headers": raw_headers})

    def test_disabled_without_keys(self) -> None:
        authenticator = ApiKeyAuthenticator()
        assert not authenticator.enabled
        assert not authenticator.tenant_scoped
        assert authenticator.authenticate(self.request({})) == "default"
        assert authenticator.storage_graph_id("default", "g1") == "g1"

    def test_tenant_keys_scope_storage_ids(self) -> None:
        authenticator = ApiKeyAuthenticator(tenant_keys={"alpha": "key-a"})
        request = self.request({"x-api-key": "key-a"})
        assert authenticator.authenticate(request) == "alpha"
        assert request.state.roles == frozenset({"writer"})
        assert authenticator.storage_graph_id("alpha", "g1") != "g1"

    def test_single_tenant_rejects_other_tenant_header(self) -> None:
        authenticator = ApiKeyAuthenticator(api_keys=("key",), tenant_id="acme")
        with pytest.raises(HTTPException) as raised:
            authenticator.authenticate(self.request({"x-api-key": "key", "x-tenant-id": "zeta"}))
        assert raised.value.status_code == 403

    def test_unknown_tenant_key_is_unauthorized(self) -> None:
        authenticator = ApiKeyAuthenticator(tenant_keys={"alpha": "key-a"})
        with pytest.raises(HTTPException) as raised:
            authenticator.authenticate(self.request({"x-api-key": "other"}))
        assert raised.value.status_code == 401

    def test_require_role_defaults_to_every_role(self) -> None:
        ApiKeyAuthenticator().require_role(self.request({}), "operator")

    def test_require_role_rejects_missing_role(self) -> None:
        request = self.request({})
        request.state.roles = frozenset({"reader"})
        with pytest.raises(HTTPException, match="writer role is required"):
            ApiKeyAuthenticator().require_role(request, "writer")
