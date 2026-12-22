import unittest
import zipfile
from tempfile import TemporaryDirectory
import os
from unittest.mock import patch, MagicMock

from vespa.configuration.query_profiles import field, query_profile, query_profile_type
from vespa.deployment import DataplaneTokenInfo, DataplaneTokenVersion, VespaCloud
from vespa.package import (
    PRODUCTION_TEST_FILE,
    ApplicationPackage,
    AuthClient,
    Delay,
    DeploymentConfiguration,
    Parameter,
    ProductionTest,
    Region,
    Test,
)


class TestVespaCloud(unittest.TestCase):
    def setUp(self):
        self.tenant = "test-tenant"
        self.application = "test-app"
        self.application_package = MagicMock()
        # Mock ._try_get_access_token to avoid requests
        VespaCloud._try_get_access_token = MagicMock(return_value="fake_access_token")

        self.vespa_cloud = VespaCloud(
            tenant=self.tenant,
            application=self.application,
            application_package=self.application_package,
        )

    def test_to_application_zip_includes_production_tests(self):
        app_package = ApplicationPackage(
            name="test",
            deployment_config=DeploymentConfiguration(
                environment="prod",
                steps=[
                    Region("aws-us-east-1c"),
                    Delay(minutes=5),
                    Test("aws-us-east-1c"),
                ],
            ),
            production_tests=[
                ProductionTest(
                    metric="cpu-utilization-container", duration="5m", max=85
                )
            ],
        )
        self.vespa_cloud.application_package = app_package
        self.vespa_cloud.data_certificate = MagicMock()
        self.vespa_cloud.data_certificate.public_bytes.return_value = b"cert"
        with TemporaryDirectory() as tmp:
            buffer = self.vespa_cloud._to_application_zip(disk_folder=tmp)
        with zipfile.ZipFile(buffer) as zf:
            self.assertIn("deployment.xml", zf.namelist())
            self.assertEqual(
                app_package.production_tests_to_text,
                zf.read(PRODUCTION_TEST_FILE).decode(),
            )

    def test_to_application_zip_includes_query_profile_config(self):
        app_package = ApplicationPackage(
            name="test",
            query_profile_config=[
                query_profile(field(30, name="hits"), id="default", type="root"),
                query_profile_type(
                    field(name="ranking.features.query(q)", type="tensor<float>(x[3])"),
                    id="root",
                ),
            ],
        )
        self.vespa_cloud.application_package = app_package
        self.vespa_cloud.data_certificate = MagicMock()
        self.vespa_cloud.data_certificate.public_bytes.return_value = b"cert"
        with TemporaryDirectory() as tmp:
            buffer = self.vespa_cloud._to_application_zip(disk_folder=tmp)
        profile, profile_type = app_package.query_profile_config
        with zipfile.ZipFile(buffer) as zf:
            self.assertEqual(
                profile.xml, zf.read("search/query-profiles/default.xml").decode()
            )
            self.assertEqual(
                profile_type.xml,
                zf.read("search/query-profiles/types/root.xml").decode(),
            )

    def test_to_application_zip_added_query_profile_replaces_default(self):
        app_package = ApplicationPackage(name="test")
        app_package.add_query_profile(
            query_profile(field(30, name="hits"), id="default")
        )
        self.vespa_cloud.application_package = app_package
        self.vespa_cloud.data_certificate = MagicMock()
        self.vespa_cloud.data_certificate.public_bytes.return_value = b"cert"
        with TemporaryDirectory() as tmp:
            buffer = self.vespa_cloud._to_application_zip(disk_folder=tmp)
        with zipfile.ZipFile(buffer) as zf:
            names = zf.namelist()
            self.assertEqual(1, names.count("search/query-profiles/default.xml"))
            self.assertEqual(
                app_package.query_profile_config[0].xml,
                zf.read("search/query-profiles/default.xml").decode(),
            )
            self.assertIn("search/query-profiles/types/root.xml", names)

    @patch("vespa.deployment.VespaCloud._start_prod_deployment", return_value=7)
    def test_deploy_to_prod_validates_production_tests_before_submitting(
        self, mock_start
    ):
        with TemporaryDirectory() as tmp:
            test_dir = os.path.join(tmp, "tests", "production-test")
            os.makedirs(test_dir)
            with open(os.path.join(test_dir, "bad.json"), "w") as f:
                f.write(
                    '{"name": "typo", "metric": "cpu-utilisation-container", "duration": "5m", "max": 85}'
                )
            with self.assertRaisesRegex(
                ValueError, "Invalid test 'typo' in .*bad.json"
            ):
                self.vespa_cloud.deploy_to_prod(application_root=tmp)
            mock_start.assert_not_called()

            with open(os.path.join(test_dir, "bad.json"), "w") as f:
                f.write(
                    '{"name": "ok", "metric": "cpu-utilization-container", "duration": "5m", "max": 85}'
                )
            self.assertEqual(7, self.vespa_cloud.deploy_to_prod(application_root=tmp))
            mock_start.assert_called_once()

    @patch("vespa.deployment.VespaCloud._start_prod_deployment", return_value=7)
    def test_deploy_to_prod_passes_skip_tests(self, mock_start):
        with TemporaryDirectory() as tmp:
            self.vespa_cloud.deploy_to_prod(application_root=tmp, skip_tests=True)
        self.assertTrue(mock_start.call_args.kwargs["skip_tests"])

    @patch("vespa.deployment.VespaCloud._request", return_value={"build": 44})
    @patch(
        "vespa.deployment.VespaCloud.read_app_package_from_disk", return_value=b"zip"
    )
    @patch("vespa.deployment.VespaCloud._write_certificate")
    def test_start_prod_deployment_submit_options(
        self, mock_write_cert, mock_read_app, mock_request
    ):
        self.vespa_cloud.application_package = None
        self.vespa_cloud.control_plane_auth_method = "access_token"
        self.vespa_cloud.control_plane_access_token = "fake_access_token"
        with TemporaryDirectory() as tmp:
            self.assertEqual(44, self.vespa_cloud._start_prod_deployment(tmp))
            body = mock_request.call_args.kwargs["body"].getvalue()
            self.assertNotIn(b"skipTests", body)

            self.vespa_cloud._start_prod_deployment(tmp, skip_tests=True)
            body = mock_request.call_args.kwargs["body"].getvalue()
            self.assertIn(b'"skipTests": true', body)

    @patch("vespa.deployment.VespaCloud._request")
    def test_wait_for_prod_deployment_names_failed_production_test(self, mock_request):
        mock_request.return_value = {
            "deployed": False,
            "status": "deploying",
            "hasFailed": True,
            "jobs": [
                {"jobName": "production-aws-us-east-1c", "runStatus": "success"},
                {
                    "jobName": "test-aws-us-east-1c",
                    "runStatus": "testFailure",
                    "url": "https://console.vespa-cloud.com/tenant/t/application/a/prod/deployment/run/test-aws-us-east-1c/3",
                },
                {"jobName": "production-aws-eu-west-1a", "runStatus": "running"},
            ],
        }
        with self.assertRaises(RuntimeError) as ctx:
            self.vespa_cloud.wait_for_prod_deployment(456)
        message = str(ctx.exception)
        self.assertIn(
            "test-aws-us-east-1c: testFailure (https://console.vespa-cloud.com", message
        )
        self.assertIn("A production test failed its metric check", message)
        self.assertNotIn("production-aws-us-east-1c", message)

    @patch("vespa.deployment.VespaCloud._read_private_key")
    @patch("vespa.deployment.VespaCloud._load_certificate_pair")
    def test_initialization_no_disk_package(self, mock_load_cert, mock_read_key):
        mock_read_key.return_value = MagicMock()
        mock_load_cert.return_value = (MagicMock(), MagicMock())

        # This should raise ValueError since none of disk_folder and application_package are provided
        with self.assertRaises(ValueError):
            _vespa_cloud = VespaCloud(self.tenant, self.application)

    @patch("vespa.deployment.VespaCloud.get_dev_region", return_value="dev-region")
    @patch("vespa.deployment.VespaCloud._request")
    def test_get_all_endpoints(self, mock_request, mock_dev_region):
        mock_endpoints = [
            {"url": "https://endpoint1.vespa.oath.cloud:4443", "authMethod": "mtls"},
            {"url": "https://endpoint2.vespa.oath.cloud:4443", "authMethod": "token"},
        ]
        mock_request.return_value = {"endpoints": mock_endpoints}

        endpoints = self.vespa_cloud.get_all_endpoints()

        self.assertEqual(endpoints, mock_endpoints)
        mock_request.assert_called_once()

    @patch("vespa.deployment.VespaCloud.get_all_endpoints")
    def test_get_mtls_endpoint(self, mock_get_all_endpoints):
        mock_endpoints = [
            {"url": "https://endpoint1.vespa.oath.cloud:4443", "authMethod": "mtls"},
            {"url": "https://endpoint2.vespa.oath.cloud:4443", "authMethod": "token"},
        ]
        mock_get_all_endpoints.return_value = mock_endpoints

        mtls_endpoint = self.vespa_cloud.get_mtls_endpoint()

        self.assertEqual(mtls_endpoint, "https://endpoint1.vespa.oath.cloud:4443")

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_private_services(self, mock_request):
        mock_response = {
            "privateServices": [
                {
                    "allowedUrns": [
                        {"type": "aws-private-link", "urn": "arn:aws:iam::123456:root"}
                    ],
                    "authMethods": ["mtls"],
                    "cluster": "default",
                    "endpoints": [],
                    "serviceId": "com.amazonaws.vpce.us-east-1.vpce-svc-abc123",
                    "type": "aws-private-link",
                }
            ]
        }
        mock_request.return_value = mock_response

        result = self.vespa_cloud.get_private_services()

        self.assertEqual(result, mock_response)
        mock_request.assert_called_once_with(
            "GET",
            "/application/v4/tenant/test-tenant/application/test-app/instance/default/environment/dev/region/aws-us-east-1c/private-services",
        )

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_app_package_contents(self, mock_request):
        mock_request.return_value = [
            "https://endpoint/content/README.md",
            "https://endpoint/content/schemas/music.sd",
        ]
        result = self.vespa_cloud.get_app_package_contents(
            "instance", region="region", environment="env"
        )
        self.assertIsInstance(result, list)
        self.assertIn("https://endpoint/content/README.md", result)

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_schemas(self, mock_request):
        # First call returns the list of schema endpoints
        # Next calls return the content for each schema
        # _request returns strings (via response.text), not bytes
        mock_request.side_effect = [
            ["schemas/schema1.sd", "schemas/schema2.sd"],  # First call
            "schema1 content",  # Second call (for schema1)
            "schema2 content",  # Third call (for schema2)
        ]
        result = self.vespa_cloud.get_schemas("instance", "region", "env")
        self.assertIsInstance(result, dict)
        self.assertIn("schema1 content", result.values())
        self.assertIn("schema2 content", result.values())
        self.assertTrue(
            all(isinstance(schema_content, str) for schema_content in result.values())
        )
        self.assertTrue(
            all(isinstance(schema_name, str) for schema_name in result.keys())
        )

    @patch("vespa.deployment.VespaCloud.get_app_package_contents")
    @patch("vespa.deployment.VespaCloud._request")
    def test_download_app_package_content(self, mock_request, mock_get_app):
        mock_get_app.return_value = ["https://endpoint/content/README.md"]
        mock_request.return_value = b"file content"

        with TemporaryDirectory() as temp_dir:
            self.vespa_cloud.download_app_package_content(
                temp_dir, instance="instance", region="region", environment="env"
            )
            expected_file = os.path.join(temp_dir, "README.md")
            self.assertTrue(os.path.exists(expected_file))

    @patch("vespa.deployment.VespaCloud._request")
    def test_follow_deployment_success(self, mock_request):
        mock_request.side_effect = [
            {"active": True, "log": {}, "lastId": 1},
            {"active": True, "log": {}, "lastId": 2},
            {"active": False, "status": "success", "log": {}, "lastId": 3},
        ]

        self.vespa_cloud._follow_deployment("default", "dev-us-east-1", 123)

        self.assertEqual(mock_request.call_count, 3)

    @patch("vespa.deployment.VespaCloud._request")
    def test_follow_deployment_failure(self, mock_request):
        mock_request.side_effect = [
            {"active": True, "log": {}, "lastId": 1},
            {"active": False, "status": "error", "log": {}, "lastId": 2},
        ]

        with self.assertRaises(RuntimeError):
            self.vespa_cloud._follow_deployment("default", "dev-us-east-1", 123)

    @patch("vespa.deployment.VespaCloud._request")
    def test_check_production_build_status_deployed(self, mock_request):
        mock_request.return_value = {"deployed": True, "status": "done"}

        status = self.vespa_cloud.check_production_build_status(456)

        self.assertEqual(status, {"deployed": True, "status": "done"})
        mock_request.assert_called_once_with(
            "GET",
            "/application/v4/tenant/test-tenant/application/test-app/build-status/456",
        )

    @patch("vespa.deployment.VespaCloud._request")
    def test_check_production_build_status_deploying(self, mock_request):
        mock_request.return_value = {"deployed": False, "status": "deploying"}

        status = self.vespa_cloud.check_production_build_status(456)

        self.assertEqual(status, {"deployed": False, "status": "deploying"})

    @patch("vespa.deployment.VespaCloud._request")
    def test_wait_for_prod_deployment_raises_on_failed_job(self, mock_request):
        mock_request.return_value = {
            "deployed": False,
            "status": "deploying",
            "hasFailed": True,
            "jobs": [
                {"jobName": "production-us-central-1", "runStatus": "success"},
                {"jobName": "production-us-east-3", "runStatus": "deploymentFailed"},
            ],
        }

        with self.assertRaises(RuntimeError) as ctx:
            self.vespa_cloud.wait_for_prod_deployment(456)
        self.assertIn("Deployment has failed", str(ctx.exception))

    @patch("vespa.deployment.VespaCloud._request")
    def test_wait_for_prod_deployment_hasFailed_sticky_during_retry(self, mock_request):
        """hasFailed stays true even when the system retries (latest run is 'running')."""
        mock_request.side_effect = [
            # Poll 1: system is retrying — latest run is running, but hasFailed is sticky
            {
                "deployed": False,
                "status": "deploying",
                "hasFailed": True,
                "jobs": [{"jobName": "staging-test", "runStatus": "running"}],
            },
        ]
        with self.assertRaises(RuntimeError):
            self.vespa_cloud.wait_for_prod_deployment(456)
        # Exits immediately on hasFailed, does not hang waiting for retry
        self.assertEqual(mock_request.call_count, 1)

    @patch("vespa.deployment.VespaCloud._try_get_access_token")
    def test_try_get_access_token(self, mock_get_token):
        mock_get_token.return_value = "fake_access_token"

        token = self.vespa_cloud._try_get_access_token()

        self.assertEqual(token, "fake_access_token")

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_endpoint_auth_method(self, mock_request):
        mock_request.return_value = {
            "endpoints": [
                {
                    "url": "https://endpoint1.vespa.oath.cloud:4443",
                    "authMethod": "mtls",
                },
                {
                    "url": "https://endpoint2.vespa.oath.cloud:4443",
                    "authMethod": "token",
                },
            ]
        }

        auth_method = self.vespa_cloud.get_endpoint_auth_method(
            "https://endpoint2.vespa.oath.cloud:4443"
        )

        self.assertEqual(auth_method, "token")

    @patch("vespa.deployment.VespaCloud.get_all_endpoints")
    def test_get_token_endpoint(self, mock_get_all_endpoints):
        mock_get_all_endpoints.return_value = [
            {"url": "https://endpoint1.vespa.oath.cloud:4443", "authMethod": "mtls"},
            {"url": "https://endpoint2.vespa.oath.cloud:4443", "authMethod": "token"},
        ]

        token_endpoint = self.vespa_cloud.get_token_endpoint()

        self.assertEqual(token_endpoint, "https://endpoint2.vespa.oath.cloud:4443")

    @patch("vespa.deployment.VespaCloud._load_certificate_pair")
    def test_load_certificate_pair(self, mock_load_cert):
        mock_private_key = MagicMock()
        mock_certificate = MagicMock()
        mock_load_cert.return_value = (mock_private_key, mock_certificate)

        private_key, certificate = self.vespa_cloud._load_certificate_pair()

        self.assertEqual(private_key, mock_private_key)
        self.assertEqual(certificate, mock_certificate)

    @patch("subprocess.run")
    def test_check_vespacli_available(self, mock_run):
        mock_run.return_value.stdout = b"Vespa CLI version 1.0.0"

        is_available = self.vespa_cloud._check_vespacli_available()

        self.assertTrue(is_available)

    @patch("subprocess.run")
    def test_check_vespacli_not_available(self, mock_run):
        mock_run.side_effect = FileNotFoundError()

        is_available = self.vespa_cloud._check_vespacli_available()

        self.assertFalse(is_available)

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_last_deployable(self, mock_request):
        mock_request.return_value = {
            "builds": [
                {"build": 456, "deployable": True},
                {"build": 455, "deployable": False},
                {"build": 454, "deployable": True},
            ]
        }

        last_deployable = self.vespa_cloud._get_last_deployable(456)

        self.assertEqual(last_deployable, 456)

    @patch("vespa.deployment.VespaCloud._request")
    def test_get_last_deployable_no_deployable(self, mock_request):
        mock_request.return_value = {
            "builds": [
                {"build": 456, "deployable": False},
                {"build": 455, "deployable": False},
                {"build": 454, "deployable": False},
            ]
        }

        with self.assertRaises(Exception):
            self.vespa_cloud._get_last_deployable(456)


class TestVaultAccessRules(unittest.TestCase):
    def setUp(self):
        self.tenant = "test-tenant"
        self.application = "test-app"
        self.application_package = MagicMock()
        VespaCloud._try_get_access_token = MagicMock(return_value="fake_access_token")
        self.vespa_cloud = VespaCloud(
            tenant=self.tenant,
            application=self.application,
            application_package=self.application_package,
        )

    # --- XML parsing tests ---

    def test_parse_vault_names_no_secrets(self):
        xml = "<services><container></container></services>"
        result = VespaCloud._parse_vault_names_from_services_xml(xml)
        self.assertEqual(result, set())

    def test_parse_vault_names_single_vault(self):
        xml = """<services>
          <container>
            <secrets>
              <openAiToken vault="my-vault" name="openai-key"/>
            </secrets>
          </container>
        </services>"""
        result = VespaCloud._parse_vault_names_from_services_xml(xml)
        self.assertEqual(result, {"my-vault"})

    def test_parse_vault_names_multiple_vaults(self):
        xml = """<services>
          <container>
            <secrets>
              <openAiToken vault="vault-a" name="key-1"/>
              <cohereToken vault="vault-b" name="key-2"/>
            </secrets>
          </container>
        </services>"""
        result = VespaCloud._parse_vault_names_from_services_xml(xml)
        self.assertEqual(result, {"vault-a", "vault-b"})

    def test_parse_vault_names_multiple_secrets_blocks(self):
        xml = """<services>
          <container id="c1">
            <secrets>
              <token vault="vault-1" name="key-1"/>
            </secrets>
          </container>
          <container id="c2">
            <secrets>
              <token vault="vault-2" name="key-2"/>
            </secrets>
          </container>
        </services>"""
        result = VespaCloud._parse_vault_names_from_services_xml(xml)
        self.assertEqual(result, {"vault-1", "vault-2"})

    def test_parse_vault_names_malformed_xml(self):
        xml = "<services><not-closed>"
        result = VespaCloud._parse_vault_names_from_services_xml(xml)
        self.assertEqual(result, set())

    # --- Vault rule checking tests ---

    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_rule_already_has_access(self, mock_request):
        mock_request.return_value = {
            "rules": [
                {
                    "id": 0,
                    "application": "test-app",
                    "contexts": [VespaCloud.secret_store_dev_alias],
                },
            ]
        }
        self.vespa_cloud._ensure_vault_access_rule("my-vault")
        # Should only GET, no PUT (no CSRF fetch either)
        mock_request.assert_called_once_with(
            "GET",
            "/tenant-secret/v1/tenant/test-tenant/vault/my-vault",
        )

    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_rule_needs_access(self, mock_request):
        mock_request.side_effect = [
            # GET response: no rules for this app
            {
                "rules": [
                    {
                        "id": 0,
                        "application": "other_app",
                        "contexts": [VespaCloud.secret_store_dev_alias],
                    },
                ]
            },
            # GET CSRF token
            {"token": "fake-csrf-token"},
            # PUT response: MessageResponse JSON
            {"message": "Set access rules for tenant test-tenant, vault my-vault"},
        ]
        self.vespa_cloud._ensure_vault_access_rule("my-vault")
        self.assertEqual(mock_request.call_count, 3)
        # Verify CSRF fetch
        self.assertEqual(mock_request.call_args_list[1][0], ("GET", "/csrf/v1"))
        # Verify PUT call
        put_call = mock_request.call_args_list[2]
        self.assertEqual(put_call[0][0], "PUT")
        self.assertEqual(
            put_call[0][2]["rules"],
            [
                {
                    "id": 0,
                    "application": "other_app",
                    "contexts": [VespaCloud.secret_store_dev_alias],
                },
                {
                    "id": 1,
                    "application": "test-app",
                    "contexts": [VespaCloud.secret_store_dev_alias],
                },
            ],
        )
        self.assertEqual(put_call[0][3]["vespa-csrf-token"], "fake-csrf-token")

    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_rule_empty_rules(self, mock_request):
        mock_request.side_effect = [
            {"rules": []},
            # GET CSRF token
            {"token": "fake-csrf-token"},
            # PUT response: MessageResponse JSON
            {"message": "Set access rules for tenant test-tenant, vault my-vault"},
        ]
        self.vespa_cloud._ensure_vault_access_rule("my-vault")
        self.assertEqual(mock_request.call_count, 3)
        self.assertEqual(
            mock_request.call_args_list[2][0][2]["rules"],
            [
                {
                    "id": 0,
                    "application": "test-app",
                    "contexts": [VespaCloud.secret_store_dev_alias],
                }
            ],
        )

    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_rule_put_response_missing_rule(self, mock_request):
        mock_request.side_effect = [
            {"rules": []},
            # GET CSRF token
            {"token": "fake-csrf-token"},
            # PUT response: unexpected/missing message
            {},
        ]
        with self.assertRaises(RuntimeError):
            self.vespa_cloud._ensure_vault_access_rule("my-vault")

    # --- Error handling tests ---

    @patch("vespa.deployment.logging")
    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_for_dev_api_failure_warns(
        self, mock_request, mock_logging
    ):
        self.application_package.services_to_text = """<services>
          <container>
            <secrets>
              <token vault="failing-vault" name="key"/>
            </secrets>
          </container>
        </services>"""
        mock_request.side_effect = RuntimeError("API error")
        # Should not raise — just warn via logging
        self.vespa_cloud._ensure_vault_access_for_dev()
        mock_logging.warning.assert_called_once()
        warning_msg = mock_logging.warning.call_args[0][0]
        self.assertIn("Failed to set vault access rule", warning_msg)

    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_rule_api_key_raises(self, mock_request):
        """When auth is api_key and the rule is missing, ValueError is raised."""
        mock_request.return_value = {"rules": []}
        self.vespa_cloud.control_plane_auth_method = "api_key"
        with self.assertRaises(ValueError) as ctx:
            self.vespa_cloud._ensure_vault_access_rule("my-vault")
        self.assertIn(
            "API key authentication does not have permission", str(ctx.exception)
        )
        self.assertIn("key_location", str(ctx.exception))
        # Should only GET, no PUT attempted
        mock_request.assert_called_once()

    @patch("vespa.deployment.logging")
    @patch("vespa.deployment.VespaCloud._request")
    def test_ensure_vault_access_for_dev_api_key_raises(
        self, mock_request, mock_logging
    ):
        """ValueError from api_key auth check propagates (not caught as warning)."""
        self.application_package.services_to_text = """<services>
          <container>
            <secrets>
              <token vault="my-vault" name="key"/>
            </secrets>
          </container>
        </services>"""
        mock_request.return_value = {"rules": []}
        self.vespa_cloud.control_plane_auth_method = "api_key"
        with self.assertRaises(ValueError) as ctx:
            self.vespa_cloud._ensure_vault_access_for_dev()
        self.assertIn(
            "API key authentication does not have permission", str(ctx.exception)
        )
        mock_logging.warning.assert_not_called()

    # --- Integration: _ensure_vault_access_for_dev ---

    @patch("vespa.deployment.VespaCloud._ensure_vault_access_rule")
    def test_ensure_vault_access_for_dev_calls_per_vault(self, mock_ensure_rule):
        self.application_package.services_to_text = """<services>
          <container>
            <secrets>
              <t1 vault="vault-a" name="key-1"/>
              <t2 vault="vault-b" name="key-2"/>
            </secrets>
          </container>
        </services>"""
        self.vespa_cloud._ensure_vault_access_for_dev()
        called_vaults = sorted(call[0][0] for call in mock_ensure_rule.call_args_list)
        self.assertEqual(called_vaults, ["vault-a", "vault-b"])

    @patch("vespa.deployment.VespaCloud._ensure_vault_access_rule")
    def test_ensure_vault_access_for_dev_no_secrets(self, mock_ensure_rule):
        self.application_package.services_to_text = (
            "<services><container></container></services>"
        )
        self.vespa_cloud._ensure_vault_access_for_dev()
        mock_ensure_rule.assert_not_called()

    # --- _get_services_xml_content tests ---

    def test_get_services_xml_content_from_package(self):
        self.application_package.services_to_text = "<services/>"
        result = self.vespa_cloud._get_services_xml_content()
        self.assertEqual(result, "<services/>")

    def test_get_services_xml_content_from_disk(self):
        self.vespa_cloud.application_package = None
        with TemporaryDirectory() as tmp:
            services_path = os.path.join(tmp, "services.xml")
            with open(services_path, "w") as f:
                f.write("<services><container/></services>")
            self.vespa_cloud.application_root = tmp
            result = self.vespa_cloud._get_services_xml_content()
            self.assertEqual(result, "<services><container/></services>")

    def test_get_services_xml_content_none(self):
        self.vespa_cloud.application_package = None
        self.vespa_cloud.application_root = None
        result = self.vespa_cloud._get_services_xml_content()
        self.assertIsNone(result)


class TestDevRegion(unittest.TestCase):
    def setUp(self):
        self.application_package = MagicMock()
        VespaCloud._try_get_access_token = MagicMock(return_value="fake_access_token")
        self.vc = VespaCloud(
            tenant="t",
            application="a",
            application_package=self.application_package,
        )

    def test_default_region(self):
        self.assertEqual(self.vc.get_dev_region(), "aws-us-east-1c")

    def test_valid_region_passthrough(self):
        for region in VespaCloud.VALID_DEV_REGIONS:
            self.assertEqual(self.vc.get_dev_region(region), region)

    def test_invalid_region_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self.vc.get_dev_region("invalid-region")
        self.assertIn("Invalid dev region", str(ctx.exception))


class TestEnsureAuthClientsForToken(unittest.TestCase):
    def setUp(self):
        VespaCloud._try_get_access_token = MagicMock(return_value="fake_access_token")

    def _make_pkg(self, auth_clients=None, clusters=None):
        return ApplicationPackage(
            name="myapp",
            auth_clients=auth_clients,
            clusters=clusters,
        )

    def test_no_op_when_token_id_not_set(self):
        pkg = self._make_pkg()
        VespaCloud(
            tenant="t",
            application="myapp",
            application_package=pkg,
        )
        self.assertIn(pkg.auth_clients, (None, []))

    def test_injects_both_when_no_auth_clients_set(self):
        pkg = self._make_pkg()
        VespaCloud(
            tenant="t",
            application="myapp",
            application_package=pkg,
            auth_client_token_id="myapp",
        )
        self.assertIsNotNone(pkg.auth_clients)
        ids = [ac.id for ac in pkg.auth_clients]
        self.assertIn("mtls", ids)
        self.assertIn("token", ids)
        mtls_ac = next(ac for ac in pkg.auth_clients if ac.id == "mtls")
        self.assertEqual(len(mtls_ac.parameters), 1)
        self.assertEqual(mtls_ac.parameters[0].name, "certificate")
        self.assertEqual(mtls_ac.parameters[0].args, {"file": "security/clients.pem"})
        token_ac = next(ac for ac in pkg.auth_clients if ac.id == "token")
        self.assertEqual(token_ac.permissions, ["read", "write"])
        self.assertEqual(token_ac.parameters[0].name, "token")
        self.assertEqual(token_ac.parameters[0].args, {"id": "myapp"})

    def test_preserves_existing_mtls_client(self):
        existing = [AuthClient(id="mtls", permissions=["read"])]
        pkg = self._make_pkg(auth_clients=list(existing))
        VespaCloud(
            tenant="t",
            application="myapp",
            application_package=pkg,
            auth_client_token_id="myapp",
        )
        ids = [ac.id for ac in pkg.auth_clients]
        self.assertEqual(ids.count("mtls"), 1)
        mtls_ac = next(ac for ac in pkg.auth_clients if ac.id == "mtls")
        self.assertEqual(mtls_ac.permissions, ["read"])
        self.assertIn("token", ids)

    def test_does_not_double_add_matching_token_client(self):
        token_ac = AuthClient(
            id="token",
            permissions=["read", "write"],
            parameters=[Parameter("token", {"id": "myapp"})],
        )
        pkg = self._make_pkg(auth_clients=[token_ac])
        VespaCloud(
            tenant="t",
            application="myapp",
            application_package=pkg,
            auth_client_token_id="myapp",
        )
        token_clients = [ac for ac in pkg.auth_clients if ac.id == "token"]
        self.assertEqual(len(token_clients), 1)


class TestDataplaneToken(unittest.TestCase):
    def setUp(self):
        self.application_package = MagicMock()
        VespaCloud._try_get_access_token = MagicMock(return_value="fake_access_token")
        self.vc = VespaCloud(
            tenant="t",
            application="myapp",
            application_package=self.application_package,
        )
        self.fake_response = {
            "id": "myapp",
            "token": "vespa_cloud_abc123",
            "fingerprint": "ab:cd:ef",
            "expiration": "2026-05-13T00:00:00Z",
        }

    @patch("vespa.deployment.VespaCloud._request")
    def test_create_dataplane_token_default_token_id_is_application(self, mock_request):
        mock_request.return_value = self.fake_response

        self.vc.create_dataplane_token()

        method, path = mock_request.call_args[0][:2]
        self.assertEqual(method, "POST")
        self.assertIn("/application/v4/tenant/t/token/myapp", path)

    @patch("vespa.deployment.VespaCloud._request")
    def test_create_dataplane_token_default_prefers_auth_client_token_id(
        self, mock_request
    ):
        mock_request.return_value = self.fake_response

        self.vc.auth_client_token_id = "default-token"
        self.vc.create_dataplane_token()

        path = mock_request.call_args[0][1]
        self.assertIn("/tenant/t/token/default-token", path)
        self.assertNotIn("/token/myapp", path)

    @patch("vespa.deployment.VespaCloud._request")
    def test_create_dataplane_token_custom_expiration_passes_through(
        self, mock_request
    ):
        mock_request.return_value = self.fake_response

        self.vc.create_dataplane_token(expiration="P30D")

        path = mock_request.call_args[0][1]
        self.assertIn("expiration=P30D", path)
        self.assertNotIn("expiration=P14D", path)

    @patch("vespa.deployment.VespaCloud._request")
    def test_list_dataplane_tokens(self, mock_request):
        mock_request.return_value = {
            "tokens": [
                {
                    "id": "myapp",
                    "lastUpdatedMillis": 1778630400000,
                    "versions": [
                        {
                            "fingerprint": "ab:cd:ef",
                            "created": "2026-04-29T00:00:00Z",
                            "author": "user@example.com",
                            "expiration": "2026-05-13T00:00:00Z",
                            "state": "active",
                        },
                        {"fingerprint": "12:34:56", "state": "revoking"},
                    ],
                }
            ]
        }

        tokens = self.vc.list_dataplane_tokens()

        method, path = mock_request.call_args[0][:2]
        self.assertEqual(method, "GET")
        self.assertEqual(path, "/application/v4/tenant/t/token")
        self.assertEqual(
            tokens,
            [
                DataplaneTokenInfo(
                    id="myapp",
                    last_updated_millis=1778630400000,
                    versions=[
                        DataplaneTokenVersion(
                            fingerprint="ab:cd:ef",
                            state="active",
                            created="2026-04-29T00:00:00Z",
                            author="user@example.com",
                            expiration="2026-05-13T00:00:00Z",
                        ),
                        DataplaneTokenVersion(fingerprint="12:34:56", state="revoking"),
                    ],
                )
            ],
        )

    @patch("vespa.deployment.VespaCloud._request")
    def test_list_dataplane_tokens_empty(self, mock_request):
        mock_request.return_value = {"tokens": []}

        self.assertEqual(self.vc.list_dataplane_tokens(), [])

    @patch("vespa.deployment.VespaCloud._request")
    def test_revoke_dataplane_token(self, mock_request):
        mock_request.return_value = {"message": "Token version deleted"}

        self.vc.revoke_dataplane_token("my/app", "ab:cd:ef")

        method, path = mock_request.call_args[0][:2]
        self.assertEqual(method, "DELETE")
        self.assertEqual(
            path, "/application/v4/tenant/t/token/my%2Fapp?fingerprint=ab%3Acd%3Aef"
        )


if __name__ == "__main__":
    unittest.main()
