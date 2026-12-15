import unittest

from echo_collapse.openai_compat.security import (
    fastapi_public_surface_kwargs,
    is_production_env,
    require_gateway_security_for_production,
)


class OpenAICompatSecurityTests(unittest.TestCase):
    def test_is_production_env_false_by_default(self):
        import os

        old = os.environ.pop("EC_ENV", None)
        try:
            self.assertFalse(is_production_env())
        finally:
            if old is not None:
                os.environ["EC_ENV"] = old

    def test_require_gateway_token_in_production(self):
        import os

        old_env = os.environ.get("EC_ENV")
        old_token = os.environ.get("EC_GATEWAY_TOKEN")
        os.environ["EC_ENV"] = "production"
        os.environ.pop("EC_GATEWAY_TOKEN", None)
        try:
            with self.assertRaises(RuntimeError):
                require_gateway_security_for_production()
        finally:
            if old_env is None:
                os.environ.pop("EC_ENV", None)
            else:
                os.environ["EC_ENV"] = old_env
            if old_token is None:
                os.environ.pop("EC_GATEWAY_TOKEN", None)
            else:
                os.environ["EC_GATEWAY_TOKEN"] = old_token

    def test_fastapi_surface_hidden_in_production(self):
        import os

        old_env = os.environ.get("EC_ENV")
        os.environ["EC_ENV"] = "production"
        try:
            kwargs = fastapi_public_surface_kwargs()
            self.assertIsNone(kwargs["docs_url"])
            self.assertIsNone(kwargs["redoc_url"])
            self.assertIsNone(kwargs["openapi_url"])
        finally:
            if old_env is None:
                os.environ.pop("EC_ENV", None)
            else:
                os.environ["EC_ENV"] = old_env


if __name__ == "__main__":
    unittest.main()
