import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vespa.io import VespaResponse

try:
    import mteb
except ImportError:
    mteb = None


@unittest.skipIf(mteb is None, "mteb extra not installed")
class TestMTEBIndex(unittest.TestCase):
    def test_partial_feed_is_retried_before_reusing_the_index(self):
        from vespa.evaluation import VespaMTEBApp
        from vespa.models import ModelConfig

        package = Mock()
        package.get_query_functions.return_value = {"default": Mock()}
        model = VespaMTEBApp(
            package=package,
            model_config=ModelConfig(model_id="test", embedding_dim=8),
            deployment_target="docker",
        )
        corpus = [{"id": "a", "text": "first"}, {"id": "b", "text": "second"}]
        task = SimpleNamespace(name="example")
        kwargs = dict(
            task_metadata=task, hf_split="test", hf_subset="", encode_kwargs={}
        )
        statuses = iter([200, 503, 200, 200])

        def feed(documents, schema, callback):
            for doc in documents:
                response = VespaResponse({}, next(statuses), "http://localhost", "feed")
                callback(response, doc["id"])

        app = Mock()
        app.feed_iterable.side_effect = feed
        with (
            patch.object(VespaMTEBApp, "_fed_indices", set()),
            patch.object(model, "_deploy", return_value=app),
        ):
            with self.assertRaisesRegex(RuntimeError, "example"):
                model.index(corpus, **kwargs)
            self.assertFalse(model.is_already_fed(task.name))

            model.index(corpus, **kwargs)
            self.assertTrue(model.is_already_fed(task.name))
            model.index(corpus, **kwargs)
            self.assertEqual(app.feed_iterable.call_count, 2)
