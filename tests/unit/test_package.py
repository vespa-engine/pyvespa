# Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

import os
import unittest
from unittest.mock import patch
import platform
import pytest
import tempfile
import importlib.resources
import importlib.util
import json
import re
from pathlib import Path
import sys
import textwrap
import warnings
import zipfile

from vespa.package import (
    HNSW,
    Field,
    ImportedField,
    Document,
    FieldSet,
    Function,
    SecondPhaseRanking,
    GlobalPhaseRanking,
    MatchPhaseRanking,
    Mutate,
    RankProfile,
    OnnxModel,
    Schema,
    QueryTypeField,
    QueryProfileType,
    QueryField,
    QueryProfile,
    Component,
    Nodes,
    ContentCluster,
    ContainerCluster,
    Parameter,
    ApplicationPackage,
    AuthClient,
    DeploymentConfiguration,
    Region,
    Delay,
    Test,
    ProductionTest,
    PRODUCTION_TEST_FILE,
    metric_presets,
    metric_presets_source,
    validate_production_test_files,
    Struct,
    StructField,
    ServicesConfiguration,
    ApplicationConfiguration,
    QueryProfileItem,
    Diversity,
    Summary,
)
from vespa.configuration.vt import compare_xml
from vespa.configuration.services import *
from vespa.configuration.query_profiles import *
from vespa.configuration.deployment import *


class TestField(unittest.TestCase):
    def test_field_name_type(self):
        field = Field(name="test_name", type="string")
        self.assertEqual(field.name, "test_name")
        self.assertEqual(field.type, "string")
        self.assertEqual(field, Field(name="test_name", type="string"))
        self.assertIsNone(field.indexing_to_text)

    def test_field_name_type_indexing_index(self):
        field = Field(
            name="body",
            type="string",
            indexing=["index", "summary"],
            index="enable-bm25",
        )
        self.assertEqual(field.name, "body")
        self.assertEqual(field.type, "string")
        self.assertEqual(field.indexing, ["index", "summary"])
        self.assertEqual(field.index, "enable-bm25")
        self.assertEqual(
            field,
            Field(
                name="body",
                type="string",
                indexing=["index", "summary"],
                index="enable-bm25",
            ),
        )
        self.assertEqual(field.indexing_to_text, "index | summary")

    def test_field_multiline_indexing_tuple(self):
        field = Field(
            name="title",
            type="array<string>",
            indexing=('"en"', ["index", "summary"]),
        )
        self.assertEqual(field.name, "title")
        self.assertEqual(field.type, "array<string>")
        self.assertEqual(field.indexing, ('"en"', ["index", "summary"]))
        # For tuple indexing, indexing_to_text should return None
        self.assertIsNone(field.indexing_to_text)
        # indexing_as_multiline should return the formatted lines
        expected_lines = ['"en";', "index | summary;"]
        self.assertEqual(field.indexing_as_multiline, expected_lines)

    def test_field_multiline_indexing_quote_escaping(self):
        field = Field(
            name="title",
            type="string",
            indexing=('"test \\"escaped\\" quotes"', ["index"]),
        )
        self.assertIsNone(field.indexing_to_text)
        expected_lines = ['"test \\"escaped\\" quotes";', "index;"]
        self.assertEqual(field.indexing_as_multiline, expected_lines)

    def test_field_multiline_indexing_multiple_statements(self):
        field = Field(
            name="title",
            type="string",
            indexing=("statement1", ["index", "summary"], "statement2"),
        )
        self.assertIsNone(field.indexing_to_text)
        expected_lines = ["statement1;", "index | summary;", "statement2;"]
        self.assertEqual(field.indexing_as_multiline, expected_lines)

    def test_field_indexing_backward_compatibility(self):
        # Ensure existing list-based indexing still works
        field = Field(
            name="body",
            type="string",
            indexing=["index", "summary"],
        )
        self.assertEqual(field.indexing_to_text, "index | summary")
        self.assertIsNone(field.indexing_as_multiline)

    def test_complex_indexing_statement(self):
        # This is ugly, but difficult to make good SDK without schemaparser available.
        indexing_statement = """input data_start | switch {
                case "None": input year_start . "-01-01T00:00:00.00Z" | to_epoch_second | attribute | summary;
                default: input data_start . "T00:00:00.00Z" | to_epoch_second | attribute | summary;
            }"""
        field = Field(
            name="data_start",
            type="string",
            indexing=indexing_statement,  # Use a single string
        )
        indexing_text = field.indexing_to_text
        print(f"Indexing text: {indexing_text}")
        self.assertEqual(indexing_text, indexing_statement)


class TestImportField(unittest.TestCase):
    def test_import_field(self):
        imported_field = ImportedField(
            name="global_category_ctrs",
            reference_field="category_ctr_ref",
            field_to_import="ctrs",
        )
        self.assertEqual(imported_field.name, "global_category_ctrs")
        self.assertEqual(imported_field.reference_field, "category_ctr_ref")
        self.assertEqual(imported_field.field_to_import, "ctrs")


class TestDocument(unittest.TestCase):
    def test_empty_document(self):
        document = Document()
        self.assertEqual(document.fields, [])

    def test_document_one_field(self):
        document = Document(inherits="context")
        field = Field(name="test_name", type="string")
        document.add_fields(field)
        self.assertEqual(document.fields, [field])
        self.assertEqual(document, Document([field], "context"))

    def test_document_two_fields(self):
        document = Document()
        field_1 = Field(name="test_name", type="string")
        field_2 = Field(
            name="body",
            type="string",
            indexing=["index", "summary"],
            index="enable-bm25",
        )
        document.add_fields(field_1, field_2)
        self.assertEqual(document.fields, [field_1, field_2])
        self.assertEqual(document, Document([field_1, field_2]))

    def test_update_field(self):
        document = Document()
        field_1 = Field(name="test_name", type="string")
        document.add_fields(field_1)
        self.assertEqual(document.fields, [field_1])
        field_1_updated = Field(
            name="test_name", type="string", indexing=["index", "summary"]
        )
        document.add_fields(field_1_updated)
        self.assertEqual(document.fields, [field_1_updated])


class TestFieldSet(unittest.TestCase):
    def test_fieldset(self):
        field_set = FieldSet(name="default", fields=["title", "body"])
        self.assertEqual(field_set.name, "default")
        self.assertEqual(field_set.fields, ["title", "body"])
        self.assertEqual(field_set.fields_to_text, "title, body")


class TestFunction(unittest.TestCase):
    def test_function_no_argument(self):
        function = Function(
            name="myfeature", expression="fieldMatch(title) + freshness(timestamp)"
        )
        self.assertEqual(function.name, "myfeature")
        self.assertEqual(
            function.expression, "fieldMatch(title) + freshness(timestamp)"
        )
        self.assertEqual(function.args_to_text, "")

    def test_function_one_argument(self):
        function = Function(
            name="myfeature",
            expression="fieldMatch(title) + freshness(foo)",
            args=["foo"],
        )
        self.assertEqual(function.name, "myfeature")
        self.assertEqual(function.expression, "fieldMatch(title) + freshness(foo)")
        self.assertEqual(function.args, ["foo"])
        self.assertEqual(function.args_to_text, "foo")

    def test_function_multiple_argument(self):
        function = Function(
            name="myfeature",
            expression="fieldMatch(bar) + freshness(foo)",
            args=["foo", "bar"],
        )
        self.assertEqual(function.name, "myfeature")
        self.assertEqual(function.expression, "fieldMatch(bar) + freshness(foo)")
        self.assertEqual(function.args, ["foo", "bar"])
        self.assertEqual(function.args_to_text, "foo, bar")

    def test_function_multiple_lines(self):
        function = Function(
            name="token_type_ids",
            expression="""
            tensor<float>(d0[1],d1[128])(
               if (d1 < question_length,
                 0,
               if (d1 < question_length + doc_length,
                 1,
                 TOKEN_NONE
               )))
            """,
        )
        self.assertEqual(function.name, "token_type_ids")
        self.assertEqual(
            function.expression,
            """
            tensor<float>(d0[1],d1[128])(
               if (d1 < question_length,
                 0,
               if (d1 < question_length + doc_length,
                 1,
                 TOKEN_NONE
               )))
            """,
        )
        self.assertEqual(function.args, None)
        self.assertEqual(function.args_to_text, "")


class TestMatchPhaseRanking(unittest.TestCase):
    def test_max_hits_positional_compatibility(self):
        config = MatchPhaseRanking("popularity", "descending", 1000)
        self.assertEqual(config.max_hits, 1000)
        self.assertIsNone(config.total_max_hits)
        self.assertEqual(
            repr(config), "MatchPhaseRanking('popularity', 'descending', 1000)"
        )
        self.assertEqual(
            config,
            MatchPhaseRanking("popularity", "descending", max_hits=1000),
        )

    def test_total_max_hits(self):
        config = MatchPhaseRanking("popularity", "descending", total_max_hits=1000)
        self.assertEqual(config.total_max_hits, 1000)
        self.assertIsNone(config.max_hits)
        self.assertEqual(
            repr(config),
            "MatchPhaseRanking('popularity', 'descending', total_max_hits=1000)",
        )
        self.assertEqual(
            config,
            MatchPhaseRanking("popularity", "descending", total_max_hits=1000),
        )
        self.assertNotEqual(
            config,
            MatchPhaseRanking("popularity", "descending", total_max_hits=2000),
        )
        self.assertNotEqual(config, MatchPhaseRanking("popularity", "descending", 1000))
        self.assertNotEqual(config, object())

    def test_exactly_one_limit_required(self):
        for limits in (
            {},
            {"max_hits": None, "total_max_hits": None},
            {"max_hits": 1000, "total_max_hits": 2000},
            {"max_hits": 0, "total_max_hits": 0},
        ):
            with self.subTest(limits=limits):
                with self.assertRaisesRegex(
                    ValueError, "Exactly one of max_hits or total_max_hits"
                ):
                    MatchPhaseRanking("popularity", "descending", **limits)


class TestRankProfile(unittest.TestCase):
    def test_rank_profile(self):
        rank_profile = RankProfile(name="bm25", first_phase="bm25(title) + bm25(body)")
        self.assertEqual(rank_profile.name, "bm25")
        self.assertEqual(rank_profile.first_phase, "bm25(title) + bm25(body)")

    def test_rank_profile_inherits(self):
        rank_profile = RankProfile(
            name="bm25", first_phase="bm25(title) + bm25(body)", inherits="default"
        )
        self.assertEqual(rank_profile.name, "bm25")
        self.assertEqual(rank_profile.first_phase, "bm25(title) + bm25(body)")

    def test_rank_profile_bert_second_phase(self):
        rank_profile = RankProfile(
            name="bert",
            first_phase="bm25(title) + bm25(body)",
            second_phase=SecondPhaseRanking(
                rerank_count=10, expression="sum(onnx(bert_tiny).logits{d0:0,d1:0})"
            ),
            inherits="default",
            constants={"TOKEN_NONE": 0, "TOKEN_CLS": 101, "TOKEN_SEP": 102},
            functions=[
                Function(
                    name="question_length",
                    expression="sum(map(query(query_token_ids), f(a)(a > 0)))",
                ),
                Function(
                    name="doc_length",
                    expression="sum(map(attribute(doc_token_ids), f(a)(a > 0)))",
                ),
                Function(
                    name="input_ids",
                    expression="tensor<float>(d0[1],d1[128])(\n"
                    "    if (d1 == 0,\n"
                    "        TOKEN_CLS,\n"
                    "    if (d1 < question_length + 1,\n"
                    "        query(query_token_ids){d0:(d1-1)},\n"
                    "    if (d1 == question_length + 1,\n"
                    "        TOKEN_SEP,\n"
                    "    if (d1 < question_length + doc_length + 2,\n"
                    "        attribute(doc_token_ids){d0:(d1-question_length-2)},\n"
                    "    if (d1 == question_length + doc_length + 2,\n"
                    "        TOKEN_SEP,\n"
                    "        TOKEN_NONE\n"
                    "    ))))))",
                ),
                Function(
                    name="attention_mask",
                    expression="map(input_ids, f(a)(a > 0))",
                ),
                Function(
                    name="token_type_ids",
                    expression="tensor<float>(d0[1],d1[128])(\n"
                    "    if (d1 < question_length,\n"
                    "        0,\n"
                    "    if (d1 < question_length + doc_length,\n"
                    "        1,\n"
                    "        TOKEN_NONE\n"
                    "    )))",
                ),
            ],
            summary_features=[
                "onnx(bert).logits",
                "input_ids",
                "attention_mask",
                "token_type_ids",
            ],
        )
        self.assertEqual(rank_profile.name, "bert")
        self.assertEqual(rank_profile.first_phase, "bm25(title) + bm25(body)")
        self.assertDictEqual(
            rank_profile.constants,
            {"TOKEN_NONE": 0, "TOKEN_CLS": 101, "TOKEN_SEP": 102},
        )
        self.assertEqual(
            rank_profile.summary_features,
            ["onnx(bert).logits", "input_ids", "attention_mask", "token_type_ids"],
        )

    def test_rank_profile_inputs(self):
        rank_profile = RankProfile(
            name="bm25",
            first_phase="bm25(title) + bm25(body)",
            inputs=[("query(image_query_embedding)", "tensor<float>(d0[512])")],
        )
        self.assertEqual(rank_profile.inputs[0][0], "query(image_query_embedding)")
        self.assertEqual(rank_profile.inputs[0][1], "tensor<float>(d0[512])")

        rank_profile = RankProfile(
            name="bm25",
            first_phase="bm25(title) + bm25(body)",
            inputs=[("query(image_query_embedding)", "tensor<float>(d0[512])", "0")],
        )
        self.assertEqual(rank_profile.inputs[0][0], "query(image_query_embedding)")
        self.assertEqual(rank_profile.inputs[0][1], "tensor<float>(d0[512])")
        self.assertEqual(rank_profile.inputs[0][2], "0")

        rank_profile = RankProfile(
            name="bm25",
            first_phase="bm25(title) + bm25(body)",
            inputs=[
                ("query(image_query_embedding)", "tensor<float>(d0[512])"),
                ("query(image_query_embedding2)", "tensor<float>(d1[512])"),
            ],
        )
        self.assertEqual(rank_profile.inputs[0][0], "query(image_query_embedding)")
        self.assertEqual(rank_profile.inputs[1][0], "query(image_query_embedding2)")

    def test_rank_profile_sort_features_schema_rendering(self):
        cases = [
            ({}, ""),
            ({"sort_features": None}, ""),
            ({"sort_features": []}, "        sort-features {\n        }\n"),
            (
                {"sort_features": ["document_score", "title_score"]},
                "        sort-features {\n"
                "            document_score\n"
                "            title_score\n"
                "        }\n",
            ),
        ]
        for kwargs, expected_block in cases:
            with self.subTest(kwargs=kwargs):
                schema = Schema(
                    name="test",
                    document=Document(),
                    rank_profiles=[
                        RankProfile(name="custom", inherits="default", **kwargs)
                    ],
                )
                self.assertEqual(
                    schema.schema_to_text,
                    "schema test {\n"
                    "    document test {\n"
                    "    }\n"
                    "    rank-profile custom inherits default {\n"
                    + expected_block
                    + "    }\n}",
                )

    def test_rank_profile_sort_features_equality(self):
        for features in (None, [], ["document_score"]):
            with self.subTest(features=features):
                self.assertEqual(
                    RankProfile(name="custom", sort_features=features),
                    RankProfile(name="custom", sort_features=features),
                )
        for left, right in (
            (["document_score"], ["title_score"]),
            (["document_score"], []),
            (None, []),
        ):
            with self.subTest(left=left, right=right):
                self.assertNotEqual(
                    RankProfile(name="custom", sort_features=left),
                    RankProfile(name="custom", sort_features=right),
                )

    def test_rank_profile_sort_features_validation(self):
        for bad in ("price", "", ("price",), ["price", 1], ["  "]):
            with (
                self.subTest(value=bad),
                self.assertRaisesRegex(ValueError, "sort_features"),
            ):
                RankProfile(name="custom", sort_features=bad)

    def test_rank_profile_sort_features_repr(self):
        self.assertNotIn("sort_features=", repr(RankProfile(name="custom")))
        for features in ([], ["price", "title_score"]):
            with self.subTest(features=features):
                profile = RankProfile(name="custom", sort_features=features)
                self.assertIn(f"sort_features={features!r}", repr(profile))

    def test_rank_profile_filter_threshold_schema_rendering(self):
        cases = [
            ({}, ""),
            ({"filter_threshold": None}, ""),
            ({"filter_threshold": 0.0}, "        filter-threshold: 0.0\n"),
            ({"filter_threshold": 0}, "        filter-threshold: 0\n"),
            ({"filter_threshold": 0.05}, "        filter-threshold: 0.05\n"),
        ]
        for kwargs, expected_line in cases:
            with self.subTest(kwargs=kwargs):
                schema = Schema(
                    name="test",
                    document=Document(),
                    rank_profiles=[
                        RankProfile(name="custom", inherits="default", **kwargs)
                    ],
                )
                self.assertEqual(
                    schema.schema_to_text,
                    "schema test {\n"
                    "    document test {\n"
                    "    }\n"
                    "    rank-profile custom inherits default {\n"
                    + expected_line
                    + "    }\n}",
                )

    def test_rank_profile_significance_schema_rendering(self):
        cases = [
            ({}, ""),
            ({"significance": None}, ""),
            (
                {"significance": {"use-model": True}},
                "        significance {\n            use-model: true\n        }\n",
            ),
            (
                {"significance": {"use-model": False}},
                "        significance {\n            use-model: false\n        }\n",
            ),
        ]
        for kwargs, expected_block in cases:
            with self.subTest(kwargs=kwargs):
                schema = Schema(
                    name="test",
                    document=Document(),
                    rank_profiles=[
                        RankProfile(name="custom", inherits="default", **kwargs)
                    ],
                )
                self.assertEqual(
                    schema.schema_to_text,
                    "schema test {\n"
                    "    document test {\n"
                    "    }\n"
                    "    rank-profile custom inherits default {\n"
                    + expected_block
                    + "    }\n}",
                )

    def test_rank_profile_significance_equality(self):
        for significance in (None, {"use-model": True}, {"use-model": False}):
            with self.subTest(significance=significance):
                self.assertEqual(
                    RankProfile(name="custom", significance=significance),
                    RankProfile(name="custom", significance=significance),
                )
        for left, right in (
            ({"use-model": True}, {"use-model": False}),
            ({"use-model": True}, None),
        ):
            with self.subTest(left=left, right=right):
                self.assertNotEqual(
                    RankProfile(name="custom", significance=left),
                    RankProfile(name="custom", significance=right),
                )

    def test_rank_profile_significance_validation(self):
        for bad in (
            True,
            "use-model",
            [("use-model", True)],
            {},
            {"use-model": "true"},
            {"use_model": True},
            {"use-model": True, "model": "en"},
        ):
            with (
                self.subTest(value=bad),
                self.assertRaisesRegex(ValueError, "significance"),
            ):
                RankProfile(name="custom", significance=bad)

    def test_rank_profile_significance_repr(self):
        self.assertNotIn("significance=", repr(RankProfile(name="custom")))
        profile = RankProfile(name="custom", significance={"use-model": True})
        self.assertIn("significance={'use-model': True}", repr(profile))

    def test_rank_profile_inputs_validation(self):
        for bad in (
            [("query(q)")],
            "query(q)",
            [("query(q)",)],
            [("query(q)", "tensor<float>(x[4])", "0", "extra")],
            [("query(q)", None)],
        ):
            with self.subTest(inputs=bad), self.assertRaises(ValueError):
                RankProfile(name="bm25", first_phase="bm25(title)", inputs=bad)

    def test_rank_profile_inputs_schema_rendering(self):
        """Test that rank profile inputs are properly rendered in the schema text output."""
        # Create a simple test document and schema with inputs
        doc = Document(fields=[Field(name="test", type="string")])
        rank_profile = RankProfile(
            name="test",
            first_phase="bm25(test)",
            inputs=[
                ("query(q1)", "tensor<float>(querytoken{}, v[128])"),
                ("query(q2)", "tensor<float>(querytoken{}, d1[128])"),
                ("query(q3)", "tensor<int>(querytoken{}, d2[32])", "0"),
            ],
        )
        schema = Schema(name="test", document=doc, rank_profiles=[rank_profile])

        # Expected schema text with properly formatted inputs
        expected_schema = """schema test {
    document test {
        field test type string {
        }
    }
    rank-profile test {
        inputs {
            query(q1) tensor<float>(querytoken{}, v[128])
            query(q2) tensor<float>(querytoken{}, d1[128])
            query(q3) tensor<int>(querytoken{}, d2[32]): 0
        }
        first-phase {
            expression {
                bm25(test)
            }
        }
    }
}"""

        # Compare the actual schema text with expected
        self.assertEqual(schema.schema_to_text, expected_schema)

    def test_rank_profile_mutate_definition(self):
        mutate: Mutate = Mutate(
            on_match={
                "attribute": "my_mutable_attribute",
                "operation_string": "+=",
                "operation_value": 5,
            },
            on_first_phase=None,
            on_second_phase={
                "attribute": "my_mutable_attribute",
                "operation_string": "-=",
                "operation_value": 3,
            },
            on_summary={
                "attribute": "my_mutable_attribute",
                "operation_string": "=",
                "operation_value": 42,
            },
        )
        rank_profile = RankProfile(
            name="track_some_attribute", first_phase="bm25(title)", mutate=mutate
        )
        self.assertTrue(rank_profile.mutate.on_match)
        self.assertFalse(rank_profile.mutate.on_first_phase)
        self.assertTrue(rank_profile.mutate.on_second_phase)
        self.assertTrue(rank_profile.mutate.on_summary)

        self.assertEqual(rank_profile.mutate.on_match_attribute, "my_mutable_attribute")
        self.assertEqual(
            rank_profile.mutate.on_second_phase_attribute, "my_mutable_attribute"
        )
        self.assertEqual(
            rank_profile.mutate.on_summary_attribute, "my_mutable_attribute"
        )

        self.assertEqual(rank_profile.mutate.on_match_operation_string, "+=")
        self.assertEqual(rank_profile.mutate.on_second_phase_operation_string, "-=")
        self.assertEqual(rank_profile.mutate.on_summary_operation_string, "=")

        self.assertEqual(rank_profile.mutate.on_match_operation_value, 5)
        self.assertEqual(rank_profile.mutate.on_second_phase_operation_value, 3)
        self.assertEqual(rank_profile.mutate.on_summary_operation_value, 42)

    def test_rank_profile_optional_first_phase(self):
        # Test RankProfile without first_phase (should be None)
        rank_profile = RankProfile(name="no_first_phase")
        self.assertEqual(rank_profile.name, "no_first_phase")
        self.assertIsNone(rank_profile.first_phase)

        # Test RankProfile with only other parameters
        rank_profile = RankProfile(
            name="inherit_only", inherits="default", constants={"TEST": 1}
        )
        self.assertEqual(rank_profile.name, "inherit_only")
        self.assertIsNone(rank_profile.first_phase)
        self.assertEqual(rank_profile.inherits, "default")
        self.assertEqual(rank_profile.constants, {"TEST": 1})

    def test_rank_profile_properties_numeric_values(self):
        """Test that rank_properties with numeric values are not wrapped in quotes."""
        doc = Document(fields=[Field(name="text", type="string")])
        rank_profile = RankProfile(
            name="default",
            first_phase="closeness(label,nns)",
            rank_properties=[
                ("approximate-threshold", 0.05),
                ("filter-first-threshold", 0.0),
                ("filter-first-exploration", 0.3),
                ("exploration-slack", 0.0),
                ("num-threads-per-search", 1),
            ],
        )
        schema = Schema(name="test", document=doc, rank_profiles=[rank_profile])

        schema_text = schema.schema_to_text

        # Check that numeric values are NOT quoted
        self.assertIn("approximate-threshold: 0.05", schema_text)
        self.assertIn("filter-first-threshold: 0.0", schema_text)
        self.assertIn("filter-first-exploration: 0.3", schema_text)
        self.assertIn("exploration-slack: 0.0", schema_text)
        self.assertIn("num-threads-per-search: 1", schema_text)

        # Check that numeric values are not wrapped with quotes
        self.assertNotIn('"0.05"', schema_text)
        self.assertNotIn('"0.0"', schema_text)
        self.assertNotIn('"0.3"', schema_text)
        self.assertNotIn('"1"', schema_text)

    def test_rank_profile_properties_string_values(self):
        """Test that rank_properties with string values are still wrapped in quotes."""
        doc = Document(fields=[Field(name="text", type="string")])
        rank_profile = RankProfile(
            name="default",
            first_phase="bm25(text)",
            rank_properties=[
                ("fieldMatch(title).maxAlternativeSegmentations", "10"),
                ("some-string-property", "value"),
            ],
        )
        schema = Schema(name="test", document=doc, rank_profiles=[rank_profile])

        schema_text = schema.schema_to_text

        # Check that string values ARE quoted
        self.assertIn(
            'fieldMatch(title).maxAlternativeSegmentations: "10"', schema_text
        )
        self.assertIn('some-string-property: "value"', schema_text)

    def test_rank_profile_properties_mixed_types(self):
        """Test rank_properties with both numeric and string values."""
        doc = Document(fields=[Field(name="text", type="string")])
        rank_profile = RankProfile(
            name="default",
            first_phase="bm25(text)",
            rank_properties=[
                ("bm25(text).k1", 0.9),
                ("bm25(text).b", 0.4),
                ("fieldMatch(title).maxAlternativeSegmentations", "10"),
                ("num-threads-per-search", 1),
            ],
        )
        schema = Schema(name="test", document=doc, rank_profiles=[rank_profile])

        schema_text = schema.schema_to_text

        # Check numeric values are NOT quoted
        self.assertIn("bm25(text).k1: 0.9", schema_text)
        self.assertIn("bm25(text).b: 0.4", schema_text)
        self.assertIn("num-threads-per-search: 1", schema_text)

        # Check string values ARE quoted
        self.assertIn(
            'fieldMatch(title).maxAlternativeSegmentations: "10"', schema_text
        )


class TestSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = Schema(
            name="test_schema",
            document=Document(fields=[Field(name="test_name", type="string")]),
            fieldsets=[FieldSet(name="default", fields=["title", "body"])],
            rank_profiles=[
                RankProfile(name="bm25", first_phase="bm25(title) + bm25(body)")
            ],
            models=[
                OnnxModel(
                    model_name="bert",
                    model_file_path="bert.onnx",
                    inputs={
                        "input_ids": "input_ids",
                        "token_type_ids": "token_type_ids",
                        "attention_mask": "attention_mask",
                    },
                    outputs={"logits": "logits"},
                )
            ],
            global_document=True,
            imported_fields=[
                ImportedField(
                    name="global_category_ctrs",
                    reference_field="category_ctr_ref",
                    field_to_import="ctrs",
                )
            ],
        )

    def test_rank_profile(self):
        self.assertDictEqual(
            self.schema.rank_profiles,
            {"bm25": RankProfile(name="bm25", first_phase="bm25(title) + bm25(body)")},
        )
        self.schema.add_rank_profile(
            RankProfile(name="default", first_phase="NativeRank(title)")
        )
        self.assertDictEqual(
            self.schema.rank_profiles,
            {
                "bm25": RankProfile(
                    name="bm25", first_phase="bm25(title) + bm25(body)"
                ),
                "default": RankProfile(name="default", first_phase="NativeRank(title)"),
            },
        )

    def test_imported_field(self):
        self.assertDictEqual(
            self.schema.imported_fields,
            {
                "global_category_ctrs": ImportedField(
                    name="global_category_ctrs",
                    reference_field="category_ctr_ref",
                    field_to_import="ctrs",
                )
            },
        )
        self.schema.add_imported_field(
            ImportedField(
                name="new_imported_field",
                reference_field="category_ctr_ref",
                field_to_import="ctrs",
            )
        )
        self.assertDictEqual(
            self.schema.imported_fields,
            {
                "global_category_ctrs": ImportedField(
                    name="global_category_ctrs",
                    reference_field="category_ctr_ref",
                    field_to_import="ctrs",
                ),
                "new_imported_field": ImportedField(
                    name="new_imported_field",
                    reference_field="category_ctr_ref",
                    field_to_import="ctrs",
                ),
            },
        )


class TestQueryTypeField(unittest.TestCase):
    def test_field_name_type(self):
        field = QueryTypeField(name="test_name", type="string")
        self.assertEqual(field.name, "test_name")
        self.assertEqual(field.type, "string")
        self.assertEqual(field, QueryTypeField(name="test_name", type="string"))


class TestQueryProfileType(unittest.TestCase):
    def test_empty(self):
        query_profile_type = QueryProfileType()
        self.assertEqual(query_profile_type.fields, [])

    def test_one_field(self):
        query_profile_type = QueryProfileType()
        field = QueryTypeField(name="test_name", type="string")
        query_profile_type.add_fields(field)
        self.assertEqual(query_profile_type.fields, [field])
        self.assertEqual(query_profile_type, QueryProfileType([field]))

    def test_two_fields(self):
        query_profile_type = QueryProfileType()
        field_1 = QueryTypeField(name="test_name", type="string")
        field_2 = QueryTypeField(
            name="test_name_2",
            type="string",
        )
        query_profile_type.add_fields(field_1, field_2)
        self.assertEqual(query_profile_type.fields, [field_1, field_2])
        self.assertEqual(query_profile_type, QueryProfileType([field_1, field_2]))


class TestQueryField(unittest.TestCase):
    def test_field_name_type(self):
        field = QueryField(name="test_name", value=1)
        self.assertEqual(field.name, "test_name")
        self.assertEqual(field.value, 1)
        self.assertEqual(field, QueryField(name="test_name", value=1))


class TestQueryProfile(unittest.TestCase):
    def test_empty(self):
        query_profile = QueryProfile()
        self.assertEqual(query_profile.fields, [])

    def test_one_field(self):
        query_profile = QueryProfile()
        field = QueryField(name="test_name", value=2.0)
        query_profile.add_fields(field)
        self.assertEqual(query_profile.fields, [field])
        self.assertEqual(query_profile, QueryProfile([field]))

    def test_two_fields(self):
        query_profile = QueryProfile()
        field_1 = QueryField(name="test_name", value=2.0)
        field_2 = QueryField(
            name="test_name_2",
            value="string",
        )
        query_profile.add_fields(field_1, field_2)
        self.assertEqual(query_profile.fields, [field_1, field_2])
        self.assertEqual(query_profile, QueryProfile([field_1, field_2]))


class TestApplicationPackage(unittest.TestCase):
    def setUp(self) -> None:
        self.test_schema = Schema(
            name="msmarco",
            document=Document(
                inherits="context",
                fields=[
                    Field(name="id", type="string", indexing=["attribute", "summary"]),
                    Field(
                        name="title",
                        type="string",
                        indexing=["index", "summary"],
                        index="enable-bm25",
                    ),
                    Field(
                        name="body",
                        type="string",
                        indexing=["index", "summary"],
                        index="enable-bm25",
                    ),
                    Field(
                        name="embedding",
                        type="tensor<float>(x[128])",
                        indexing=["attribute", "summary"],
                        attribute=["fast-search", "fast-access"],
                    ),
                ],
            ),
            fieldsets=[FieldSet(name="default", fields=["title", "body"])],
            rank_profiles=[
                RankProfile(name="default", first_phase="nativeRank(title, body)"),
                RankProfile(
                    name="bm25",
                    first_phase="bm25(title) + bm25(body)",
                    inherits="default",
                    num_threads_per_search=4,
                ),
                RankProfile(
                    name="bert",
                    first_phase="bm25(title) + bm25(body)",
                    second_phase=SecondPhaseRanking(
                        rerank_count=100,
                        expression="bm25(title)",
                        rank_score_drop_limit=0,
                    ),
                    global_phase=GlobalPhaseRanking(
                        rerank_count=10,
                        expression="sum(onnx(bert).logits{d0:0,d1:0})",
                        rank_score_drop_limit=0,
                    ),
                    inherits="default",
                    constants={"TOKEN_NONE": 0, "TOKEN_CLS": 101, "TOKEN_SEP": 102},
                    functions=[
                        Function(
                            name="question_length",
                            expression="sum(map(query(query_token_ids), f(a)(a > 0)))",
                        ),
                        Function(
                            name="doc_length",
                            expression="sum(map(attribute(doc_token_ids), f(a)(a > 0)))",
                        ),
                        Function(
                            name="input_ids",
                            expression="tensor<float>(d0[1],d1[128])(\n"
                            "    if (d1 == 0,\n"
                            "        TOKEN_CLS,\n"
                            "    if (d1 < question_length + 1,\n"
                            "        query(query_token_ids){d0:(d1-1)},\n"
                            "    if (d1 == question_length + 1,\n"
                            "        TOKEN_SEP,\n"
                            "    if (d1 < question_length + doc_length + 2,\n"
                            "        attribute(doc_token_ids){d0:(d1-question_length-2)},\n"
                            "    if (d1 == question_length + doc_length + 2,\n"
                            "        TOKEN_SEP,\n"
                            "        TOKEN_NONE\n"
                            "    ))))))",
                        ),
                        Function(
                            name="attention_mask",
                            expression="map(input_ids, f(a)(a > 0))",
                        ),
                        Function(
                            name="token_type_ids",
                            expression="tensor<float>(d0[1],d1[128])(\n"
                            "    if (d1 < question_length,\n"
                            "        0,\n"
                            "    if (d1 < question_length + doc_length,\n"
                            "        1,\n"
                            "        TOKEN_NONE\n"
                            "    )))",
                        ),
                    ],
                    summary_features=[
                        "onnx(bert).logits",
                        "input_ids",
                        "attention_mask",
                        "token_type_ids",
                    ],
                ),
            ],
            models=[
                OnnxModel(
                    model_name="bert",
                    model_file_path="bert.onnx",
                    inputs={
                        "input_ids": "input_ids",
                        "token_type_ids": "token_type_ids",
                        "attention_mask": "attention_mask",
                    },
                    outputs={"logits": "logits"},
                )
            ],
        )
        test_query_profile_type = QueryProfileType(
            fields=[
                QueryTypeField(
                    name="ranking.features.query(query_bert)",
                    type="tensor<float>(x[768])",
                )
            ]
        )
        test_query_profile = QueryProfile(
            fields=[
                QueryField(name="maxHits", value=100),
                QueryField(name="anotherField", value="string_value"),
            ]
        )
        self.app_package = ApplicationPackage(
            name="testapp",
            schema=[self.test_schema],
            query_profile=test_query_profile,
            query_profile_type=test_query_profile_type,
        )

    def test_get_schema(self):
        self.assertEqual(self.app_package.schema, self.test_schema)
        self.assertEqual(self.app_package.schema, self.app_package.get_schema())

    @unittest.skipIf(
        platform.system() == "Windows", "Disabled on Windows due to path differences"
    )
    def test_schema_to_text(self):
        expected_result = """schema msmarco {
    document msmarco inherits context {
        field id type string {
            indexing: attribute | summary
        }
        field title type string {
            indexing: index | summary
            index: enable-bm25
        }
        field body type string {
            indexing: index | summary
            index: enable-bm25
        }
        field embedding type tensor<float>(x[128]) {
            indexing: attribute | summary
            attribute {
                fast-search
                fast-access
            }
        }
    }
    fieldset default {
        fields: title, body
    }
    onnx-model bert {
        file: files/bert.onnx
        input input_ids: input_ids
        input token_type_ids: token_type_ids
        input attention_mask: attention_mask
        output logits: logits
    }
    rank-profile default {
        first-phase {
            expression {
                nativeRank(title, body)
            }
        }
    }
    rank-profile bm25 inherits default {
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
        num-threads-per-search: 4
    }
    rank-profile bert inherits default {
        constants {
            TOKEN_NONE: 0
            TOKEN_CLS: 101
            TOKEN_SEP: 102
        }
        function question_length() {
            expression {
                sum(map(query(query_token_ids), f(a)(a > 0)))
            }
        }
        function doc_length() {
            expression {
                sum(map(attribute(doc_token_ids), f(a)(a > 0)))
            }
        }
        function input_ids() {
            expression {
                tensor<float>(d0[1],d1[128])(
                    if (d1 == 0,
                        TOKEN_CLS,
                    if (d1 < question_length + 1,
                        query(query_token_ids){d0:(d1-1)},
                    if (d1 == question_length + 1,
                        TOKEN_SEP,
                    if (d1 < question_length + doc_length + 2,
                        attribute(doc_token_ids){d0:(d1-question_length-2)},
                    if (d1 == question_length + doc_length + 2,
                        TOKEN_SEP,
                        TOKEN_NONE
                    ))))))
            }
        }
        function attention_mask() {
            expression {
                map(input_ids, f(a)(a > 0))
            }
        }
        function token_type_ids() {
            expression {
                tensor<float>(d0[1],d1[128])(
                    if (d1 < question_length,
                        0,
                    if (d1 < question_length + doc_length,
                        1,
                        TOKEN_NONE
                    )))
            }
        }
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
        second-phase {
            expression {
                bm25(title)
            }
            rerank-count: 100
            rank-score-drop-limit: 0
        }
        global-phase {
            expression {
                sum(onnx(bert).logits{d0:0,d1:0})
            }
            rerank-count: 10
            rank-score-drop-limit: 0
        }
        summary-features {
            onnx(bert).logits
            input_ids
            attention_mask
            token_type_ids
        }
    }
}"""
        self.assertEqual(self.app_package.schema.schema_to_text, expected_result)

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="testapp_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="testapp_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="msmarco" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )

        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result)
        )

    def test_query_profile_to_text(self):
        expected_result = (
            '<query-profile id="default" type="root">\n'
            '    <field name="maxHits">100</field>\n'
            '    <field name="anotherField">string_value</field>\n'
            "</query-profile>"
        )

        self.assertEqual(self.app_package.query_profile_to_text, expected_result)

    def test_query_profile_type_to_text(self):
        expected_result = (
            '<query-profile-type id="root">\n'
            '    <field name="ranking.features.query(query_bert)" type="tensor&lt;float&gt;(x[768])" />\n'
            "</query-profile-type>"
        )
        self.assertEqual(self.app_package.query_profile_type_to_text, expected_result)


class TestApplicationPackageStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.mail = Schema(
            name="mail",
            mode="streaming",
            document=Document(
                fields=[
                    Field(
                        name="title", type="string", indexing=["attribute", "summary"]
                    )
                ]
            ),
        )
        self.calendar = Schema(
            name="calendar",
            mode="streaming",
            document=Document(
                fields=[
                    Field(
                        name="title", type="string", indexing=["attribute", "summary"]
                    )
                ]
            ),
        )
        self.event = Schema(
            name="event",
            mode="index",
            document=Document(
                fields=[
                    Field(
                        name="title", type="string", indexing=["attribute", "summary"]
                    )
                ]
            ),
        )
        self.app_package = ApplicationPackage(
            name="testapp", schema=[self.mail, self.calendar, self.event]
        )

    def test_generated_services_uses_mode_streaming(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="testapp_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="testapp_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="mail" mode="streaming"></document>\n'
            '            <document type="calendar" mode="streaming"></document>\n'
            '            <document type="event" mode="index"></document>\n'
            '            <document-processing chain="indexing" cluster="testapp_container" />\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result)
        )


class TestSchemaInheritance(unittest.TestCase):
    def setUp(self) -> None:
        self.news_schema = Schema(
            name="news",
            document=Document(
                fields=[
                    Field(
                        name="news_id", type="string", indexing=["attribute", "summary"]
                    )
                ]
            ),
        )
        self.mail = Schema(
            name="mail",
            inherits="news",
            document=Document(
                inherits="news",
                fields=[
                    Field(
                        name="mail_id", type="string", indexing=["attribute", "summary"]
                    ),
                ],
            ),
        )

        self.app_package = ApplicationPackage(
            name="testapp",
            schema=[self.news_schema, self.mail],
        )

    def test_schema_to_text(self):
        expected_mail_result = (
            "schema mail inherits news {\n"
            "    document mail inherits news {\n"
            "        field mail_id type string {\n"
            "            indexing: attribute | summary\n"
            "        }\n"
            "    }\n"
            "}"
        )
        self.assertEqual(
            self.app_package.get_schema(name="mail").schema_to_text,
            expected_mail_result,
        )


class TestApplicationPackageMultipleSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.news_schema = Schema(
            name="news",
            document=Document(
                fields=[
                    Field(
                        name="news_id", type="string", indexing=["attribute", "summary"]
                    ),
                    Field(
                        name="category_ctr_ref",
                        type="reference<category_ctr>",
                        indexing=["attribute"],
                    ),
                ]
            ),
            imported_fields=[
                ImportedField(
                    name="global_category_ctrs",
                    reference_field="category_ctr_ref",
                    field_to_import="ctrs",
                )
            ],
        )
        self.user_schema = Schema(
            name="user",
            document=Document(
                fields=[
                    Field(
                        name="user_id", type="string", indexing=["attribute", "summary"]
                    ),
                ]
            ),
        )
        self.category_ctr_schema = Schema(
            name="category_ctr",
            global_document=True,
            document=Document(
                fields=[
                    Field(
                        name="ctrs",
                        type="tensor<float>(category{})",
                        indexing=["attribute"],
                        attribute=["fast-search"],
                    ),
                ]
            ),
        )
        self.app_package = ApplicationPackage(
            name="testapp",
            schema=[self.news_schema, self.user_schema, self.category_ctr_schema],
        )

    def test_get_schema(self):
        self.assertEqual(self.app_package.get_schema(name="news"), self.news_schema)
        self.assertEqual(self.app_package.get_schema(name="user"), self.user_schema)
        self.assertEqual(
            self.app_package.get_schema(name="category_ctr"), self.category_ctr_schema
        )
        with self.assertRaises(AssertionError):
            self.app_package.get_schema()

    def test_schema_to_text(self):
        expected_news_result = (
            "schema news {\n"
            "    document news {\n"
            "        field news_id type string {\n"
            "            indexing: attribute | summary\n"
            "        }\n"
            "        field category_ctr_ref type reference<category_ctr> {\n"
            "            indexing: attribute\n"
            "        }\n"
            "    }\n"
            "    import field category_ctr_ref.ctrs as global_category_ctrs {}\n"
            "}"
        )
        expected_user_result = (
            "schema user {\n"
            "    document user {\n"
            "        field user_id type string {\n"
            "            indexing: attribute | summary\n"
            "        }\n"
            "    }\n"
            "}"
        )
        expected_category_ctr_result = (
            "schema category_ctr {\n"
            "    document category_ctr {\n"
            "        field ctrs type tensor<float>(category{}) {\n"
            "            indexing: attribute\n"
            "            attribute {\n"
            "                fast-search\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}"
        )

        expected_results = {
            "news": expected_news_result,
            "user": expected_user_result,
            "category_ctr": expected_category_ctr_result,
        }

        for schema in self.app_package.schemas:
            self.assertEqual(schema.schema_to_text, expected_results[schema.name])

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="testapp_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="testapp_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="news" mode="index"></document>\n'
            '            <document type="user" mode="index"></document>\n'
            '            <document type="category_ctr" mode="index" global="true"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )

        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )


class TestSimplifiedApplicationPackage(unittest.TestCase):
    def setUp(self) -> None:
        self.app_package = ApplicationPackage(name="testapp")

        self.app_package.schema.add_fields(
            Field(name="id", type="string", indexing=["attribute", "summary"]),
            Field(
                name="title",
                type="string",
                indexing=["index", "summary"],
                index="enable-bm25",
            ),
            Field(
                name="body",
                type="string",
                indexing=["index", "summary"],
                index="enable-bm25",
            ),
            Field(
                name="tensor_field",
                type="tensor<float>(x[128])",
                indexing=["attribute"],
                attribute=["fast-search", "fast-access"],
                ann=HNSW(
                    distance_metric="euclidean",
                    max_links_per_node=16,
                    neighbors_to_explore_at_insert=200,
                ),
            ),
            Field(
                name="embedding",
                type="tensor<bfloat16>(x[384])",
                is_document_field=False,
                indexing=[
                    '(input title || "") . " " . (input body || "")',
                    "embed embedder",
                    "attribute",
                    "index",
                ],
                index="hnsw",
            ),
        )
        self.app_package.schema.add_field_set(
            FieldSet(name="default", fields=["title", "body"])
        )
        self.app_package.schema.add_rank_profile(
            RankProfile(name="default", first_phase="nativeRank(title, body)")
        )
        self.app_package.schema.add_rank_profile(
            RankProfile(
                name="bm25",
                first_phase="bm25(title) + bm25(body)",
                inherits="default",
                global_phase=GlobalPhaseRanking(
                    rerank_count=10, expression="bm25(title)"
                ),
            )
        )
        self.app_package.query_profile_type.add_fields(
            QueryTypeField(
                name="ranking.features.query(query_bert)",
                type="tensor<float>(x[768])",
            )
        )
        self.app_package.query_profile.add_fields(
            QueryField(name="maxHits", value=100),
            QueryField(name="anotherField", value="string_value"),
        )

    def test_schema_to_text(self):
        self.maxDiff = None
        expected_result = """schema testapp {
    document testapp {
        field id type string {
            indexing: attribute | summary
        }
        field title type string {
            indexing: index | summary
            index: enable-bm25
        }
        field body type string {
            indexing: index | summary
            index: enable-bm25
        }
        field tensor_field type tensor<float>(x[128]) {
            indexing: attribute
            attribute {
                distance-metric: euclidean
                fast-search
                fast-access
            }
            index {
                hnsw {
                    max-links-per-node: 16
                    neighbors-to-explore-at-insert: 200
                }
            }
        }
    }
    field embedding type tensor<bfloat16>(x[384]) {
        indexing: (input title || "") . " " . (input body || "") | embed embedder | attribute | index
        index: hnsw
    }
    fieldset default {
        fields: title, body
    }
    rank-profile default {
        first-phase {
            expression {
                nativeRank(title, body)
            }
        }
    }
    rank-profile bm25 inherits default {
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
        global-phase {
            expression {
                bm25(title)
            }
            rerank-count: 10
        }
    }
}"""
        self.assertEqual(self.app_package.schema.schema_to_text, expected_result)

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="testapp_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="testapp_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="testapp" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )

        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )

    def test_query_profile_to_text(self):
        expected_result = (
            '<query-profile id="default" type="root">\n'
            '    <field name="maxHits">100</field>\n'
            '    <field name="anotherField">string_value</field>\n'
            "</query-profile>"
        )

        self.assertEqual(self.app_package.query_profile_to_text, expected_result)

    def test_query_profile_type_to_text(self):
        expected_result = (
            '<query-profile-type id="root">\n'
            '    <field name="ranking.features.query(query_bert)" type="tensor&lt;float&gt;(x[768])" />\n'
            "</query-profile-type>"
        )
        self.assertEqual(self.app_package.query_profile_type_to_text, expected_result)

    def test_rank_profile_diversity(self):
        rank_profile = RankProfile(
            name="diversity_test",
            diversity=Diversity(attribute="popularity", min_groups=5),
            first_phase="bm25(title) + bm25(body)",
        )
        self.assertEqual(rank_profile.name, "diversity_test")
        self.assertEqual(rank_profile.first_phase, "bm25(title) + bm25(body)")
        self.assertEqual(rank_profile.diversity.attribute, "popularity")
        self.assertEqual(rank_profile.diversity.min_groups, 5)

    def test_schema_to_text_with_diversity(self):
        schema = Schema(
            name="test_diversity",
            document=Document(
                fields=[
                    Field(name="title", type="string", indexing=["index", "summary"]),
                    Field(name="body", type="string", indexing=["index", "summary"]),
                    Field(name="popularity", type="int", indexing=["attribute"]),
                ]
            ),
            rank_profiles=[
                RankProfile(
                    name="diversity_test",
                    first_phase="bm25(title) + bm25(body)",
                    diversity=Diversity(attribute="popularity", min_groups=10),
                ),
            ],
        )
        expected_schema = """schema test_diversity {
    document test_diversity {
        field title type string {
            indexing: index | summary
        }
        field body type string {
            indexing: index | summary
        }
        field popularity type int {
            indexing: attribute
        }
    }
    rank-profile diversity_test {
        diversity {
            attribute: popularity
            min-groups: 10
        }
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
    }
}"""
        self.assertEqual(schema.schema_to_text, expected_schema)

    def test_rank_profile_match_phase(self):
        rank_profile = RankProfile(
            name="match_phase_test",
            first_phase="bm25(title) + bm25(body)",
            match_phase=MatchPhaseRanking(
                attribute="popularity", order="descending", max_hits=1000
            ),
        )
        self.assertEqual(rank_profile.name, "match_phase_test")
        self.assertEqual(rank_profile.first_phase, "bm25(title) + bm25(body)")
        self.assertEqual(rank_profile.match_phase.attribute, "popularity")
        self.assertEqual(rank_profile.match_phase.order, "descending")
        self.assertEqual(rank_profile.match_phase.max_hits, 1000)
        self.assertIsNone(rank_profile.match_phase.total_max_hits)

    def test_schema_to_text_with_match_phase_max_hits(self):
        schema = Schema(
            name="test_match_phase",
            document=Document(
                fields=[
                    Field(name="title", type="string", indexing=["index", "summary"]),
                    Field(name="body", type="string", indexing=["index", "summary"]),
                    Field(name="popularity", type="int", indexing=["attribute"]),
                ]
            ),
            rank_profiles=[
                RankProfile(name="default", first_phase="nativeRank(title, body)"),
                RankProfile(
                    name="match_phase_test",
                    first_phase="bm25(title) + bm25(body)",
                    match_phase=MatchPhaseRanking(
                        attribute="popularity", order="descending", max_hits=1000
                    ),
                ),
            ],
        )
        expected_schema = """schema test_match_phase {
    document test_match_phase {
        field title type string {
            indexing: index | summary
        }
        field body type string {
            indexing: index | summary
        }
        field popularity type int {
            indexing: attribute
        }
    }
    rank-profile default {
        first-phase {
            expression {
                nativeRank(title, body)
            }
        }
    }
    rank-profile match_phase_test {
        match-phase {
            attribute: popularity
            order: descending
            max-hits: 1000
        }
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
    }
}"""

        self.assertEqual(schema.schema_to_text, expected_schema)

    def test_schema_to_text_with_match_phase_total_max_hits(self):
        schema = Schema(
            name="test_match_phase",
            document=Document(
                fields=[
                    Field(name="title", type="string", indexing=["index", "summary"]),
                    Field(name="body", type="string", indexing=["index", "summary"]),
                    Field(name="popularity", type="int", indexing=["attribute"]),
                ]
            ),
            rank_profiles=[
                RankProfile(name="default", first_phase="nativeRank(title, body)"),
                RankProfile(
                    name="match_phase_test",
                    first_phase="bm25(title) + bm25(body)",
                    match_phase=MatchPhaseRanking(
                        attribute="popularity", order="descending", total_max_hits=10000
                    ),
                ),
            ],
        )
        expected_schema = """schema test_match_phase {
    document test_match_phase {
        field title type string {
            indexing: index | summary
        }
        field body type string {
            indexing: index | summary
        }
        field popularity type int {
            indexing: attribute
        }
    }
    rank-profile default {
        first-phase {
            expression {
                nativeRank(title, body)
            }
        }
    }
    rank-profile match_phase_test {
        match-phase {
            attribute: popularity
            order: descending
            total-max-hits: 10000
        }
        first-phase {
            expression {
                bm25(title) + bm25(body)
            }
        }
    }
}"""

        self.assertEqual(schema.schema_to_text, expected_schema)


class TestSimplifiedApplicationPackageWithMultipleSchemas(unittest.TestCase):
    def setUp(self) -> None:
        self.app_package = ApplicationPackage(name="news")

        self.app_package.schema.add_fields(
            Field(name="news_id", type="string", indexing=["attribute", "summary"]),
        )
        self.app_package.add_schema(
            Schema(
                name="user",
                document=Document(
                    fields=[
                        Field(
                            name="user_id",
                            type="string",
                            indexing=["attribute", "summary"],
                        )
                    ]
                ),
            )
        )

    def test_schema_to_text(self):
        expected_news_result = (
            "schema news {\n"
            "    document news {\n"
            "        field news_id type string {\n"
            "            indexing: attribute | summary\n"
            "        }\n"
            "    }\n"
            "}"
        )
        expected_user_result = (
            "schema user {\n"
            "    document user {\n"
            "        field user_id type string {\n"
            "            indexing: attribute | summary\n"
            "        }\n"
            "    }\n"
            "}"
        )
        expected_results = {"news": expected_news_result, "user": expected_user_result}

        for schema in self.app_package.schemas:
            self.assertEqual(schema.schema_to_text, expected_results[schema.name])

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="news_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="news_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="news" mode="index"></document>\n'
            '            <document type="user" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )


class TestComponentSetup(unittest.TestCase):
    def setUp(self) -> None:
        components = [
            Component(id="my-component", bundle="my-bundle"),
            Component(
                id="hf-embedder",
                type="hugging-face-embedder",
                parameters=[
                    Parameter("transformer-model", {"path": "my-models/model.onnx"}),
                    Parameter("tokenizer-model", {"path": "my-models/tokenizer.json"}),
                ],
            ),
            Component(
                id="my-custom-component",
                cls="com.example.MyCustomEmbedder",
                parameters=[
                    Parameter(
                        "config",
                        {"name": "com.example.my-embedder"},
                        [
                            Parameter("model", {"model-id": "minilm-l6-v2"}),
                            Parameter("vocab", {"path": "files/vocab.txt"}),
                            Parameter("myValue", {}, "foo"),
                        ],
                    ),
                ],
            ),
        ]
        self.app_package = ApplicationPackage(name="content", components=components)

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="content_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            '        <component id="my-component" bundle="my-bundle"/>\n'
            '        <component id="hf-embedder" type="hugging-face-embedder">\n'
            '            <transformer-model path="my-models/model.onnx"/>\n'
            '            <tokenizer-model path="my-models/tokenizer.json"/>\n'
            "        </component>\n"
            '        <component id="my-custom-component" class="com.example.MyCustomEmbedder">\n'
            '            <config name="com.example.my-embedder">\n'
            '                <model model-id="minilm-l6-v2"/>\n'
            '                <vocab path="files/vocab.txt"/>\n'
            "                <myValue>foo</myValue>\n"
            "            </config>\n"
            "        </component>\n"
            "    </container>\n"
            '    <content id="content_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="content" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )


class TestClientTokenSetup(unittest.TestCase):
    def setUp(self) -> None:
        clients = [
            AuthClient(
                id="mtls",
                permissions=["read"],
                parameters=[Parameter("certificate", {"file": "security/clients.pem"})],
            ),
            AuthClient(
                id="token",
                permissions=["read"],
                parameters=[Parameter("token", {"id": "accessToken"})],
            ),
        ]
        self.app_package = ApplicationPackage(name="content", auth_clients=clients)

    def test_services_to_text(self):
        self.maxDiff = None
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="content_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "        <clients>\n"
            '            <client id="mtls" permissions="read">\n'
            '                <certificate file="security/clients.pem"/>\n'
            "            </client>\n"
            '            <client id="token" permissions="read">\n'
            '                <token id="accessToken"/>\n'
            "            </client>\n"
            "        </clients>\n"
            "    </container>\n"
            '    <content id="content_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="content" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )

        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )


class TestClientsWithCluster(unittest.TestCase):
    def setUp(self) -> None:
        schema_name = "test"
        clients = [
            AuthClient(
                id="mtls",
                permissions=["read", "write"],
                parameters=[Parameter("certificate", {"file": "security/clients.pem"})],
            ),
            AuthClient(
                id="token",
                permissions=["read", "write"],
                parameters=[Parameter("token", {"id": "accessToken"})],
            ),
        ]
        clusters = [
            ContentCluster(
                id=f"{schema_name}_content",
                nodes=Nodes(count="2"),
                document_name=schema_name,
                min_redundancy="2",
            ),
            ContainerCluster(
                id=f"{schema_name}_container",
                nodes=Nodes(count="2"),
                auth_clients=clients,
            ),
        ]
        self.app_package = ApplicationPackage(
            name="testapp",
            clusters=clusters,
        )

    def test_services_to_text(self):
        self.maxDiff = None
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <content id="test_content" version="1.0">\n'
            '        <nodes count="2"/>\n'
            "        <min-redundancy>2</min-redundancy>\n"
            "        <documents>\n"
            '            <document type="test" mode="index"></document>\n'
            "        </documents>\n"
            "    </content>\n"
            '    <container id="test_container" version="1.0">\n'
            '        <nodes count="2"/>\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "        <clients>\n"
            '            <client id="mtls" permissions="read,write">\n'
            '                <certificate file="security/clients.pem"/>\n'
            "            </client>\n"
            '            <client id="token" permissions="read,write">\n'
            '                <token id="accessToken"/>\n'
            "            </client>\n"
            "        </clients>\n"
            "    </container>\n"
            "</services>"
        )
        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )


class TestValidAppName(unittest.TestCase):
    def test_invalid_name(self):
        for name in [
            "",
            "42testapp",  # does not start with a letter
            "testApp",  # uppercase
            "test.app",  # dot
            "-testapp",  # leading dash
            "_testapp",  # leading underscore
            "test app",  # space
            "a" * 41,  # too long
        ]:
            with self.subTest(name=name):
                with pytest.raises(ValueError):
                    ApplicationPackage(name=name)

    def test_valid_name(self):
        for name in [
            "testapp",
            "test-app",
            "test_app",  # underscores are fine for a self-hosted application
            "search2",
            "my-search-app",
            "a" * 40,
        ]:
            with self.subTest(name=name):
                self.assertEqual(ApplicationPackage(name=name).name, name)

    def test_cloud_reserved_names_are_allowed(self):
        # 'api' and 'default' are reserved as Vespa Cloud names, which an application
        # package name is not.
        for name in ["api", "default"]:
            with self.subTest(name=name):
                self.assertEqual(ApplicationPackage(name=name).name, name)

    def test_default_schema_name_has_no_dashes(self):
        # Schema names are Vespa identifiers, which cannot contain dashes.
        app_package = ApplicationPackage(name="my-test-app")
        self.assertEqual(app_package.name, "my-test-app")
        self.assertEqual(app_package.schema.name, "my_test_app")


class TestFieldAlias(unittest.TestCase):
    def setUp(self) -> None:
        self.test_schema = Schema(
            name="alias_test_schema",
            document=Document(
                fields=[
                    Field(
                        name="single_aliased_field",
                        type="string",
                        alias=["single_aliased_field_alias"],
                    ),
                    Field(
                        name="single_component_aliased_field",
                        type="string",
                        alias=["component:component_alias"],
                    ),
                    Field(
                        name="multiple_aliased_field",
                        type="string",
                        alias=[
                            "first_alias",
                            "second_alias",
                            "third_alias",
                            "fourth_component: fourth_alias",
                        ],
                    ),
                ]
            ),
        )

        self.app_package = ApplicationPackage(
            name="testapp",
            schema=[self.test_schema],
        )

    def test_alias_to_schema(self) -> None:
        expected_result = (
            "schema alias_test_schema {\n"
            "    document alias_test_schema {\n"
            "        field single_aliased_field type string {\n"
            "            alias: single_aliased_field_alias\n"
            "        }\n"
            "        field single_component_aliased_field type string {\n"
            "            alias component: component_alias\n"
            "        }\n"
            "        field multiple_aliased_field type string {\n"
            "            alias: first_alias\n"
            "            alias: second_alias\n"
            "            alias: third_alias\n"
            "            alias fourth_component: fourth_alias\n"
            "        }\n"
            "    }\n"
            "}"
        )
        self.assertEqual(
            self.app_package.get_schema("alias_test_schema").schema_to_text,
            expected_result,
        )


class TestCluster(unittest.TestCase):
    def setUp(self) -> None:
        clusters = [
            ContainerCluster(
                id="test_container",
                nodes=Nodes(
                    count="1",
                    parameters=[
                        Parameter(
                            "resources",
                            {"vcpu": "4.0", "memory": "16Gb", "disk": "125Gb"},
                            [Parameter("gpu", {"count": "1", "memory": "16Gb"})],
                        ),
                    ],
                ),
                components=[
                    Component(
                        id="e5",
                        type="hugging-face-embedder",
                        parameters=[
                            Parameter(
                                "transformer-model", {"path": "model/model.onnx"}
                            ),
                            Parameter(
                                "tokenizer-model", {"path": "model/tokenizer.json"}
                            ),
                        ],
                    )
                ],
            ),
            ContentCluster(id="test_content", document_name="test"),
        ]

        self.app_package = ApplicationPackage(name="test", clusters=clusters)

    def test_services_to_text(self):
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="test_container" version="1.0">\n'
            '        <nodes count="1">\n'
            '            <resources vcpu="4.0" memory="16Gb" disk="125Gb">\n'
            '                <gpu count="1" memory="16Gb"/>\n'
            "            </resources>\n"
            "        </nodes>\n"
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            '        <component id="e5" type="hugging-face-embedder">\n'
            '            <transformer-model path="model/model.onnx"/>\n'
            '            <tokenizer-model path="model/tokenizer.json"/>\n'
            "        </component>\n"
            "    </container>\n"
            '    <content id="test_content" version="1.0">\n'
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "        <min-redundancy>1</min-redundancy>\n"
            "        <documents>\n"
            '            <document type="test" mode="index"></document>\n'
            "        </documents>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(self.app_package.services_to_text, expected_result)
        self.assertTrue(
            compare_xml(self.app_package.services_to_text_vt, expected_result),
        )

    def test_container_cluster_without_nodes(self):
        app_package = ApplicationPackage(
            name="test",
            clusters=[
                ContainerCluster(id="test_container"),
                ContentCluster(id="test_content", document_name="test"),
            ],
        )
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="test_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            "    </container>\n"
            '    <content id="test_content" version="1.0">\n'
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "        <min-redundancy>1</min-redundancy>\n"
            "        <documents>\n"
            '            <document type="test" mode="index"></document>\n'
            "        </documents>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(app_package.services_to_text, expected_result)
        self.assertTrue(compare_xml(app_package.services_to_text_vt, expected_result))


class TestParameterWithoutArgs(unittest.TestCase):
    def test_services_to_text(self):
        app_package = ApplicationPackage(
            name="content",
            components=[
                Component(
                    id="hf-embedder",
                    type="hugging-face-embedder",
                    parameters=[
                        Parameter("transformer-model", {"path": "model.onnx"}),
                        Parameter("max-tokens", children="512"),
                    ],
                )
            ],
        )
        expected_result = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<services version="1.0">\n'
            '    <container id="content_container" version="1.0">\n'
            "        <search></search>\n"
            "        <document-api></document-api>\n"
            "        <document-processing></document-processing>\n"
            '        <component id="hf-embedder" type="hugging-face-embedder">\n'
            '            <transformer-model path="model.onnx"/>\n'
            "            <max-tokens>512</max-tokens>\n"
            "        </component>\n"
            "    </container>\n"
            '    <content id="content_content" version="1.0">\n'
            "        <redundancy>1</redundancy>\n"
            "        <documents>\n"
            '            <document type="content" mode="index"></document>\n'
            "        </documents>\n"
            "        <nodes>\n"
            '            <node distribution-key="0" hostalias="node1"></node>\n'
            "        </nodes>\n"
            "    </content>\n"
            "</services>"
        )
        self.assertEqual(app_package.services_to_text, expected_result)
        self.assertTrue(compare_xml(app_package.services_to_text_vt, expected_result))


class TestAuthClientEquality(unittest.TestCase):
    def setUp(self) -> None:
        self.clients_one = [
            AuthClient(
                id="mtls",
                permissions=["read", "write"],
                parameters=[Parameter("certificate", {"file": "security/clients.pem"})],
            ),
            AuthClient(
                id="token",
                permissions=["read"],
                parameters=[Parameter("token", {"id": "accessToken"})],
            ),
        ]

        self.clients_two = [
            AuthClient(
                id="token",
                permissions=["read"],
                parameters=[Parameter("token", {"id": "accessToken"})],
            ),
            AuthClient(
                id="mtls",
                permissions=["read", "write"],
                parameters=[Parameter("certificate", {"file": "security/clients.pem"})],
            ),
        ]

        self.clients_three = [
            AuthClient(
                id="mtls",
                permissions=["read"],
                parameters=[Parameter("certificate", {"file": "security/clients.pem"})],
            ),
            AuthClient(
                id="foo",
                permissions=["read"],
                parameters=[Parameter("token", {"id": "bar"})],
            ),
        ]

    def test_auth_client_equality(self):
        # Test equality between two lists with different order
        self.assertEqual(sorted(self.clients_one), sorted(self.clients_two))

        # Test inequality between different client lists
        self.assertNotEqual(self.clients_one, self.clients_three)


class TestDeploymentConfiguration(unittest.TestCase):
    def test_deployment_to_text(self):
        deploy_config = DeploymentConfiguration(
            environment="prod", regions=["aws-us-east-1c", "aws-us-west-2a"]
        )

        app_package = ApplicationPackage(name="test", deployment_config=deploy_config)

        expected_result = textwrap.dedent("""\
            <deployment version="1.0">
                <prod>
                    <region>aws-us-east-1c</region>
                    <region>aws-us-west-2a</region>
                </prod>
            </deployment>""")

        self.assertEqual(expected_result, app_package.deployment_to_text)

    def test_steps_with_delay_and_test(self):
        deploy_config = DeploymentConfiguration(
            environment="prod",
            steps=[
                Region("aws-us-east-1c"),
                Delay(minutes=10),
                Test("aws-us-east-1c"),
                Region("aws-eu-west-1a"),
            ],
        )
        app_package = ApplicationPackage(name="test", deployment_config=deploy_config)
        expected_result = textwrap.dedent("""\
            <deployment version="1.0">
                <prod>
                    <region>aws-us-east-1c</region>
                    <delay minutes="10"/>
                    <test>aws-us-east-1c</test>
                    <region>aws-eu-west-1a</region>
                </prod>
            </deployment>""")
        self.assertEqual(expected_result, app_package.deployment_to_text)
        self.assertEqual(["aws-us-east-1c", "aws-eu-west-1a"], deploy_config.regions)
        self.assertEqual([Test("aws-us-east-1c")], deploy_config.tests)

    def test_steps_string_shorthand_and_full_delay(self):
        deploy_config = DeploymentConfiguration(
            environment="prod",
            steps=[
                "aws-us-east-1c",
                Delay(hours=1, minutes=2, seconds=3),
                "aws-eu-west-1a",
            ],
        )
        self.assertEqual(
            [
                Region("aws-us-east-1c"),
                Delay(hours=1, minutes=2, seconds=3),
                Region("aws-eu-west-1a"),
            ],
            deploy_config.steps,
        )
        self.assertIn(
            '<delay hours="1" minutes="2" seconds="3"/>', deploy_config.to_xml_string()
        )
        self.assertEqual([], deploy_config.tests)

    def test_regions_and_steps_are_equivalent(self):
        from_regions = DeploymentConfiguration(environment="prod", regions=["a", "b"])
        from_steps = DeploymentConfiguration(environment="prod", steps=["a", "b"])
        self.assertEqual(from_regions, from_steps)
        self.assertEqual(from_regions.to_xml_string(), from_steps.to_xml_string())
        self.assertEqual(
            "DeploymentConfiguration(environment='prod', regions=['a', 'b'])",
            repr(from_regions),
        )
        self.assertEqual(
            "DeploymentConfiguration(environment='prod', steps=[Region('a'), Region('b')])",
            repr(from_steps),
        )

    def test_test_must_follow_its_region(self):
        with self.assertRaises(ValueError):
            DeploymentConfiguration(environment="prod", steps=[Test("aws-us-east-1c")])
        with self.assertRaises(ValueError):
            DeploymentConfiguration(
                environment="prod",
                steps=[Region("aws-us-east-1c"), Test("aws-eu-west-1a")],
            )

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            DeploymentConfiguration(environment="prod", regions=["a"], steps=["a"])
        with self.assertRaises(TypeError):
            DeploymentConfiguration(environment="prod", steps=[3])
        with self.assertRaises(ValueError):
            Delay()
        with self.assertRaises(ValueError):
            Delay(minutes=-1)
        with self.assertRaises(ValueError):
            Delay(minutes=True)
        with self.assertRaises(ValueError):
            Region("")
        with self.assertRaises(ValueError):
            Test(" ")

    def test_step_repr(self):
        self.assertEqual("Region('a')", repr(Region("a")))
        self.assertEqual("Delay(minutes=10)", repr(Delay(minutes=10)))
        self.assertEqual("Delay(hours=1, seconds=3)", repr(Delay(hours=1, seconds=3)))
        self.assertEqual("Test('a')", repr(Test("a")))

    def test_steps_written_to_files_and_zip(self):
        deploy_config = DeploymentConfiguration(
            environment="prod",
            steps=[Region("aws-us-east-1c"), Delay(minutes=5), Test("aws-us-east-1c")],
        )
        app_package = ApplicationPackage(name="test", deployment_config=deploy_config)
        with tempfile.TemporaryDirectory() as tmp:
            app_package.to_files(tmp)
            with open(os.path.join(tmp, "deployment.xml")) as f:
                self.assertEqual(app_package.deployment_to_text, f.read())
        with zipfile.ZipFile(app_package.to_zip()) as zf:
            self.assertEqual(
                app_package.deployment_to_text, zf.read("deployment.xml").decode()
            )


class TestProductionTest(unittest.TestCase):
    """Mirrors the Vespa CLI production test validator (client/go/internal/cli/cmd/test_production.go)
    and its fixtures in testdata/tests/production-test/."""

    def _gated_deployment(self):
        return DeploymentConfiguration(
            environment="prod",
            steps=[Region("aws-us-east-1c"), Delay(minutes=5), Test("aws-us-east-1c")],
        )

    def test_cli_fixture_metric_test_yaml(self):
        # testdata/tests/production-test/metric-test.yaml
        test = ProductionTest.from_dict(
            {
                "name": "cpu check",
                "metric": "cpu-utilization-container",
                "duration": "5m",
                "max": 85,
            }
        )
        self.assertEqual("cpu check", test.name)
        self.assertEqual("cpu-utilization-container", test.metric)
        self.assertEqual("5m", test.duration)
        self.assertIsNone(test.min)
        self.assertEqual(85, test.max)

    def test_cli_fixture_metric_suite_json(self):
        # testdata/tests/production-test/metric-suite.json
        suite = {
            "tests": [
                {
                    "name": "container cpu check",
                    "metric": "cpu-utilization-container",
                    "duration": "5m",
                    "max": 10,
                },
                {
                    "name": "content cpu check",
                    "metric": "cpu-utilization-content",
                    "duration": "5m",
                    "max": 10,
                },
            ]
        }
        tests = [ProductionTest.from_dict(t) for t in suite["tests"]]
        app_package = ApplicationPackage(
            name="test",
            deployment_config=self._gated_deployment(),
            production_tests=tests,
        )
        self.assertEqual(suite, json.loads(app_package.production_tests_to_text))

    def test_cli_fixture_metric_missing_bounds_json(self):
        # testdata/tests/production-test/metric-missing-bounds.json
        with self.assertRaisesRegex(ValueError, "at least one of 'min' and 'max'"):
            ProductionTest.from_dict(
                {
                    "name": "no bounds check",
                    "metric": "cpu-utilization-container",
                    "duration": "5m",
                }
            )

    def test_cli_fixture_metric_invalid_preset_yaml(self):
        # testdata/tests/production-test/metric-invalid-preset.yaml
        with self.assertRaisesRegex(
            ValueError, "'not-a-real-metric' is not a known metric preset"
        ):
            ProductionTest.from_dict(
                {
                    "name": "bogus metric check",
                    "metric": "not-a-real-metric",
                    "duration": "5m",
                    "max": 10,
                }
            )

    def test_metric_preset_validation_can_be_disabled(self):
        test = ProductionTest(
            metric="brand-new-preset",
            duration="5m",
            max=1,
            validate_metric_preset=False,
        )
        self.assertEqual("brand-new-preset", test.metric)
        test = ProductionTest.from_dict(
            {"metric": "brand-new-preset", "duration": "5m", "max": 1},
            validate_metric_preset=False,
        )
        self.assertEqual("brand-new-preset", test.metric)
        with self.assertRaises(ValueError):
            ProductionTest.from_dict(
                {"metric": "brand-new-preset", "duration": "5m", "max": 1}
            )

    def test_vendored_metric_presets(self):
        presets = metric_presets()
        self.assertIsInstance(presets, frozenset)
        self.assertGreaterEqual(len(presets), 247)
        for name in ("cpu-utilization-container", "query-latency-p95", "restarts"):
            self.assertIn(name, presets)
        for name in presets:
            ProductionTest(metric=name, duration="5m", max=1)
        source = metric_presets_source()
        self.assertEqual("vespa-engine/vespa", source["repository"])
        self.assertEqual(
            "client/go/internal/cli/cmd/metric-presets.json", source["path"]
        )
        self.assertRegex(source["ref"], r"^v\d+\.\d+\.\d+$")

    def test_vendored_file_is_verbatim_cli_format(self):
        # Keep the file byte-comparable with upstream: a sorted JSON list of unique strings.
        path = importlib.resources.files("vespa.resources").joinpath(
            "metric-presets.json"
        )
        names = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(names, list)
        self.assertEqual(sorted(set(names)), names)
        self.assertTrue(all(isinstance(n, str) and n for n in names))
        self.assertEqual(frozenset(names), metric_presets())

    def test_duration_validation(self):
        for valid in ("30s", "5m", "1h", "2d", "600s"):
            ProductionTest(metric="cpu-utilization-container", duration=valid, max=1)
        for invalid in ("0m", "-5m", "5", "m", "5 m", "5min", "1.5h", "", "5M"):
            with self.subTest(duration=invalid):
                with self.assertRaisesRegex(ValueError, "duration"):
                    ProductionTest(
                        metric="cpu-utilization-container", duration=invalid, max=1
                    )
        with self.assertRaisesRegex(ValueError, "duration"):
            ProductionTest(metric="cpu-utilization-container", duration=5, max=1)

    def test_required_fields_and_bounds(self):
        with self.assertRaisesRegex(ValueError, "'metric'"):
            ProductionTest(metric="", duration="5m", max=1)
        with self.assertRaisesRegex(ValueError, "'metric'"):
            ProductionTest.from_dict({"duration": "5m", "max": 1})
        with self.assertRaisesRegex(ValueError, "'duration'"):
            ProductionTest.from_dict({"metric": "cpu-utilization-container", "max": 1})
        with self.assertRaisesRegex(ValueError, "'min'.*'max'"):
            ProductionTest(
                metric="cpu-utilization-container", duration="5m", min=5, max=1
            )
        ProductionTest(
            metric="cpu-utilization-container", duration="5m", min=1, max=1
        )  # equal is fine
        with self.assertRaisesRegex(ValueError, "must be a number"):
            ProductionTest(metric="cpu-utilization-container", duration="5m", max="85")
        with self.assertRaisesRegex(ValueError, "must be a number"):
            ProductionTest(metric="cpu-utilization-container", duration="5m", max=True)
        with self.assertRaisesRegex(ValueError, "unknown field"):
            ProductionTest.from_dict(
                {
                    "metric": "cpu-utilization-container",
                    "duration": "5m",
                    "max": 1,
                    "steps": [],
                }
            )

    def test_to_dict_roundtrip_and_repr(self):
        test = ProductionTest(
            metric="query-latency-p95", duration="5m", min=0, max=200.5
        )
        self.assertEqual(
            {"metric": "query-latency-p95", "duration": "5m", "min": 0, "max": 200.5},
            test.to_dict(),
        )
        self.assertEqual(test, ProductionTest.from_dict(test.to_dict()))
        self.assertEqual(
            "ProductionTest(metric='query-latency-p95', duration='5m', min=0, max=200.5)",
            repr(test),
        )
        self.assertEqual(
            "ProductionTest(name='cpu check', metric='cpu-utilization-container', duration='1h', max=85)",
            repr(
                ProductionTest(
                    name="cpu check",
                    metric="cpu-utilization-container",
                    duration="1h",
                    max=85,
                )
            ),
        )

    def test_production_tests_to_text_format(self):
        app_package = ApplicationPackage(
            name="test",
            deployment_config=self._gated_deployment(),
            production_tests=[
                ProductionTest(
                    name="cpu check",
                    metric="cpu-utilization-container",
                    duration="10m",
                    max=85,
                )
            ],
        )
        expected = textwrap.dedent("""\
            {
              "tests": [
                {
                  "name": "cpu check",
                  "metric": "cpu-utilization-container",
                  "duration": "10m",
                  "max": 85
                }
              ]
            }
            """)
        self.assertEqual(expected, app_package.production_tests_to_text)

    def test_written_to_files_and_zip(self):
        app_package = ApplicationPackage(
            name="test",
            deployment_config=self._gated_deployment(),
            production_tests=[
                ProductionTest(metric="cpu-utilization-container", duration="5m", max=1)
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            app_package.to_files(tmp)
            with open(os.path.join(tmp, PRODUCTION_TEST_FILE)) as f:
                self.assertEqual(app_package.production_tests_to_text, f.read())
        with zipfile.ZipFile(app_package.to_zip()) as zf:
            self.assertEqual(
                app_package.production_tests_to_text,
                zf.read(PRODUCTION_TEST_FILE).decode(),
            )

    def test_not_written_when_absent(self):
        app_package = ApplicationPackage(
            name="test", deployment_config=self._gated_deployment()
        )
        self.assertEqual([], app_package.production_tests)
        with zipfile.ZipFile(app_package.to_zip()) as zf:
            self.assertNotIn(PRODUCTION_TEST_FILE, zf.namelist())
        with tempfile.TemporaryDirectory() as tmp:
            app_package.to_files(tmp)
            self.assertFalse(os.path.exists(os.path.join(tmp, "tests")))

    def test_warns_without_test_step(self):
        tests = [
            ProductionTest(metric="cpu-utilization-container", duration="5m", max=1)
        ]
        for label, config in (
            ("no deployment_config", None),
            (
                "regions only",
                DeploymentConfiguration(environment="prod", regions=["aws-us-east-1c"]),
            ),
            (
                "vt without test",
                deployment(prod(region("aws-us-east-1c")), version="1.0"),
            ),
        ):
            with self.subTest(label):
                with self.assertWarnsRegex(UserWarning, "no production test step"):
                    ApplicationPackage(
                        name="test", deployment_config=config, production_tests=tests
                    )

    def test_no_warning_with_test_step(self):
        tests = [
            ProductionTest(metric="cpu-utilization-container", duration="5m", max=1)
        ]
        vt_config = deployment(
            prod(
                region("aws-us-east-1c"), delay(minutes="10"), test_("aws-us-east-1c")
            ),
            version="1.0",
        )
        for label, config in (
            ("DeploymentConfiguration", self._gated_deployment()),
            ("VT", vt_config),
        ):
            with self.subTest(label):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    ApplicationPackage(
                        name="test", deployment_config=config, production_tests=tests
                    )

    def test_type_and_include_files_conflict(self):
        with self.assertRaises(TypeError):
            ApplicationPackage(
                name="test",
                deployment_config=self._gated_deployment(),
                production_tests=[
                    {"metric": "cpu-utilization-container", "duration": "5m", "max": 1}
                ],
            )
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            with self.assertRaisesRegex(
                ValueError, "conflicts with the file written for production_tests"
            ):
                ApplicationPackage(
                    name="test",
                    deployment_config=self._gated_deployment(),
                    production_tests=[
                        ProductionTest(
                            metric="cpu-utilization-container", duration="5m", max=1
                        )
                    ],
                    include_files=[(f.name, PRODUCTION_TEST_FILE)],
                )
            # Other files in tests/production-test/ are still allowed alongside.
            app_package = ApplicationPackage(
                name="test",
                deployment_config=self._gated_deployment(),
                production_tests=[
                    ProductionTest(
                        metric="cpu-utilization-container", duration="5m", max=1
                    )
                ],
                include_files=[(f.name, "tests/production-test/extra.json")],
            )
            self.assertEqual(1, len(app_package.include_files))


class TestValidateProductionTestFiles(unittest.TestCase):
    """Mirrors `vespa test tests/production-test` in dry-run mode, as run by `vespa prod deploy`."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "tests" / "production-test"
        self.dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name, content):
        path = self.dir / name
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return path

    def test_json_single_and_suite(self):
        self._write(
            "single.json",
            {
                "name": "query latency check",
                "metric": "query-latency-p95",
                "duration": "5m",
                "max": 200,
            },
        )
        self._write(
            "suite.json",
            {
                "tests": [
                    {
                        "name": "container cpu check",
                        "metric": "cpu-utilization-container",
                        "duration": "5m",
                        "max": 10,
                    },
                    {
                        "name": "content cpu check",
                        "metric": "cpu-utilization-content",
                        "duration": "5m",
                        "max": 10,
                    },
                ]
            },
        )
        tests = validate_production_test_files(self.dir)
        self.assertEqual(
            ["query latency check", "container cpu check", "content cpu check"],
            [t.name for t in tests],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("yaml"), "PyYAML is not installed in this environment"
    )
    def test_yaml_single_and_suite(self):
        self._write(
            "metric-test.yaml",
            "name: cpu check\nmetric: cpu-utilization-container\nduration: 5m\nmax: 85\n",
        )
        self._write(
            "suite.yml",
            "tests:\n  - name: node count check\n    metric: node-count-max\n    duration: 5m\n    max: 10\n"
            "  - name: documents count check\n    metric: documents-count-active\n    duration: 5m\n    min: 1\n",
        )
        tests = validate_production_test_files(self.dir)
        self.assertEqual(
            ["cpu check", "node count check", "documents count check"],
            [t.name for t in tests],
        )
        self.assertEqual(1, tests[2].min)

    def test_yaml_skipped_with_warning_without_pyyaml(self):
        self._write(
            "metric-test.yaml",
            "name: cpu check\nmetric: not-a-real-metric\nduration: 5m\nmax: 85\n",
        )
        with patch.dict(sys.modules, {"yaml": None}):
            with self.assertWarnsRegex(UserWarning, "PyYAML is not installed"):
                self.assertEqual([], validate_production_test_files(self.dir))

    def test_legacy_and_other_files_are_ignored(self):
        self._write("legacy.json", {"steps": [{"request": {"uri": "/search/"}}]})
        self._write("README.md", "# not a test")
        (self.dir / "subdir").mkdir()
        self.assertEqual([], validate_production_test_files(self.dir))

    def test_errors_name_the_file_and_test(self):
        path = self._write(
            "metric-invalid-preset.json",
            {
                "name": "bogus metric check",
                "metric": "not-a-real-metric",
                "duration": "5m",
                "max": 10,
            },
        )
        with self.assertRaisesRegex(
            ValueError,
            f"Invalid test 'bogus metric check' in {re.escape(str(path))}: .*not a known metric preset",
        ):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write(
            "metric-missing-bounds.json",
            {
                "name": "no bounds check",
                "metric": "cpu-utilization-container",
                "duration": "5m",
            },
        )
        with self.assertRaisesRegex(
            ValueError,
            "Invalid test 'no bounds check' in .*at least one of 'min' and 'max'",
        ):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write(
            "unnamed.json",
            {"metric": "cpu-utilization-container", "duration": "5x", "max": 1},
        )
        with self.assertRaisesRegex(
            ValueError, "Invalid test '<unnamed test>' in .*invalid duration"
        ):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write("unknown-type.json", {"name": "what am i"})
        with self.assertRaisesRegex(ValueError, "Could not determine test type"):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write("empty-suite.json", {"tests": []})
        with self.assertRaisesRegex(ValueError, "Found no tests"):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write("broken.json", "{not json")
        with self.assertRaisesRegex(ValueError, "Failed parsing production test"):
            validate_production_test_files(self.dir)
        path.unlink()

        path = self._write("list.json", [1, 2])
        with self.assertRaisesRegex(ValueError, "expected a single test object"):
            validate_production_test_files(self.dir)

    def test_preset_validation_can_be_disabled(self):
        self._write(
            "new.json", {"metric": "brand-new-preset", "duration": "5m", "max": 1}
        )
        with self.assertRaises(ValueError):
            validate_production_test_files(self.dir)
        tests = validate_production_test_files(self.dir, validate_metric_preset=False)
        self.assertEqual("brand-new-preset", tests[0].metric)

    def test_files_written_by_application_package_validate(self):
        app_package = ApplicationPackage(
            name="test",
            deployment_config=DeploymentConfiguration(
                environment="prod", steps=[Region("r"), Delay(minutes=1), Test("r")]
            ),
            production_tests=[
                ProductionTest(name="a", metric="restarts", duration="1h", max=0),
                ProductionTest(
                    metric="query-latency-p95", duration="5m", min=0, max=200
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            app_package.to_files(tmp)
            tests = validate_production_test_files(
                Path(tmp) / "tests" / "production-test"
            )
        self.assertEqual(app_package.production_tests, tests)


class TestSchemaStructField(unittest.TestCase):
    def setUp(self):
        self.app_package = ApplicationPackage(name="struct")

        mystruct = Struct("mystruct", [Field("key", "string"), Field("value", "int")])

        my_array = Field(
            "my_array",
            "array<mystruct>",
            ["summary"],
            struct_fields=[
                StructField(
                    "key",
                    indexing=["attribute"],
                    attribute=["fast-search"],
                    rank="filter",
                )
            ],
        )

        self.app_package.schema.document = Document([my_array], None, [mystruct])

    def test_schema_to_text(self):
        expected_result = (
            "schema struct {\n"
            "    document struct {\n"
            "        field my_array type array<mystruct> {\n"
            "            indexing: summary\n"
            "            struct-field key {\n"
            "                indexing: attribute\n"
            "                attribute {\n"
            "                    fast-search\n"
            "                }\n"
            "                rank: filter\n"
            "            }\n"
            "        }\n"
            "        struct mystruct {\n"
            "            field key type string {\n"
            "            }\n"
            "            field value type int {\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}"
        )
        self.assertEqual(self.app_package.schema.schema_to_text, expected_result)

    def test_struct_field_query_command(self):
        my_array = Field(
            "my_array",
            "array<mystruct>",
            ["summary"],
            query_command=['"parent"'],
            struct_fields=[
                StructField(
                    "key", indexing=["attribute"], query_command=['"exact %%"']
                ),
                StructField("value", indexing=["attribute"]),
            ],
        )
        mystruct = Struct("mystruct", [Field("key", "string"), Field("value", "int")])
        self.app_package.schema.document = Document([my_array], None, [mystruct])
        expected_field = (
            "        field my_array type array<mystruct> {\n"
            "            indexing: summary\n"
            '            query-command: "parent"\n'
            "            struct-field key {\n"
            "                indexing: attribute\n"
            '                query-command: "exact %%"\n'
            "            }\n"
            "            struct-field value {\n"
            "                indexing: attribute\n"
            "            }\n"
            "        }\n"
        )
        self.assertIn(expected_field, self.app_package.schema.schema_to_text)

    def test_struct_field_does_not_repeat_parent_alias(self):
        # A parent field's alias should only be rendered on the field itself.
        my_map = Field(
            "my_map",
            "map<string, string>",
            ["summary"],
            alias=["m"],
            struct_fields=[
                StructField("key", indexing=["attribute"]),
                StructField("value", indexing=["attribute"]),
            ],
        )
        self.app_package.schema.document = Document([my_map])
        expected_field = (
            "        field my_map type map<string, string> {\n"
            "            indexing: summary\n"
            "            alias: m\n"
            "            struct-field key {\n"
            "                indexing: attribute\n"
            "            }\n"
            "            struct-field value {\n"
            "                indexing: attribute\n"
            "            }\n"
            "        }\n"
        )
        self.assertIn(expected_field, self.app_package.schema.schema_to_text)

    def test_struct_field_alias(self):
        elements = Field(
            "elements",
            "array<mystruct>",
            ["summary"],
            struct_fields=[
                StructField(
                    "key",
                    indexing=["attribute"],
                    alias=["element_key", "key: key_alias"],
                ),
                StructField("value", indexing=["attribute"], alias=["element_value"]),
            ],
        )
        self.app_package.schema.document = Document([elements])
        expected_field = (
            "        field elements type array<mystruct> {\n"
            "            indexing: summary\n"
            "            struct-field key {\n"
            "                indexing: attribute\n"
            "                alias: element_key\n"
            "                alias key: key_alias\n"
            "            }\n"
            "            struct-field value {\n"
            "                indexing: attribute\n"
            "                alias: element_value\n"
            "            }\n"
            "        }\n"
        )
        self.assertIn(expected_field, self.app_package.schema.schema_to_text)

    def test_struct_field_alias_with_parent_alias(self):
        # The parent alias stays on the field, and the struct-field renders its own alias.
        my_map = Field(
            "my_map",
            "map<string, string>",
            ["summary"],
            alias=["m"],
            struct_fields=[
                StructField("key", indexing=["attribute"]),
                StructField("value", indexing=["attribute"], alias=["map_value"]),
            ],
        )
        self.app_package.schema.document = Document([my_map])
        expected_field = (
            "        field my_map type map<string, string> {\n"
            "            indexing: summary\n"
            "            alias: m\n"
            "            struct-field key {\n"
            "                indexing: attribute\n"
            "            }\n"
            "            struct-field value {\n"
            "                indexing: attribute\n"
            "                alias: map_value\n"
            "            }\n"
            "        }\n"
        )
        self.assertIn(expected_field, self.app_package.schema.schema_to_text)

    def test_struct_field_alias_equality(self):
        self.assertEqual(
            StructField("key", alias=["a"]), StructField("key", alias=["a"])
        )
        self.assertNotEqual(StructField("key", alias=["a"]), StructField("key"))


class TestStructField(unittest.TestCase):
    def test_struct_field_schema_simple(self):
        email_struct = Struct(
            name="email",
            fields=[
                Field(name="sender", type="string"),
                Field(name="recipient", type="string"),
                Field(name="subject", type="string"),
                Field(name="content", type="string"),
            ],
        )
        emails_field = Field(
            name="emails",
            type="array<email>",
            indexing=["summary"],
            struct_fields=[
                StructField(
                    name="content",
                    indexing=["attribute", "summary"],
                    attribute=["fast-search"],
                    summary=Summary(fields=["dynamic", ("bolding", "on")]),
                ),
                StructField("subject", summary=Summary(fields=["dynamic"])),
            ],
        )
        schema = Schema(name="schema", document=Document())
        schema.add_fields(emails_field)
        schema.document.add_structs(email_struct)
        schema_text = schema.schema_to_text
        expected = """\
schema schema {
    document schema {
        field emails type array<email> {
            indexing: summary
            struct-field content {
                indexing: attribute | summary
                attribute {
                    fast-search
                }
                summary {
                    dynamic
                    bolding: on
                }
            }
            struct-field subject {
                summary: dynamic
            }
        }
        struct email {
            field sender type string {
            }
            field recipient type string {
            }
            field subject type string {
            }
            field content type string {
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected)

    def test_struct_field_multiline_indexing_tuple(self):
        """Test StructField with multiline indexing using tuple syntax"""
        email_struct = Struct(
            name="email",
            fields=[
                Field(name="sender", type="string"),
                Field(name="recipient", type="string"),
                Field(name="subject", type="string"),
                Field(name="content", type="string"),
            ],
        )
        emails_field = Field(
            name="emails",
            type="array<email>",
            indexing=["summary"],
            struct_fields=[
                StructField(
                    name="content",
                    indexing=('"en"', ["attribute", "summary"]),
                    attribute=["fast-search"],
                )
            ],
        )
        schema = Schema(name="schema", document=Document())
        schema.add_fields(emails_field)
        schema.document.add_structs(email_struct)

        # Test the StructField properties
        struct_field = emails_field.struct_fields[0]
        self.assertEqual(struct_field.name, "content")
        self.assertEqual(struct_field.indexing, ('"en"', ["attribute", "summary"]))
        self.assertEqual(struct_field.attribute, ["fast-search"])

        # Test complete schema text output
        schema_text = schema.schema_to_text
        expected = """\
schema schema {
    document schema {
        field emails type array<email> {
            indexing: summary
            struct-field content {
                indexing {
                    "en";
                    attribute | summary;
                }
                attribute {
                    fast-search
                }
            }
        }
        struct email {
            field sender type string {
            }
            field recipient type string {
            }
            field subject type string {
            }
            field content type string {
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected)

    def test_struct_field_complex_indexing_statement(self):
        """Test StructField with complex indexing using single string"""
        email_struct = Struct(
            name="email",
            fields=[
                Field(name="sender", type="string"),
                Field(name="recipient", type="string"),
                Field(name="subject", type="string"),
                Field(name="content", type="string"),
            ],
        )

        # Complex indexing statement matching the pattern from TestField
        indexing_statement = """input content | switch {
                case "empty": "default_content" | attribute | summary;
                default: input content | lowercase | attribute | summary;
            }"""

        emails_field = Field(
            name="emails",
            type="array<email>",
            indexing=["summary"],
            struct_fields=[
                StructField(
                    name="content",
                    indexing=indexing_statement,
                    attribute=["fast-search"],
                )
            ],
        )
        schema = Schema(name="schema", document=Document())
        schema.add_fields(emails_field)
        schema.document.add_structs(email_struct)

        # Test the StructField properties
        struct_field = emails_field.struct_fields[0]
        self.assertEqual(struct_field.name, "content")
        self.assertEqual(struct_field.indexing, indexing_statement)
        self.assertEqual(struct_field.attribute, ["fast-search"])

        # Test complete schema text output
        schema_text = schema.schema_to_text
        expected = """\
schema schema {
    document schema {
        field emails type array<email> {
            indexing: summary
            struct-field content {
                indexing: input content | switch {
                        case "empty": "default_content" | attribute | summary;
                        default: input content | lowercase | attribute | summary;
                    }
                attribute {
                    fast-search
                }
            }
        }
        struct email {
            field sender type string {
            }
            field recipient type string {
            }
            field subject type string {
            }
            field content type string {
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected)


class TestVTequality(unittest.TestCase):
    def test_application_configuration(self):
        app_config = ApplicationConfiguration(
            name="container.handler.observability.application-userdata",
            value={"version": "my-version"},
        )
        app_config_vt = app_config.to_vt()
        vt_str = str(app_config_vt.to_xml())
        app_config_str = app_config.to_text
        self.assertTrue(compare_xml(app_config_str, vt_str))

    def test_cluster_configuration(self):
        clusters = [
            ContainerCluster(
                id="test_container",
                nodes=Nodes(
                    count="1",
                    parameters=[
                        Parameter(
                            "resources",
                            {"vcpu": "4.0", "memory": "16Gb", "disk": "125Gb"},
                            [Parameter("gpu", {"count": "1", "memory": "16Gb"})],
                        ),
                    ],
                ),
                components=[
                    Component(
                        id="e5",
                        type="hugging-face-embedder",
                        parameters=[
                            Parameter(
                                "transformer-model", {"path": "model/model.onnx"}
                            ),
                            Parameter(
                                "tokenizer-model", {"path": "model/tokenizer.json"}
                            ),
                        ],
                    )
                ],
                auth_clients=[
                    AuthClient(
                        id="mtls",
                        permissions=["read", "write"],
                        parameters=[
                            Parameter("certificate", {"file": "security/clients.pem"})
                        ],
                    ),
                    AuthClient(
                        id="token",
                        permissions=["read"],
                        parameters=[Parameter("token", {"id": "accessToken"})],
                    ),
                ],
            ),
            ContentCluster(id="test_content", document_name="test"),
        ]
        for cluster_config in clusters:
            vt_str = str(cluster_config.to_vt().to_xml())
            cluster_config_str = cluster_config.to_xml_string()
            self.assertTrue(compare_xml(cluster_config_str, vt_str))


class TestServiceConfig(unittest.TestCase):
    def test_default_service_config_to_text(self):
        self.maxDiff = None
        application_name = "test"
        service_config = ServicesConfiguration(application_name=application_name)
        app_package = ApplicationPackage(
            name=application_name, services_config=service_config
        )
        expected_result = '<?xml version="1.0" encoding="UTF-8" ?>\n<services version="1.0">\n  <container id="test_container" version="1.0"></container>\n</services>'
        self.assertEqual(expected_result, app_package.services_to_text)
        self.assertTrue(
            compare_xml(app_package.services_to_text_vt, expected_result),
        )

    def test_document_expiry(self):
        # Create a Schema with name music and a field with name artist, title and timestamp
        # Ref https://docs.vespa.ai/en/documents.html#document-expiry
        application_name = "music"
        music_schema = Schema(
            name=application_name,
            document=Document(
                fields=[
                    Field(
                        name="artist",
                        type="string",
                        indexing=["attribute", "summary"],
                    ),
                    Field(
                        name="title",
                        type="string",
                        indexing=["attribute", "summary"],
                    ),
                    Field(
                        name="timestamp",
                        type="long",
                        indexing=["attribute", "summary"],
                        attribute=["fast-access"],
                    ),
                ]
            ),
        )
        # Create a ServicesConfiguration with document-expiry set to 1 day (timestamp > now() - 86400)
        services_config = ServicesConfiguration(
            application_name=application_name,
            services_config=services(
                container(
                    search(),
                    document_api(),
                    document_processing(),
                    id=f"{application_name}_container",
                    version="1.0",
                ),
                content(
                    redundancy("1"),
                    documents(
                        document(
                            type=application_name,
                            mode="index",
                            selection="music.timestamp > now() - 86400",
                        ),
                        garbage_collection="true",
                    ),
                    nodes(node(distribution_key="0", hostalias="node1")),
                    id=f"{application_name}_content",
                    version="1.0",
                ),
            ),
        )
        application_package = ApplicationPackage(
            name=application_name,
            schema=[music_schema],
            services_config=services_config,
        )
        expected = """<?xml version="1.0" encoding="UTF-8" ?>
<services>
  <container id="music_container" version="1.0">
    <search></search>
    <document-api></document-api>
    <document-processing></document-processing>
  </container>
  <content id="music_content" version="1.0">
    <redundancy>1</redundancy>
    <documents garbage-collection="true">
      <document type="music" mode="index" selection="music.timestamp &gt; now() - 86400"></document>
    </documents>
    <nodes>
      <node distribution-key="0" hostalias="node1"></node>
    </nodes>
  </content>
</services>"""
        self.assertEqual(expected, application_package.services_to_text)
        self.assertTrue(validate_services(application_package.services_to_text))


class TestPredicateField(unittest.TestCase):
    def setUp(self):
        self.app_package = ApplicationPackage(name="predicatetest")

        # Add a document with a predicate field
        self.app_package.schema.add_fields(
            Field(name="id", type="string", indexing=["attribute", "summary"]),
            Field(
                name="predicate_field",
                type="predicate",
                indexing=["attribute"],
                index={
                    "arity": 2,
                    "lower-bound": 3,
                    "upper-bound": 200,
                    "dense-posting-list-threshold": 0.25,
                },
            ),
        )

    def test_predicate_field_schema(self):
        expected_result = """schema predicatetest {
    document predicatetest {
        field id type string {
            indexing: attribute | summary
        }
        field predicate_field type predicate {
            indexing: attribute
            index {
                arity: 2
                lower-bound: 3
                upper-bound: 200
                dense-posting-list-threshold: 0.25
            }
        }
    }
}"""
        print()
        print(self.app_package.schema.schema_to_text)
        print()
        print(expected_result)
        self.assertEqual(self.app_package.schema.schema_to_text, expected_result)


class TestRankProfileCustomSettings(unittest.TestCase):
    def test_rank_profile_with_filter_and_weakand(self):
        # Create a minimal schema with a dummy document to allow rank profile rendering.
        dummy_document = Document(fields=[Field(name="dummy", type="string")])
        rank_profile = RankProfile(
            name="optimized",
            first_phase="nativeRank(dummy)",
            inherits="baseline",
            filter_threshold=0.05,
            weakand={"stopword-limit": 0.6, "adjust-target": 0.01},
        )
        schema = Schema(
            name="test_schema",
            document=dummy_document,
            rank_profiles=[rank_profile],
        )
        # Expected text for the rank profile block.
        expected_schema = """\
schema test_schema {
    document test_schema {
        field dummy type string {
        }
    }
    rank-profile optimized inherits baseline {
        filter-threshold: 0.05
        weakand {
            stopword-limit: 0.6
            adjust-target: 0.01
        }
        first-phase {
            expression {
                nativeRank(dummy)
            }
        }
    }
}"""
        # Compare the expected and actual schema text.
        actual_schema = schema.schema_to_text
        self.assertEqual(
            actual_schema,
            expected_schema,
        )


class TestFieldIndexConfigurations(unittest.TestCase):
    """Tests for the multiple index configurations feature in Field definitions."""

    def test_single_string_index_backward_compatibility(self):
        """Test that single string index configuration works as before."""
        field = Field(name="title", type="string", index="enable-bm25")
        self.assertEqual(field.index, "enable-bm25")
        self.assertEqual(field.index_configurations, ["enable-bm25"])

        # Test rendering uses simple syntax
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field title type string {
            index: enable-bm25
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_single_dict_index(self):
        """Test that single dict index configuration works"""
        index_config = {"arity": 2, "lower-bound": 3}
        field = Field(name="predicate_field", type="predicate", index=index_config)
        self.assertEqual(field.index, index_config)
        self.assertEqual(field.index_configurations, [index_config])

        # Test rendering uses block syntax (since it's a dict)
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field predicate_field type predicate {
            index {
                arity: 2
                lower-bound: 3
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_no_index_configuration(self):
        """Test field with no index configuration."""
        field = Field(name="no_index", type="string")
        self.assertIsNone(field.index)
        self.assertEqual(field.index_configurations, [])

        # Test rendering has no index statements
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field no_index type string {
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_multiple_string_indices(self):
        """Test field with multiple string index configurations."""
        field = Field(
            name="multi_string",
            type="string",
            index=["enable-bm25", "another-setting"],
        )
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text
        expected_schema = """\
schema test {
    document test {
        field multi_string type string {
            index {
                enable-bm25
                another-setting
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)
        self.assertEqual(field.index, ["enable-bm25", "another-setting"])
        self.assertEqual(field.index_configurations, ["enable-bm25", "another-setting"])

    def test_multiple_dict_indices(self):
        """Test field with multiple dict index configurations."""
        indices = [{"param1": "value1"}, {"param2": "value2"}]
        field = Field(name="multi_dict", type="string", index=indices)
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text
        expected_schema = """\
schema test {
    document test {
        field multi_dict type string {
            index {
                param1: value1
                param2: value2
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)
        self.assertEqual(field.index, indices)
        self.assertEqual(field.index_configurations, indices)

    def test_mixed_string_and_dict_indices(self):
        """Test field with mixed string and dict index configurations."""
        indices = ["enable-bm25", {"arity": 2}, "another-setting"]
        field = Field(name="mixed", type="string", index=indices)
        self.assertEqual(field.index, indices)
        self.assertEqual(field.index_configurations, indices)

    def test_predicate_field_from_issue(self):
        """Test the exact predicate field example from issue #983."""
        field = Field(
            name="predicate_field",
            type="predicate",
            indexing=["attribute"],
            index={
                "arity": 2,
                "lower-bound": 3,
                "upper-bound": 200,
                "dense-posting-list-threshold": 0.25,
            },
        )

        # Create schema and render
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field predicate_field type predicate {
            indexing: attribute
            index {
                arity: 2
                lower-bound: 3
                upper-bound: 200
                dense-posting-list-threshold: 0.25
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_multiple_index_configurations_rendering(self):
        """Test that multiple index configurations render correctly in schema."""
        field = Field(
            name="multi_index",
            type="string",
            indexing=["index", "summary"],
            index=["enable-bm25", {"arity": 2, "lower-bound": 3}, "another-setting"],
        )

        # Create schema and render
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field multi_index type string {
            indexing: index | summary
            index {
                enable-bm25
                arity: 2
                lower-bound: 3
                another-setting
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_dict_with_none_values(self):
        """Test that dict index configurations with None values render without ': None'."""
        field = Field(
            name="parameterless",
            type="string",
            index={"enable-bm25": None, "param": "value"},
        )

        # Create schema and render
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field parameterless type string {
            index {
                enable-bm25
                param: value
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_ann_field_with_additional_index_configs(self):
        """Test that ANN fields work correctly with additional index configurations."""
        field = Field(
            name="vector_field",
            type="tensor<float>(x[128])",
            indexing=["attribute"],
            ann=HNSW(
                distance_metric="euclidean",
                max_links_per_node=16,
                neighbors_to_explore_at_insert=200,
            ),
            index=["enable-bm25", {"custom-param": "value"}],
        )

        # Create schema and render
        document = Document(fields=[field])
        schema = Schema("test", document)
        schema_text = schema.schema_to_text

        expected_schema = """\
schema test {
    document test {
        field vector_field type tensor<float>(x[128]) {
            indexing: attribute
            index {
                enable-bm25
                custom-param: value
            }
            attribute {
                distance-metric: euclidean
            }
            index {
                hnsw {
                    max-links-per-node: 16
                    neighbors-to-explore-at-insert: 200
                }
            }
        }
    }
}"""
        self.assertEqual(schema_text, expected_schema)

    def test_equality_with_multiple_indices(self):
        """Test that Field equality works correctly with multiple index configurations."""
        index_config = ["enable-bm25", {"arity": 2}]
        field1 = Field(name="test", type="string", index=index_config)
        field2 = Field(name="test", type="string", index=index_config.copy())
        field3 = Field(name="test", type="string", index="enable-bm25")

        self.assertEqual(field1, field2)
        self.assertNotEqual(field1, field3)


class TestQueryProfileItems(unittest.TestCase):
    def setUp(self) -> None:
        self.app_package = ApplicationPackage(name="test")
        self.qp_simple = query_profile(
            field(
                30,
                name="hits",
            ),
            field(
                3,
                name="trace.level",
            ),
            id="root",
        )
        self.qp_multi = query_profile(
            field(
                ref("querybest"),
                name="model",
            ),
            query_profile(for_="love,default")(
                field(ref("querylove"), name="model"),
                field("default", name="model.defaultIndex"),
            ),
            query_profile(for_="*,default")(
                field("default", name="model.defaultIndex"),
            ),
            query_profile(for_="love")(
                field(ref("querylove"), name="model"),
            ),
            query_profile(for_="inheritslove", inherits="rootWithFilter")(
                field("+me", name="model.filter"),
            ),
            id="multi",
            inherits="default multiDimensions",
        )
        self.qpt = query_profile_type(
            match_(path="true"),  # Match is sanitized due to python keyword
            field(name="indexname", type="string", alias="index-name idx"),
            id="default",
            inherits="native",
        )
        self.invalid_qp = QueryProfile(fields=[Field(name="invalid", type="string")])

    def test_single_can_be_created(self):
        """Test that query profiles can be created without errors."""
        qpc = QueryProfileItem.from_vt(self.qp_simple)
        self.assertIsInstance(qpc, QueryProfileItem)
        self.assertEqual(qpc.id_, "root")
        self.assertEqual(qpc.tag, "query_profile")

    def test_multi_can_be_created(self):
        """Test that multiple query profiles can be created without errors."""
        qpc = QueryProfileItem.from_vt(self.qp_multi)
        self.assertIsInstance(qpc, QueryProfileItem)
        self.assertEqual(qpc.id_, "multi")
        self.assertEqual(qpc.tag, "query_profile")

    def test_three_query_profiles(self):
        """Test that three query profiles can be added to ApplicationPackage without errors."""
        self.app_package.add_query_profile(self.qp_simple)
        self.assertIsInstance(self.app_package.query_profile_config, list)
        self.assertEqual(self.app_package.query_profile_config[0].id_, "root")
        self.assertEqual(self.app_package.query_profile_config[0].tag, "query_profile")

    def test_get_items(self):
        """Test that the tags of the query profiles can be retrieved."""
        app = ApplicationPackage(
            name="test2", query_profile_config=[self.qp_simple, self.qp_multi, self.qpt]
        )
        self.assertEqual(len(app.query_profile_config), 3)
        self.assertEqual(app.query_profile_config[0].tag, "query_profile")
        self.assertEqual(app.query_profile_config[1].tag, "query_profile")
        self.assertEqual(app.query_profile_config[2].tag, "query_profile_type")

    def test_not_query_profile_fails(self):
        """Test that adding a non-query profile raises a TypeError."""
        not_qp = field(10, name="not_query_profile")
        with self.assertRaises(ValueError):
            self.app_package.add_query_profile(not_qp)

    def test_missing_id_fails(self):
        """Test that a query profile without an id raises a ValueError."""
        no_id = query_profile(
            field(10, name="hits"),
        )
        with self.assertRaises(ValueError):
            self.app_package.add_query_profile(no_id)

    def test_invalid_type_fails(self):
        """Test that an invalid query profile raises a TypeError."""
        with self.assertRaises(TypeError):
            QueryProfileItem.from_vt(self.invalid_qp)

    def test_single(self):
        """Test that application package accepts a single query profile."""
        app_package = ApplicationPackage(
            name="testfiles",
            query_profile_config=self.qp_simple,
        )
        self.assertIsInstance(app_package.query_profile_config, list)

    def test_to_files(self):
        """Test that query profiles can be written to files."""
        app_package = ApplicationPackage(
            name="testfiles",
            query_profile_config=[self.qp_simple, self.qp_multi, self.qpt],
        )
        with tempfile.TemporaryDirectory() as tempdir:
            app_package.to_files(tempdir)
            # Check if files are created
            for qp in app_package.query_profile_config:
                if qp.tag == "query_profile":
                    path = os.path.join(
                        tempdir,
                        "search",
                        "query-profiles",
                        f"{qp.id_}.xml",
                    )
                elif qp.tag == "query_profile_type":
                    path = os.path.join(
                        tempdir,
                        "search",
                        "query-profiles",
                        "types",
                        f"{qp.id_}.xml",
                    )
                self.assertTrue(os.path.exists(path))
                # Check xml content is same
                with open(path, "r") as file:
                    content = file.read()
                    self.assertTrue(compare_xml(qp.to_xml(), content))

    def test_to_zip(self):
        """Test that query profiles can be written to a zip archive."""
        app_package = ApplicationPackage(
            name="testzip",
            query_profile_config=[self.qp_simple, self.qp_multi, self.qpt],
        )
        with tempfile.TemporaryDirectory() as tempdir:
            zip_path = os.path.join(tempdir, "test.zip")
            app_package.to_zipfile(zip_path)
            # Check if zip file is created
            self.assertTrue(os.path.exists(zip_path))
            # Check if files are inside the zip
            with zipfile.ZipFile(zip_path, "r") as zip_file:
                for qp in app_package.query_profile_config:
                    if qp.tag == "query_profile":
                        expected_path = f"search/query-profiles/{qp.id_}.xml"
                    elif qp.tag == "query_profile_type":
                        expected_path = f"search/query-profiles/types/{qp.id_}.xml"
                    self.assertIn(expected_path, zip_file.namelist())
                    # Check xml content is same
                    with zip_file.open(expected_path) as file:
                        content = file.read().decode("utf-8")
                        self.assertTrue(compare_xml(qp.to_xml(), content))


class TestDeploymentVT(unittest.TestCase):
    def setUp(self):
        self.simple_vt = deployment(
            prod(region("aws-us-east-1c"), region("aws-us-west-2a")), version="1.0"
        )
        self.simple_expected = """<deployment version="1.0">
    <prod>
        <region>aws-us-east-1c</region>
        <region>aws-us-west-2a</region>
    </prod>
</deployment>"""
        self.complex_vt = deployment(
            instance(prod(region("aws-us-east-1c")), id="beta"),
            instance(
                block_change(
                    revision="false",
                    days="mon,wed-fri",
                    hours="16-23",
                    time_zone="UTC",
                ),
                prod(
                    region("aws-us-east-1c"),
                    delay(hours="3", minutes="7", seconds="13"),
                    parallel(
                        region("aws-us-west-1c"),
                        steps(
                            region("aws-eu-west-1a"),
                            delay(hours="3"),
                        ),
                    ),
                ),
                endpoints(
                    endpoint(
                        region("aws-us-east-1c"), container_id="my-container-service"
                    )
                ),
                id="default",
            ),
            endpoints(
                endpoint(
                    instance("beta", weight="1"),
                    id="my-weighted-endpoint",
                    container_id="my-container-service",
                    region="aws-us-east-1c",
                )
            ),
            version="1.0",
        )
        self.complex_expected = """<deployment version="1.0">
    <instance id="beta">
        <prod>
            <region>aws-us-east-1c</region>
        </prod>
    </instance>
    <instance id="default">
        <block-change revision="false" days="mon,wed-fri" hours="16-23" time-zone="UTC"></block-change>
        <prod>
            <region>aws-us-east-1c</region>
            <delay hours="3" minutes="7" seconds="13"></delay>
            <parallel>
                <region>aws-us-west-1c</region>
                <steps>
                    <region>aws-eu-west-1a</region>
                    <delay hours="3"></delay>
                </steps>
            </parallel>
        </prod>
        <endpoints>
            <endpoint container-id="my-container-service">
                <region>aws-us-east-1c</region>
            </endpoint>
        </endpoints>
    </instance>
    <endpoints>
        <endpoint id="my-weighted-endpoint" container-id="my-container-service" region="aws-us-east-1c">
            <instance weight="1">beta</instance>
        </endpoint>
    </endpoints>
</deployment>"""

    def test_application_package_integration_simple(self):
        app = ApplicationPackage(name="test", deployment_config=self.simple_vt)
        self.assertTrue(compare_xml(self.simple_expected, app.deployment_to_text))

    def test_application_package_integration_complex(self):
        app = ApplicationPackage(name="test2", deployment_config=self.complex_vt)
        self.assertTrue(compare_xml(self.complex_expected, app.deployment_to_text))

    def _assert_deployment_files_and_zip(self, app_package, expected_deployment_xml):
        """Helper method to test deployment.xml creation in files and zip format."""
        with tempfile.TemporaryDirectory() as tmp:
            # Test to_files
            app_package.to_files(tmp)
            dep_path = os.path.join(tmp, "deployment.xml")
            self.assertTrue(os.path.exists(dep_path))
            with open(dep_path) as f:
                content = f.read()
                self.assertTrue(compare_xml(app_package.deployment_to_text, content))

            # Test to_zipfile
            zip_path = os.path.join(tmp, "app.zip")
            app_package.to_zipfile(zip_path)
            self.assertTrue(os.path.exists(zip_path))
            with zipfile.ZipFile(zip_path) as zf:
                self.assertIn("deployment.xml", zf.namelist())
                with zf.open("deployment.xml") as f:
                    content = f.read().decode("utf-8")
                    self.assertTrue(compare_xml(expected_deployment_xml, content))

    def test_to_files_and_zip(self):
        app_package = ApplicationPackage(
            name="testfiles", deployment_config=self.simple_vt
        )
        self._assert_deployment_files_and_zip(app_package, self.simple_expected)

    def test_to_files_and_zip_complex(self):
        app_package = ApplicationPackage(
            name="testfilescomplex", deployment_config=self.complex_vt
        )
        self._assert_deployment_files_and_zip(app_package, self.complex_expected)


class TestIncludeFiles(unittest.TestCase):
    def setUp(self):
        self.content = b"test config content"

    def _make_src_file(self, tmpdir, filename="config.json"):
        src = os.path.join(tmpdir, filename)
        os.makedirs(os.path.dirname(src), exist_ok=True)
        with open(src, "wb") as f:
            f.write(self.content)
        return src

    def test_include_files_to_zip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            app = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "config.json")],
            )
            buf = app.to_zip()
            with zipfile.ZipFile(buf) as zf:
                self.assertIn("config.json", zf.namelist())
                self.assertEqual(zf.read("config.json"), self.content)

    def test_include_files_to_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            out = os.path.join(tmpdir, "app")
            app = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "config.json")],
            )
            app.to_files(out)
            dest = os.path.join(out, "config.json")
            self.assertTrue(os.path.exists(dest))
            with open(dest, "rb") as f:
                self.assertEqual(f.read(), self.content)

    def test_include_files_dest_subdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            out = os.path.join(tmpdir, "app")
            app = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "models/embedder.onnx")],
            )
            app.to_files(out)
            self.assertTrue(
                os.path.isfile(os.path.join(out, "models", "embedder.onnx"))
            )

    def test_include_files_dest_subdir_in_zip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            app = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "models/embedder.onnx")],
            )
            buf = app.to_zip()
            with zipfile.ZipFile(buf) as zf:
                self.assertIn("models/embedder.onnx", zf.namelist())

    def test_include_files_defaults_empty(self):
        app = ApplicationPackage(name="testnofiles")
        self.assertEqual(app.include_files, [])

    def test_include_files_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            ApplicationPackage(
                name="testinclude",
                include_files=[("/nonexistent/path/file.json", "file.json")],
            )

    def test_include_files_directory_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(tmpdir, "somefile")],
                )

    def test_include_files_absolute_dest_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "/absolute/dest.json")],
                )

    def test_include_files_dotdot_dest_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "../escaped.json")],
                )

    def test_abs_windows_path(self):
        with tempfile.TemporaryDirectory() as tempdir:
            src = self._make_src_file(tempdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="test",
                    include_files=[(src, "c:\\Users\\test.json")],
                )

    def test_include_files_dotdot_in_middle_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "models/../config.json")],
                )

    def test_include_files_collision_with_reserved_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir, "services.xml")
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "services.xml")],
                )

    def test_include_files_reserved_folder_schemas(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "schemas/foo.sd")],
                )

    def test_include_files_reserved_folder_security(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "security/clients.pem")],
                )

    def test_include_files_reserved_folder_search(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "search/query-profiles/default.xml")],
                )

    def test_include_files_reserved_folder_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            with self.assertRaises(ValueError):
                ApplicationPackage(
                    name="testinclude",
                    include_files=[(src, "files/embedder.onnx")],
                )

    def test_include_files_models_folder_allowed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            app = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "models/embedder.onnx")],
            )
            self.assertEqual(len(app.include_files), 1)

    def test_include_files_equality(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = self._make_src_file(tmpdir)
            app1 = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "config.json")],
            )
            app2 = ApplicationPackage(name="testinclude")
            self.assertNotEqual(app1, app2)
            app3 = ApplicationPackage(
                name="testinclude",
                include_files=[(src, "config.json")],
            )
            self.assertEqual(app1, app3)

    def test_sanitize_dest_path_rejects_dotdot_in_middle(self):
        with self.assertRaises(ValueError):
            ApplicationPackage._sanitize_dest_path("a/../b/c.json")

    def test_sanitize_dest_path_rejects_absolute(self):
        with self.assertRaises(ValueError):
            ApplicationPackage._sanitize_dest_path("/etc/passwd")

    def test_sanitize_dest_path_rejects_leading_dotdot(self):
        with self.assertRaises(ValueError):
            ApplicationPackage._sanitize_dest_path("../../etc/passwd")


class TestSummary(unittest.TestCase):
    def test_warning_for_type(self):
        with self.assertWarnsRegex(FutureWarning, r"(?i)\btype\b.*deprecated.*removed"):
            Summary(
                name="test_summary",
                type="string",
                fields=[
                    ("source", ["synopsis_parts_chunks"]),
                    ("select-elements-by", "top_chunks_sim_scores"),
                ],
            )

    def test_no_warning_when_type_omitted(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            Summary(
                name="test_summary",
                fields=[
                    ("source", ["synopsis_parts_chunks"]),
                    ("select-elements-by", "top_chunks_sim_scores"),
                ],
            )

    def test_simple_dynamic_summary(self):
        s = Summary(None, None, ["dynamic"]).as_lines
        self.assertEqual(s, ["summary: dynamic"])

    def test_empty_summary_with_name_and_type(self):
        s = Summary("artist", "string").as_lines
        self.assertEqual(s, ["summary artist type string {}"])

    def test_summary_with_fields(self):
        s = Summary(
            "artist",
            "string",
            [("bolding", "on"), ("sources", "artist")],
        ).as_lines
        self.assertEqual(
            s,
            [
                "summary artist type string {",
                "    bolding: on",
                "    sources: artist",
                "}",
            ],
        )

    def test_summary_with_select_elements_by(self):
        s = Summary(None, None, None, "best_chunks").as_lines
        self.assertEqual(s, ["summary {", "    select-elements-by: best_chunks", "}"])

    def test_summary_with_name_type_and_select_elements_by(self):
        s = Summary("title", "string", None, "best_chunks").as_lines
        self.assertEqual(
            s,
            ["summary title type string {", "    select-elements-by: best_chunks", "}"],
        )

    def test_summary_with_fields_and_select_elements_by(self):
        s = Summary(
            "artist",
            "string",
            [("bolding", "on"), ("sources", "artist")],
            "best_chunks",
        ).as_lines
        self.assertEqual(
            s,
            [
                "summary artist type string {",
                "    select-elements-by: best_chunks",
                "    bolding: on",
                "    sources: artist",
                "}",
            ],
        )
