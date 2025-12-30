"""Tests for the optimize_proposer module."""

import json
import pytest
from pathlib import Path

from meta_gepa import (
    has_cached_template,
    get_cached_proposer,
    load_optimized_template,
    save_optimized_template,
    OptimizedInstructionProposer,
)
from meta_gepa.optimize_proposer import (
    get_default_template_path,
    CACHE_DIR,
)


class TestCachedTemplate:
    """Tests for cached template functionality."""

    def test_has_cached_template(self):
        """Test checking for cached template."""
        result = has_cached_template()
        assert isinstance(result, bool)

    def test_get_default_template_path(self):
        """Test getting default template path."""
        path = get_default_template_path()
        assert isinstance(path, Path)
        assert "cached_templates" in str(path)

    def test_load_optimized_template(self):
        """Test loading the cached template."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        template, metadata = load_optimized_template()
        assert isinstance(template, str)
        assert len(template) > 0
        assert "{curr_instructions}" in template
        assert "{inputs_outputs_feedback}" in template

    def test_load_optimized_template_metadata(self):
        """Test that metadata is loaded with template."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        template, metadata = load_optimized_template()
        assert metadata is not None
        assert "created_at" in metadata
        assert "benchmarks_used" in metadata

    def test_get_cached_proposer(self):
        """Test getting proposer with cached template."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        proposer, metadata = get_cached_proposer()
        assert isinstance(proposer, OptimizedInstructionProposer)
        assert len(proposer.prompt_template) > 0


class TestSaveLoadRoundtrip:
    """Tests for saving and loading templates."""

    def test_save_and_load_template(self, tmp_path):
        """Test saving and loading a template."""
        test_template = "Test template with {curr_instructions} and {inputs_outputs_feedback}"
        test_metadata = {
            "created_at": "2025-01-01T00:00:00",
            "model": "test",
            "benchmarks_used": ["test_benchmark"],
        }

        output_path = tmp_path / "test_template.txt"
        saved_path = save_optimized_template(test_template, test_metadata, output_path)

        assert saved_path.exists()
        assert saved_path.with_suffix(".meta.json").exists()

        loaded_template, loaded_metadata = load_optimized_template(output_path)
        assert loaded_template == test_template
        assert loaded_metadata["model"] == "test"


class TestTemplateContent:
    """Tests for the content of the cached template."""

    def test_template_has_analysis_framework(self):
        """Test that template includes analysis framework."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        template, _ = load_optimized_template()

        # Should have analysis sections
        assert "Analysis" in template or "analysis" in template
        assert "Failure" in template or "failure" in template

    def test_template_has_quality_requirements(self):
        """Test that template includes quality requirements."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        template, _ = load_optimized_template()

        # Should have quality guidance
        assert "MUST" in template or "must" in template
        assert "NOT" in template or "not" in template

    def test_template_addresses_common_failure_modes(self):
        """Test that template addresses observed failure patterns."""
        if not has_cached_template():
            pytest.skip("No cached template available")

        template, _ = load_optimized_template()
        template_lower = template.lower()

        # Should address common issues from benchmarks
        failure_patterns = ["format", "knowledge", "reasoning", "precision"]
        found = [p for p in failure_patterns if p in template_lower]
        assert len(found) >= 2, f"Template should address multiple failure patterns, found: {found}"


class TestCacheDirectory:
    """Tests for cache directory management."""

    def test_cache_dir_exists(self):
        """Test that cache directory exists after loading."""
        if has_cached_template():
            assert CACHE_DIR.exists()

    def test_cache_dir_in_package(self):
        """Test that cache dir is within the package."""
        assert "meta_gepa" in str(CACHE_DIR)
