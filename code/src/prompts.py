"""
Prompt Loader for Inductive Topic Discovery
=============================================
Loads prompts from external versioned files with hash tracking
for full reproducibility and trace logging.

Mejora 3: Versionado explicito de prompts y esquema JSON.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from string import Template

logger = logging.getLogger("bibliometrico.inductive.prompts")


class PromptLoader:
    """
    Loads and renders prompt templates from external files.

    Uses Python string.Template ($variable syntax) to avoid conflicts
    with JSON curly braces in prompt templates.

    Tracks SHA-256 hashes of all prompt files for trace log reproducibility.
    """

    def __init__(self, prompts_dir: Path, version: str = "v1"):
        """
        Args:
            prompts_dir: Path to prompts/inductive/ directory
            version: Prompt version suffix (e.g. 'v1')
        """
        self._dir = Path(prompts_dir)
        self._version = version
        self._hash_cache: dict[str, str] = {}

        if not self._dir.exists():
            logger.warning(f"Prompts directory not found: {self._dir}")

    def _prompt_path(self, name: str) -> Path:
        return self._dir / f"{name}_{self._version}.txt"

    def _schema_path(self, name: str) -> Path:
        return self._dir / "schemas" / f"{name}_{self._version}.json"

    def load_prompt(self, name: str, variables: dict) -> str:
        """
        Load and render a prompt template.

        Args:
            name: Prompt name (e.g. 'phase1_extract')
            variables: Dict of $variable substitutions

        Returns:
            Rendered prompt string
        """
        path = self._prompt_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")

        raw = path.read_text(encoding="utf-8")
        template = Template(raw)

        # Use safe_substitute to avoid KeyError on unmatched variables
        rendered = template.safe_substitute(variables)

        logger.debug(f"  Loaded prompt: {name} ({len(rendered)} chars)")
        return rendered

    def load_schema(self, name: str) -> dict:
        """
        Load a JSON schema file.

        Args:
            name: Schema name (e.g. 'phase1_output')

        Returns:
            Parsed JSON schema dict
        """
        path = self._schema_path(name)
        if not path.exists():
            logger.warning(f"Schema not found: {path}")
            return {}

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def prompt_hash(self, name: str) -> str:
        """
        Get SHA-256 hash of a prompt template file.

        Cached after first computation.
        """
        if name in self._hash_cache:
            return self._hash_cache[name]

        path = self._prompt_path(name)
        if not path.exists():
            return "file_not_found"

        content = path.read_bytes()
        h = hashlib.sha256(content).hexdigest()[:16]
        self._hash_cache[name] = h
        return h

    def schema_hash(self, name: str) -> str:
        """Get SHA-256 hash of a schema file."""
        key = f"schema:{name}"
        if key in self._hash_cache:
            return self._hash_cache[key]

        path = self._schema_path(name)
        if not path.exists():
            return "file_not_found"

        content = path.read_bytes()
        h = hashlib.sha256(content).hexdigest()[:16]
        self._hash_cache[key] = h
        return h

    def all_hashes(self) -> dict:
        """
        Compute and return hashes for all known prompt and schema files.

        Returns:
            Dict mapping name to hash for trace log inclusion.
        """
        prompt_names = [
            "phase1_extract",
            "phase1_synthesis",
            "phase2_cross",
            "phase3_framework",
        ]
        schema_names = [
            "phase1_output",
            "phase2_output",
            "phase3_output",
        ]

        hashes = {}
        for name in prompt_names:
            hashes[f"prompt:{name}"] = self.prompt_hash(name)
        for name in schema_names:
            hashes[f"schema:{name}"] = self.schema_hash(name)

        return hashes
