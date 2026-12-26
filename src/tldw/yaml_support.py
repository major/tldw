"""Shared safe YAML construction for manifests that require unique mapping keys."""

import yaml


class YamlMappingError(ValueError):
    """A safe mapping-key failure with a one-based line in the YAML document."""

    def __init__(self, reason: str, *, line: int) -> None:
        """Store the reason and line without including the offending key or value."""
        super().__init__(reason)
        self.line = line


class UniqueKeyLoader(yaml.SafeLoader):
    """Load YAML without silently overwriting keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Build a mapping or report the line of a duplicate or unhashable key."""
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in result
            except TypeError:
                raise YamlMappingError(
                    "invalid mapping key", line=key_node.start_mark.line + 1
                ) from None
            if duplicate:
                raise YamlMappingError(
                    "duplicate mapping key", line=key_node.start_mark.line + 1
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result
