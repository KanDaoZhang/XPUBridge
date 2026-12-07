"""CPU runtime for migration contract tests."""

from .shim import NPUMigrationError, activate_mock_npu

__all__ = ["NPUMigrationError", "activate_mock_npu"]
