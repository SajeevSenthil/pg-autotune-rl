import unittest
from envs.action_space import ActionSpace
class ActionTests(unittest.TestCase):
    def test_no_op_is_valid(self): self.assertEqual(ActionSpace().validate({"type":"no_op"}).type,"no_op")
    def test_invalid_action_rejected(self):
        with self.assertRaises(ValueError): ActionSpace().validate({"type":"drop_database"})
    def test_existing_column_index_rejected(self):
        state={"indexes":[{"table":"film","definition":"CREATE INDEX x ON film (title)"}]}
        with self.assertRaises(ValueError): ActionSpace().validate({"type":"create_index","table":"film","column":"title"},state)
    def test_documented_catalog_index_rejected_without_live_state(self):
        with self.assertRaises(ValueError): ActionSpace().validate({"type":"create_index","table":"film","column":"title"})
    def test_phase_one_action_schema_is_complete(self):
        from envs.action_space import ACTIONS
        self.assertEqual([item["type"] for item in ACTIONS], ["create_index", "drop_index", "partition_table", "set_cache_size", "toggle_parallel_execution", "create_materialized_view", "vacuum", "analyze", "no_op"])
