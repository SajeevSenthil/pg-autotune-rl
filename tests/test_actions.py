import unittest
from envs.action_space import ActionSpace
class ActionTests(unittest.TestCase):
    def test_no_op_is_valid(self): self.assertEqual(ActionSpace().validate({"type":"no_op"}).type,"no_op")
    def test_invalid_action_rejected(self):
        with self.assertRaises(ValueError): ActionSpace().validate({"type":"drop_database"})
    def test_existing_column_index_rejected(self):
        state={"indexes":[{"table":"film","definition":"CREATE INDEX x ON film (title)"}]}
        with self.assertRaises(ValueError): ActionSpace().validate({"type":"create_index","table":"film","column":"title"},state)
