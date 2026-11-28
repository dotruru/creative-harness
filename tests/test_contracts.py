import pytest

from harness.contracts import ICP, Brief, Node, Option, load_brief, load_tree, save_json


def test_brief_round_trip(tmp_path):
    b = Brief(brief="x", goal="y", icp=ICP(age_range="18-24", region="UK", platforms=["tiktok"], interests=[], confirmed_by="person"),
              examples=[], constraints={"max_seconds": None, "must_include": [], "budget_usd": 10.0})
    save_json(b, tmp_path/"brief.json")
    assert load_brief(tmp_path/"brief.json") == b


def test_node_requires_3_to_5_options():
    with pytest.raises(ValueError):
        Node(id="hook.text", parent=None, question="q", options=[Option(id="a", value="v", reason="r", by="m")], chosen=None)


def test_option_requires_reason():
    with pytest.raises(ValueError):
        Option(id="a", value="v", reason="", by="m")


def test_tree_round_trip(tmp_path):
    opts = [Option(id=i, value="v", reason="r", by="m") for i in "abc"]
    tree = [Node(id="format", parent=None, question="q", options=opts, chosen="a")]
    save_json(tree, tmp_path/"tree.json")
    assert load_tree(tmp_path/"tree.json") == tree
