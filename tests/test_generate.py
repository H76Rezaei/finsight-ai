"""Tests for answer generation with citations (task 9). No network: the LLM client is a fake."""

from types import SimpleNamespace as NS

from finsight.generate import NOT_FOUND, generate, search_result_blocks, split_units
from finsight.retrieval import Hit


def hit(chunk_id, text, page=27, doc="commerzbank_2024_annual_report"):
    return Hit(chunk_id, doc, page, None, text, 0.03, "hybrid")


HITS = [
    hit("commerzbank_2024_annual_report:p27:c0", "The CET1 ratio was 15.1%. This was above target."),
    hit("commerzbank_2024_annual_report:p2:t0:c0", "Table: Key figures\nColumns: Item | 2024 | 2023\nCET1 ratio (%) | 2024: 15.1; 2023: 14.7",
        page=2),
]


class FakeClient:
    def __init__(self, content, stop="end_turn"):
        self.reply = NS(content=content, stop_reason=stop, model="claude-sonnet-5-5",
                        usage=NS(input_tokens=900, output_tokens=40))
        self.requests = []
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **kw):
        self.requests.append(kw)
        return self.reply


def cit(i, start, end, text):
    return NS(type="search_result_location", search_result_index=i, start_block_index=start, end_block_index=end,
              cited_text=text, source=HITS[i].chunk_id, title="t")


def test_split_units_sentences_and_table_rows():
    assert split_units("First one. Second one.\n\nNew para", "text") == ["First one.", "Second one.", "New para"]
    assert split_units("Table: X\nColumns: a | b\nrow | 1", "table") == ["Table: X", "Columns: a | b", "row | 1"]
    # decimals and abbreviations followed by lower case are not split
    assert split_units("Ratio rose to 15.1% vs. last year.", "text") == ["Ratio rose to 15.1% vs. last year."]


def test_blocks_have_titles_sources_and_units():
    blocks, units = search_result_blocks(HITS)
    assert blocks[0]["type"] == "search_result" and blocks[0]["citations"] == {"enabled": True}
    assert blocks[0]["source"] == HITS[0].chunk_id
    assert blocks[0]["title"] == "Commerzbank annual report 2024, PDF page 27"
    assert [c["text"] for c in blocks[1]["content"]][2] == "CET1 ratio (%) | 2024: 15.1; 2023: 14.7"
    assert units[0] == ["The CET1 ratio was 15.1%.", "This was above target."]


def test_answer_with_citations_gets_markers_and_sources():
    client = FakeClient([
        NS(type="text", text="Commerzbank's CET1 ratio was 15.1% at end-2024", citations=[
            cit(1, 2, 3, "CET1 ratio (%) | 2024: 15.1; 2023: 14.7"), cit(0, 0, 1, "The CET1 ratio was 15.1%.")]),
        NS(type="text", text=".", citations=None),
    ])
    ans = generate("What was Commerzbank's CET1 ratio in 2024?", HITS, client=client)
    assert ans.found
    assert ans.text == "Commerzbank's CET1 ratio was 15.1% at end-2024 [1] [2]."
    src = ans.sources()
    assert [(c.marker, c.page, c.bank, c.year) for c in src] == [(1, 2, "Commerzbank", 2024), (2, 27, "Commerzbank", 2024)]
    assert src[0].first_unit == src[0].last_unit == 2
    # the question comes after the search results in one user message; system prompt set
    req = client.requests[0]
    assert req["messages"][0]["content"][-1] == {"type": "text", "text": "What was Commerzbank's CET1 ratio in 2024?"}
    assert "Use only the search results" in req["system"]


def test_not_found_reply():
    client = FakeClient([NS(type="text", text=f"{NOT_FOUND}: the results do not mention UniCredit.", citations=None)])
    ans = generate("What was UniCredit's CET1 ratio?", HITS, client=client)
    assert not ans.found and ans.citations == []


def test_uncited_answer_is_not_found():
    client = FakeClient([NS(type="text", text="It was 15%.", citations=None)])
    ans = generate("CET1?", HITS, client=client)
    assert not ans.found
    assert "no citations" in ans.notes[0]


def test_no_hits_skips_the_llm():
    client = FakeClient([])
    ans = generate("anything", [], client=client)
    assert not ans.found and client.requests == []


def test_pipeline_uses_the_answerer_interface():
    from finsight.rag import RagPipeline

    class FakeSearcher:
        def search(self, question, k, doc_ids, use_bm25):
            self.args = (question, k, doc_ids, use_bm25)
            return HITS

    class EchoAnswerer:
        name = "echo"

        def answer(self, question, hits):
            return generate(question, hits, client=FakeClient(
                [NS(type="text", text="15.1%", citations=[cit(0, 0, 1, "The CET1 ratio was 15.1%.")])]))

    searcher = FakeSearcher()
    rag = RagPipeline(searcher, answerer=EchoAnswerer(), k=5)
    ans = rag.answer("CET1?", banks=["Commerzbank"], years=[2024], use_bm25=False)
    assert searcher.args == ("CET1?", 5, ["commerzbank_2024_annual_report"], False)
    assert ans.found and ans.text == "15.1% [1]"
