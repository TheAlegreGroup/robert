"""The documentation exporter reads the repository's single Markdown README."""
from robert.tools.export_bot_docs_knowledge import export_tree, route_chunk, split_markdown_sections


def test_root_markdown_readme_is_exported_and_routed_as_readme_content(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    (tmp_path / 'README.md').write_text(
        '# ROBERT\n\nShared overview text.\n\n## Installation\n\nUse the provided environment file.\n',
        encoding='utf-8')
    chunks = export_tree(docs, 'robert_docs', 'ROBERT', ('Modules/', 'README.md'))
    assert chunks
    assert {chunk['source_file'] for chunk in chunks} == {'README.md'}
    assert any(chunk['title'] == 'Installation' for chunk in chunks)
    assert all(route_chunk(chunk)[0] == 'ui' for chunk in chunks)


def test_markdown_code_comments_are_not_treated_as_section_headings():
    sections = split_markdown_sections(
        '# Setup\n\n```python\n# Keep this comment with the example\nprint("ready")\n```\n'
        '\n## Run\n\nRun the workflow.\n')
    assert [title for title, _ in sections] == ['Setup', 'Run']
    assert 'Keep this comment' in sections[0][1]


def test_legacy_documentation_sources_still_support_an_rst_readme(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    (docs / 'README.rst').write_text('Installation\n============\n\nLegacy installation instructions.\n', encoding='utf-8')
    chunks = export_tree(docs, 'robert_docs', 'ROBERT', ('Modules/', 'README.md'))
    assert chunks and all(chunk['source_file'] == 'README.rst' for chunk in chunks)
